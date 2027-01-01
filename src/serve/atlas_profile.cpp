#include "serve/atlas_profile.h"

#include "artifact/reader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <system_error>

#ifndef _WIN32
#    include <unistd.h>
#endif

namespace ninfer::serve {
namespace {

std::string lowercase_ascii(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

void append_disk_kv_args(std::vector<std::string>& args,
                         const std::filesystem::path& disk_cache_root,
                         bool disk_cache_writable) {
    if (!disk_cache_writable || disk_cache_root.empty()) { return; }
    const std::filesystem::path spill_path = disk_cache_root / "spill";
    args.push_back("--disk-kv-path");
    args.push_back(spill_path.string());
    args.push_back("--disk-kv-gib");
    args.push_back("32");
    args.push_back("--disk-kv-restore");
#if defined(__linux__)
    args.push_back("--disk-kv-async");
#endif
}

bool ngram_configs_match_geometry(const nlohmann::json& model_cfg,
                                  const nlohmann::json& table_cfg) noexcept {
    static constexpr const char* kKeys[] = {
        "architectures", "model_type", "vocab_size",  "eos_token_id",
        "ngram_size",    "heads_per_ngram", "row_width", "rows",
        "multipliers",   "head_vocab", "head_offset",
    };
    if (!model_cfg.is_object() || !table_cfg.is_object()) { return false; }
    for (const char* key : kKeys) {
        const auto m_it = model_cfg.find(key);
        const auto t_it = table_cfg.find(key);
        if (m_it == model_cfg.end() || t_it == table_cfg.end() || *m_it != *t_it) {
            return false;
        }
    }
    return true;
}

std::filesystem::path find_matching_sibling_ngram_table(const std::filesystem::path& artifact_path,
                                                        const nlohmann::json& model_ngram_cfg,
                                                        const std::string& expected_sha256) {
    std::error_code ec;
    const std::filesystem::path parent = artifact_path.parent_path();
    if (parent.empty() || !std::filesystem::is_directory(parent, ec)) { return {}; }
    std::vector<std::filesystem::path> candidates;
    for (const auto& entry : std::filesystem::directory_iterator(parent, ec)) {
        if (ec) { break; }
        if (!entry.is_regular_file(ec)) { continue; }
        const std::filesystem::path p = entry.path();
        if (p == artifact_path || p.extension() != ".ninfer") { continue; }
        candidates.push_back(p);
    }
    std::sort(candidates.begin(), candidates.end());
    std::filesystem::path geometry_fallback;
    for (const std::filesystem::path& candidate : candidates) {
        try {
            const artifact::Reader reader(candidate);
            const auto& dir = reader.directory();
            if (dir.components.contains("text")) { continue; }
            if (!dir.bindings.contains("ngram/table")) { continue; }
            const auto it = dir.components.find("ngram");
            if (it == dir.components.end()) { continue; }
            const auto& table_cfg = it->second.config;
            const std::string digest = table_cfg.value("table_sha256", std::string());
            if (!expected_sha256.empty() && !digest.empty() && digest == expected_sha256) {
                return candidate;
            }
            if (geometry_fallback.empty() &&
                ngram_configs_match_geometry(model_ngram_cfg, table_cfg)) {
                geometry_fallback = candidate;
            }
        } catch (const std::exception&) {}
    }
    return geometry_fallback;
}

} // namespace

std::optional<AtlasProfileKind> parse_atlas_profile(std::string_view text) noexcept {
    const std::string word = lowercase_ascii(text);
    if (word == "raw") { return AtlasProfileKind::Raw; }
    if (word == "auto") { return AtlasProfileKind::Auto; }
    if (word == "balanced") { return AtlasProfileKind::Balanced; }
    if (word == "desktop") { return AtlasProfileKind::Desktop; }
    if (word == "longctx") { return AtlasProfileKind::LongCtx; }
    if (word == "persistent") { return AtlasProfileKind::Persistent; }
    if (word == "memory") { return AtlasProfileKind::Memory; }
    if (word == "exact" || word == "fixed") { return AtlasProfileKind::Exact; }
    return std::nullopt;
}

std::string_view atlas_profile_name(AtlasProfileKind kind) noexcept {
    switch (kind) {
    case AtlasProfileKind::Raw:
        return "raw";
    case AtlasProfileKind::Auto:
        return "auto";
    case AtlasProfileKind::Balanced:
        return "balanced";
    case AtlasProfileKind::Desktop:
        return "desktop";
    case AtlasProfileKind::LongCtx:
        return "longctx";
    case AtlasProfileKind::Persistent:
        return "persistent";
    case AtlasProfileKind::Memory:
        return "memory";
    case AtlasProfileKind::Exact:
        return "exact";
    }
    return "raw";
}

AtlasProfileKind resolve_atlas_profile_kind(AtlasProfileKind requested,
                                            ArtifactFamilyHint family) noexcept {
    if (requested != AtlasProfileKind::Auto) { return requested; }
    switch (family) {
    case ArtifactFamilyHint::MuseGlimmer:
        return AtlasProfileKind::Balanced;
    case ArtifactFamilyHint::Qwen4Exp:
        return AtlasProfileKind::Persistent;
    case ArtifactFamilyHint::Generic:
    case ArtifactFamilyHint::Unknown:
        return AtlasProfileKind::Balanced;
    }
    return AtlasProfileKind::Balanced;
}

ArtifactProfileHints inspect_artifact_profile_hints(
    const std::filesystem::path& artifact_path) noexcept {
    ArtifactProfileHints hints;
    std::error_code ec;
    if (artifact_path.empty() || !std::filesystem::is_regular_file(artifact_path, ec)) {
        return hints;
    }
    try {
        const artifact::Reader reader(artifact_path);
        const auto& dir = reader.directory();
        hints.has_dflash2 = dir.components.contains("dflash2");
        hints.has_mtp     = dir.components.contains("mtp");

        if (const auto text_it = dir.components.find("text"); text_it != dir.components.end()) {
            const auto& cfg = text_it->second.config;
            if (cfg.contains("architectures") && cfg["architectures"].is_array() &&
                !cfg["architectures"].empty() && cfg["architectures"][0].is_string()) {
                const std::string arch = cfg["architectures"][0].get<std::string>();
                if (arch == "MuseGlimmerForCausalLM") {
                    hints.family = ArtifactFamilyHint::MuseGlimmer;
                } else if (arch == "Qwen4ExpForCausalLM") {
                    hints.family = ArtifactFamilyHint::Qwen4Exp;
                } else {
                    hints.family = ArtifactFamilyHint::Generic;
                }
            } else {
                hints.family = ArtifactFamilyHint::Generic;
            }
        }

        if (const auto ng_it = dir.components.find("ngram");
            ng_it != dir.components.end() && !dir.bindings.contains("ngram/table")) {
            hints.needs_external_ngram = true;
            hints.ngram_table_sha256   = ng_it->second.config.value("table_sha256", std::string());
            hints.discovered_ngram_table = find_matching_sibling_ngram_table(
                artifact_path, ng_it->second.config, hints.ngram_table_sha256);
        }
    } catch (const std::exception&) {
        return ArtifactProfileHints{};
    }
    return hints;
}

bool ngram_table_configs_compatible(std::string_view model_ngram_json,
                                    std::string_view table_ngram_json) noexcept {
    try {
        const auto m = nlohmann::json::parse(model_ngram_json);
        const auto t = nlohmann::json::parse(table_ngram_json);
        return ngram_configs_match_geometry(m, t);
    } catch (const std::exception&) {
        return false;
    }
}

bool is_atlas_cache_dir_writable(const std::filesystem::path& dir) noexcept {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) { return false; }
#ifdef _WIN32
    return true;
#else
    return ::access(dir.c_str(), W_OK | X_OK) == 0;
#endif
}

std::pair<AtlasProfileKind, std::vector<std::string>> build_atlas_profile_layer(
    AtlasProfileKind requested, const ArtifactProfileHints& hints,
    const std::filesystem::path& disk_cache_root, bool disk_cache_writable) {
    if (requested == AtlasProfileKind::Raw) { return {AtlasProfileKind::Raw, {}}; }

    const AtlasProfileKind resolved = resolve_atlas_profile_kind(requested, hints.family);
    std::vector<std::string> args;

    if (hints.family == ArtifactFamilyHint::MuseGlimmer) {
        args.insert(args.end(), {"--host-weight-policy", "evict",
                                 "--tier-planner", "quartet-cost-aware",
                                 "--recover-invariant-failures"});
        switch (resolved) {
        case AtlasProfileKind::Exact:
            args.insert(args.end(), {"--nvfp4-w4a16",
                                     "--kv-dtype", "bf16",
                                     "--max-context", "32768",
                                     "--max-concurrency", "1",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "8192",
                                     "--host-cache-reserve-mib", "8192"});
            if (hints.has_dflash2) {
                args.insert(args.end(), {"--spec", "dflash2",
                                         "--draft-tokens", "7",
                                         "--draft-gemv-order"});
            }
            break;
        case AtlasProfileKind::LongCtx:
            args.insert(args.end(), {"--kv-dtype", "k8v4",
                                     "--max-context", "131072",
                                     "--max-concurrency", "4",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "8192",
                                     "--host-cache-reserve-mib", "8192"});
            if (hints.has_dflash2) {
                args.insert(args.end(), {"--spec", "dflash2",
                                         "--draft-tokens", "7",
                                         "--lookup-ngram", "8"});
            }
            append_disk_kv_args(args, disk_cache_root, disk_cache_writable);
            break;
        case AtlasProfileKind::Desktop:
            args.insert(args.end(), {"--kv-dtype", "int8",
                                     "--max-context", "65536",
                                     "--max-concurrency", "8",
                                     "--think-stitch", "tool-gap-spec",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "8192",
                                     "--host-cache-reserve-mib", "8192"});
            if (hints.has_dflash2) {
                args.insert(args.end(), {"--spec", "dflash2",
                                         "--draft-tokens", "7",
                                         "--lookup-ngram", "8"});
            }
            append_disk_kv_args(args, disk_cache_root, disk_cache_writable);
            break;
        case AtlasProfileKind::Memory:
            args.insert(args.end(), {"--kv-dtype", "int8",
                                     "--max-context", "65536",
                                     "--max-concurrency", "8",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "8192",
                                     "--host-cache-reserve-mib", "8192"});
            if (hints.has_dflash2) {
                args.insert(args.end(), {"--spec", "dflash2",
                                         "--draft-tokens", "7",
                                         "--lookup-ngram", "8"});
            }
            break;
        case AtlasProfileKind::Balanced:
        case AtlasProfileKind::Persistent:
        case AtlasProfileKind::Auto:
        case AtlasProfileKind::Raw:
            args.insert(args.end(), {"--kv-dtype", "int8",
                                     "--max-context", "65536",
                                     "--max-concurrency", "8",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "8192",
                                     "--host-cache-reserve-mib", "8192"});
            if (hints.has_dflash2) {
                args.insert(args.end(), {"--spec", "dflash2",
                                         "--draft-tokens", "7",
                                         "--lookup-ngram", "8"});
            }
            append_disk_kv_args(args, disk_cache_root, disk_cache_writable);
            break;
        }
        return {resolved, std::move(args)};
    }

    if (hints.family == ArtifactFamilyHint::Qwen4Exp) {
        args.insert(args.end(), {"--host-weight-policy", "evict",
                                 "--tier-planner", "quartet-cost-aware"});
        if (!hints.discovered_ngram_table.empty()) {
            args.insert(args.end(), {"--ngram-table", hints.discovered_ngram_table.string(),
                                     "--ngram-residency", "disk",
                                     "--ngram-io", "direct"});
        }
        switch (resolved) {
        case AtlasProfileKind::Exact:
            args.insert(args.end(), {"--kv-dtype", "rk8v4",
                                     "--max-context", "32768",
                                     "--max-concurrency", "8",
                                     "--spec", "none",
                                     "--qwen4-fixed-rows",
                                     "--resting-state-codec", "fp32",
                                     "--decode-rounds-per-prefill", "32"});
            break;
        case AtlasProfileKind::LongCtx:
            args.insert(args.end(), {"--kv-dtype", "rk8v4",
                                     "--max-context", "65536",
                                     "--max-concurrency", "4",
                                     "--spec", "none",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "4096",
                                     "--host-cache-reserve-mib", "6144"});
            append_disk_kv_args(args, disk_cache_root, disk_cache_writable);
            break;
        case AtlasProfileKind::Desktop:
            args.insert(args.end(), {"--kv-dtype", "rk8v4",
                                     "--max-context", "32768",
                                     "--max-concurrency", "8",
                                     "--think-stitch", "tool-gap-spec",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "4096",
                                     "--host-cache-reserve-mib", "6144"});
            if (hints.has_mtp) {
                args.insert(args.end(), {"--spec", "mtp",
                                         "--draft-tokens", "4",
                                         "--lookup-ngram", "8"});
            } else {
                args.insert(args.end(), {"--spec", "none"});
            }
            append_disk_kv_args(args, disk_cache_root, disk_cache_writable);
            break;
        case AtlasProfileKind::Memory:
            args.insert(args.end(), {"--kv-dtype", "rk8v4",
                                     "--max-context", "32768",
                                     "--max-concurrency", "8",
                                     "--spec", "none",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "4096",
                                     "--host-cache-reserve-mib", "6144"});
            break;
        case AtlasProfileKind::Persistent:
        case AtlasProfileKind::Balanced:
        case AtlasProfileKind::Auto:
        case AtlasProfileKind::Raw:
            args.insert(args.end(), {"--kv-dtype", "rk8v4",
                                     "--max-context", "32768",
                                     "--max-concurrency", "8",
                                     "--spec", "none",
                                     "--host-cache-mib", "auto",
                                     "--host-cache-max-mib", "4096",
                                     "--host-cache-reserve-mib", "6144"});
            append_disk_kv_args(args, disk_cache_root, disk_cache_writable);
            break;
        }
        return {resolved, std::move(args)};
    }

    // Generic / unknown artifact: safe universal AtlasInfer residency & planner defaults.
    args.insert(args.end(), {"--host-weight-policy", "evict",
                             "--tier-planner", "quartet-cost-aware",
                             "--host-cache-mib", "auto"});
    if (resolved != AtlasProfileKind::Memory && resolved != AtlasProfileKind::Exact) {
        append_disk_kv_args(args, disk_cache_root, disk_cache_writable);
    }
    return {resolved, std::move(args)};
}

} // namespace ninfer::serve
