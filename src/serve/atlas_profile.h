#pragma once

// Built-in AtlasInfer deployment profiles (--profile raw|auto|balanced|desktop|longctx|persistent|memory|exact).
// Expands certified model-family defaults as the lowest-precedence option layer before any
// `--config FILE` and CLI arguments, so explicit flags always override profile defaults cleanly.

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {

enum class AtlasProfileKind {
    Raw,
    Auto,
    Balanced,
    Desktop,
    LongCtx,
    Persistent,
    Memory,
    Exact,
};

enum class ArtifactFamilyHint {
    Unknown,
    MuseGlimmer,
    Qwen4Exp,
    Generic,
};

struct ArtifactProfileHints {
    ArtifactFamilyHint family = ArtifactFamilyHint::Unknown;
    bool has_dflash2          = false;
    bool has_mtp              = false;
    bool needs_external_ngram = false;
    std::string ngram_table_sha256;
    std::filesystem::path discovered_ngram_table;
};

[[nodiscard]] std::optional<AtlasProfileKind> parse_atlas_profile(std::string_view text) noexcept;
[[nodiscard]] std::string_view atlas_profile_name(AtlasProfileKind kind) noexcept;

// Resolves `Auto` into a concrete model-family profile; leaves explicit profile names intact.
[[nodiscard]] AtlasProfileKind resolve_atlas_profile_kind(AtlasProfileKind requested,
                                                          ArtifactFamilyHint family) noexcept;

// Reads only the `.ninfer` directory header (<1 ms, no weight IO) to detect model family,
// embedded drafters, and any matching sibling external n-gram table (preferring exact
// table_sha256 match, falling back to exact hash-constants & geometry compatibility across
// row formats such as BF16/IQ4/Q8_0, matching ngram_component.cpp).
// Never throws; missing or non-artifact paths yield ArtifactFamilyHint::Unknown.
[[nodiscard]] ArtifactProfileHints inspect_artifact_profile_hints(
    const std::filesystem::path& artifact_path) noexcept;

// Pure compatibility predicate comparing two serialized `ngram` component config JSON objects
// by the exact hash-constants and geometry contract (independent of row format / table_sha256).
[[nodiscard]] bool ngram_table_configs_compatible(std::string_view model_ngram_json,
                                                  std::string_view table_ngram_json) noexcept;

// Returns true iff `dir` exists as a directory and is writable by the current process UID/GID.
[[nodiscard]] bool is_atlas_cache_dir_writable(const std::filesystem::path& dir) noexcept;

// Builds the lowest-precedence CLI argument layer for the resolved profile.
// Returns {resolved_profile_kind, arguments}. For Raw, returns {Raw, {}}.
[[nodiscard]] std::pair<AtlasProfileKind, std::vector<std::string>> build_atlas_profile_layer(
    AtlasProfileKind requested, const ArtifactProfileHints& hints,
    const std::filesystem::path& disk_cache_root, bool disk_cache_writable);

} // namespace ninfer::serve
