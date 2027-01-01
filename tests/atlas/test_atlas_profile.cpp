#include "serve/atlas_profile.h"
#include "serve/serve_options.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::serve;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL test_atlas_profile.cpp:" << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

product::CommandLine make_cmd(std::string artifact,
                              std::vector<std::vector<std::string>> layer_args) {
    product::CommandLine cmd;
    cmd.program  = "atlasinfer-serve";
    cmd.artifact = std::move(artifact);
    for (std::size_t i = 0; i < layer_args.size(); ++i) {
        cmd.layers.push_back(
            {.source = "layer" + std::to_string(i), .arguments = std::move(layer_args[i])});
    }
    return cmd;
}

void test_raw_default_preserves_upstream_semantics() {
    ArtifactProfileHints muse;
    muse.family      = ArtifactFamilyHint::MuseGlimmer;
    muse.has_dflash2 = true;

    const auto opts = parse_serve_options_with_profile_hints(
        make_cmd("/models/muse.ninfer", {{"--host", "0.0.0.0", "--port", "8080"}}),
        muse, "/cache", true);
    CHECK(opts.atlas_profile == "raw");
    CHECK(opts.max_concurrency == 1);
    CHECK(opts.max_context == 8192);
    CHECK(opts.tier_planner == TierPlannerPolicy::LruUniform);
    CHECK(opts.context_cache.disk_kv_path.empty());
}

void test_atlasfabric_managed_muse_auto_profile_without_cache_mount() {
    // Exact AtlasFabric 0.1.72+ launch shape:
    //   Layer 0 (entrypoint): host/port/admin-host/admin-port + profile=auto
    //   Layer 1 (serve.conf): admin-token + model-id
    //   Layer 2 (CLI):        optional --max-context 32768
    // Read-only container with no writable /cache -> disk_kv must stay disabled cleanly!
    ArtifactProfileHints muse;
    muse.family      = ArtifactFamilyHint::MuseGlimmer;
    muse.has_dflash2 = true;

    const auto opts = parse_serve_options_with_profile_hints(
        make_cmd("/models/muse.ninfer",
                 {
                     {"--host", "0.0.0.0", "--port", "8080", "--admin-host", "0.0.0.0",
                      "--admin-port", "8081", "--profile", "auto"},
                     {"--admin-token", "0123456789abcdef", "--model-id", "muse-glimmer-1.5-30b-nvfp4"},
                     {"--max-context", "32768"},
                 }),
        muse, "/cache", /*disk_cache_writable=*/false);

    CHECK(opts.atlas_profile == "balanced");
    CHECK(opts.kv_cache == KvCacheStorage::Int8Group64);
    CHECK(!opts.kv_cache_automatic);
    CHECK(opts.tier_planner == TierPlannerPolicy::QuartetCostAware);
    CHECK(opts.host_weight_policy == HostWeightPolicy::Evict);
    CHECK(opts.recover_invariant_failures);
    CHECK(opts.max_concurrency == 8);
    CHECK(opts.max_context == 32768); // explicit CLI override beats profile's 65536
    CHECK(opts.speculative.backend == SpeculativeBackend::DFlash2);
    CHECK(opts.speculative.draft_tokens == 7);
    CHECK(opts.speculative.lookup_ngram == 8);
    CHECK(opts.context_cache.host_cache_auto);
    CHECK(opts.context_cache.host_cache_max_bytes == (8192ULL << 20));
    CHECK(opts.context_cache.disk_kv_path.empty());
    CHECK(!opts.context_cache.disk_kv_async);
    CHECK(opts.admin_token == "0123456789abcdef");
    // Ensure admin-token is redacted in effective_arguments
    bool found_raw_secret = false;
    for (const auto& a : opts.effective_arguments) {
        if (a == "0123456789abcdef") { found_raw_secret = true; }
    }
    CHECK(!found_raw_secret);
}

void test_muse_auto_with_writable_cache_and_desktop_longctx_exact_profiles() {
    ArtifactProfileHints muse;
    muse.family      = ArtifactFamilyHint::MuseGlimmer;
    muse.has_dflash2 = true;

    const auto bal = parse_serve_options_with_profile_hints(
        make_cmd("/models/muse.ninfer", {{"--profile", "auto"}}), muse, "/cache", true);
    CHECK(bal.atlas_profile == "balanced");
    CHECK(bal.max_context == 65536);
    CHECK(bal.max_concurrency == 8);
    CHECK(bal.context_cache.disk_kv_path == "/cache/spill");
    CHECK(bal.context_cache.disk_kv_capacity_bytes == (32ULL << 30));
    CHECK(bal.context_cache.disk_kv_restore);
#if defined(__linux__)
    CHECK(bal.context_cache.disk_kv_async);
#endif

    const auto desk = parse_serve_options_with_profile_hints(
        make_cmd("/models/muse.ninfer", {{"--profile", "auto"}, {"--profile", "desktop"}}),
        muse, "/cache", true);
    CHECK(desk.atlas_profile == "desktop");
    CHECK(desk.think_stitch == ThinkStitchPolicy::ToolGapSpec);
    CHECK(desk.kv_cache == KvCacheStorage::Int8Group64);

    const auto lctx = parse_serve_options_with_profile_hints(
        make_cmd("/models/muse.ninfer", {{"--profile", "longctx"}}), muse, "/cache", true);
    CHECK(lctx.atlas_profile == "longctx");
    CHECK(lctx.kv_cache == KvCacheStorage::Fp8KeyNvfp4Value);
    CHECK(lctx.max_context == 131072);
    CHECK(lctx.max_concurrency == 4);

    const auto exact = parse_serve_options_with_profile_hints(
        make_cmd("/models/muse.ninfer", {{"--profile", "exact"}}), muse, "/cache", true);
    CHECK(exact.atlas_profile == "exact");
    CHECK(exact.kv_cache == KvCacheStorage::BFloat16);
    CHECK(exact.max_concurrency == 1);
    CHECK(exact.speculative.draft_gemv_order);
    CHECK(exact.context_cache.disk_kv_path.empty());
}

void test_qwen4_auto_with_discovered_ngram_and_cli_overrides() {
    ArtifactProfileHints qwen4;
    qwen4.family                 = ArtifactFamilyHint::Qwen4Exp;
    qwen4.has_mtp                = true;
    qwen4.needs_external_ngram   = true;
    qwen4.discovered_ngram_table = "/models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer";

    const auto pers = parse_serve_options_with_profile_hints(
        make_cmd("/models/qwen4.ninfer", {{"--profile", "auto"}}), qwen4, "/cache", true);
    CHECK(pers.atlas_profile == "persistent");
    CHECK(pers.kv_cache == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64);
    CHECK(pers.tier_planner == TierPlannerPolicy::QuartetCostAware);
    CHECK(pers.max_context == 32768);
    CHECK(pers.max_concurrency == 8);
    CHECK(pers.speculative.backend == SpeculativeBackend::None);
    CHECK(pers.ngram_table.path == "/models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer");
    CHECK(pers.ngram_table.residency == NgramResidency::Disk);
    CHECK(pers.ngram_table.io == NgramIo::Direct);

    // conftest.py explicit overrides must cleanly supersede profile layer!
    const auto overridden = parse_serve_options_with_profile_hints(
        make_cmd("/models/qwen4.ninfer",
                 {
                     {"--profile", "auto"},
                     {"--host-weight-policy=evict", "--kv-dtype", "nvfp4", "--max-context", "4096",
                      "--max-concurrency", "1", "--max-pending-requests", "0",
                      "--host-cache-mib", "512"},
                 }),
        qwen4, "/cache", true);
    CHECK(overridden.kv_cache == KvCacheStorage::Nvfp4Group16);
    CHECK(overridden.max_context == 4096);
    CHECK(overridden.max_concurrency == 1);
    CHECK(overridden.max_pending_requests == 0);
    CHECK(!overridden.context_cache.host_cache_auto);
    CHECK(overridden.context_cache.host_cache_budget_bytes == (512ULL << 20));

    // CLI `--qwen4-fixed-rows` must drop conflicting profile disk-kv flags automatically.
    const auto fixed_override = parse_serve_options_with_profile_hints(
        make_cmd("/models/qwen4.ninfer",
                 {
                     {"--profile", "desktop"},
                     {"--qwen4-fixed-rows"},
                 }),
        qwen4, "/cache", true);
    CHECK(fixed_override.qwen4_fixed_rows);
    CHECK(fixed_override.context_cache.disk_kv_path.empty());
    CHECK(fixed_override.think_stitch == ThinkStitchPolicy::Off);

    // CLI `--profile raw` cancels entrypoint `profile=auto`.
    const auto raw_cancel = parse_serve_options_with_profile_hints(
        make_cmd("/models/qwen4.ninfer", {{"--profile", "auto"}, {"--profile=raw"}}),
        qwen4, "/cache", true);
    CHECK(raw_cancel.atlas_profile == "raw");
    CHECK(raw_cancel.max_concurrency == 1);
    CHECK(raw_cancel.tier_planner == TierPlannerPolicy::LruUniform);
}

void test_muse_spec_none_override_drops_profile_draft_tokens() {
    ArtifactProfileHints muse;
    muse.family      = ArtifactFamilyHint::MuseGlimmer;
    muse.has_dflash2 = true;

    const auto opts = parse_serve_options_with_profile_hints(
        make_cmd("/models/muse.ninfer", {{"--profile", "auto"}, {"--spec", "none"}}),
        muse, "/cache", false);
    CHECK(opts.speculative.backend == SpeculativeBackend::None);
    CHECK(opts.speculative.draft_tokens == 0);
}

void test_invalid_profile_rejected() {
    ArtifactProfileHints muse;
    muse.family = ArtifactFamilyHint::MuseGlimmer;
    bool threw  = false;
    try {
        (void)parse_serve_options_with_profile_hints(
            make_cmd("/models/muse.ninfer", {{"--profile", "turbo_invalid"}}),
            muse, "/cache", false);
    } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void test_ngram_cross_format_geometry_compatibility() {
    const std::string model_q8 = R"({
        "architectures":["Qwen4ExpNgramTable"],"model_type":"qwen4_exp_ngram",
        "vocab_size":248320,"eos_token_id":248044,"ngram_size":3,"heads_per_ngram":8,
        "row_width":128,"rows":160003584,"multipliers":[1,2,3],"head_vocab":[10,20],
        "head_offset":[0,10],"format":"gguf_q8_0","table_sha256":"aaaa"
    })";
    const std::string table_bf16 = R"({
        "architectures":["Qwen4ExpNgramTable"],"model_type":"qwen4_exp_ngram",
        "vocab_size":248320,"eos_token_id":248044,"ngram_size":3,"heads_per_ngram":8,
        "row_width":128,"rows":160003584,"multipliers":[1,2,3],"head_vocab":[10,20],
        "head_offset":[0,10],"format":"bf16","table_sha256":"bbbb"
    })";
    const std::string wrong_rows = R"({
        "architectures":["Qwen4ExpNgramTable"],"model_type":"qwen4_exp_ngram",
        "vocab_size":248320,"eos_token_id":248044,"ngram_size":3,"heads_per_ngram":8,
        "row_width":128,"rows":999,"multipliers":[1,2,3],"head_vocab":[10,20],
        "head_offset":[0,10],"format":"bf16","table_sha256":"cccc"
    })";
    CHECK(ngram_table_configs_compatible(model_q8, table_bf16));
    CHECK(!ngram_table_configs_compatible(model_q8, wrong_rows));
    CHECK(!ngram_table_configs_compatible("{invalid", table_bf16));
}

} // namespace

int main() {
    test_raw_default_preserves_upstream_semantics();
    test_atlasfabric_managed_muse_auto_profile_without_cache_mount();
    test_muse_auto_with_writable_cache_and_desktop_longctx_exact_profiles();
    test_qwen4_auto_with_discovered_ngram_and_cli_overrides();
    test_muse_spec_none_override_drops_profile_draft_tokens();
    test_invalid_profile_rejected();
    test_ngram_cross_format_geometry_compatibility();
    if (g_failures != 0) {
        std::cerr << "atlas_profile_test FAILED (" << g_failures << " failures)\n";
        return 1;
    }
    std::cout << "atlas_profile_test PASSED (7/7)\n";
    return 0;
}
