#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ninfer {

// KV precision policy for Qwen4 sparse-attention paged KV pools (--kv-policy).
enum class KvPolicy : std::uint8_t {
    Vanilla   = 0, // Pure --kv-dtype storage across 100% of KV pages (v0.1.0 baseline).
    AnchorQsa = 1, // NVFP4 main pool + static <= budget_pct% INT8-group64 Anchor Key Overlay.
};

[[nodiscard]] inline std::optional<KvPolicy> parse_kv_policy(std::string_view value) noexcept {
    if (value == "nvfp4-vanilla" || value == "vanilla") { return KvPolicy::Vanilla; }
    if (value == "nvfp4-anchor-qsa" || value == "anchor-qsa") { return KvPolicy::AnchorQsa; }
    return std::nullopt;
}

[[nodiscard]] inline constexpr std::string_view kv_policy_name(KvPolicy policy) noexcept {
    switch (policy) {
    case KvPolicy::Vanilla: return "nvfp4-vanilla";
    case KvPolicy::AnchorQsa: return "nvfp4-anchor-qsa";
    }
    return "nvfp4-vanilla";
}

// Order-independent validation/defaulting of --kv-anchor-budget-pct after CLI parsing.
[[nodiscard]] inline std::uint32_t
resolve_kv_anchor_budget_pct(KvPolicy policy, std::optional<std::uint32_t> explicit_pct) {
    if (explicit_pct.has_value() && *explicit_pct > 25U) {
        throw std::invalid_argument("--kv-anchor-budget-pct must be in 0..25");
    }
    if (policy == KvPolicy::Vanilla) { return 0U; }
    if (!explicit_pct.has_value()) { return 8U; }
    if (*explicit_pct == 0U) {
        throw std::invalid_argument(
            "--kv-policy=nvfp4-anchor-qsa requires --kv-anchor-budget-pct in 1..25");
    }
    return *explicit_pct;
}

// Resting VRAM prefix-snapshot state compression codec (--resting-state-codec).
// Active running slots always execute exact FP32 GDN & QSA indexer states ("Run Exact"), while
// resting snapshots in Qwen4VramPrefixTree can compress GDN ssm & pooled keys 4x via per-128-row
// symmetric INT8 + FP16 scale ("Rest Compressed", reclaiming ~1.3 GiB VRAM on 32 GB GPUs).
enum class RestingStateCodec : std::uint8_t {
    Fp32          = 0,
    Int8PerRow128 = 1,
};

[[nodiscard]] inline std::optional<RestingStateCodec>
parse_resting_state_codec(std::string_view value) noexcept {
    if (value == "fp32") { return RestingStateCodec::Fp32; }
    if (value == "int8") { return RestingStateCodec::Int8PerRow128; }
    return std::nullopt;
}

[[nodiscard]] inline constexpr std::string_view
resting_state_codec_name(RestingStateCodec codec) noexcept {
    switch (codec) {
    case RestingStateCodec::Fp32: return "fp32";
    case RestingStateCodec::Int8PerRow128: return "int8";
    }
    return "int8";
}

#ifdef __CUDACC__
#define NINFER_ANCHOR_HD __host__ __device__
#else
#define NINFER_ANCHOR_HD
#endif

// Cross-page Empirical-Bayes normalized QSA hit score for logical 64-token page `lp` touched
// during a pass covering `[pos0, pos0 + tokens)`.
//   - On multi-page prefill chunks (`tokens >= 512`), self-page queries (`q_pos < (lp+1)*64`) are
//     excluded so intra-page local diagonal hits cannot inflate tail pages, and the denominator
//     applies Empirical-Bayes shrinkage `(cross_page_eligible + 256)` so tiny-sample chunk-tail
//     pages cannot evict true cross-page anchors while still allowing promotions on 1024-tok chunks.
//   - On small decode/continuation chunks (`tokens < 512`), uses the standard causal window.
//   - Root logical pages (`lp < 4`, first 256 tokens `System + Tools`) receive a priority floor.
[[nodiscard]] NINFER_ANCHOR_HD inline constexpr std::uint32_t
compute_anchor_chunk_page_score(std::uint32_t raw_hits, std::int32_t pos0, std::int32_t tokens,
                                std::int32_t lp) noexcept {
    const std::int32_t window_q   = tokens > 64 ? tokens : 64;
    const std::int32_t page_start = lp * 64;
    const std::int32_t end_q      = pos0 + (tokens > 0 ? tokens : 1);
    std::int32_t denom            = 64;
    if (tokens >= 512) {
        const std::int32_t cross_start    = page_start + 64;
        const std::int32_t first_q        = pos0 > cross_start ? pos0 : cross_start;
        const std::int32_t cross_eligible = end_q > first_q ? (end_q - first_q) : 0;
        denom                             = cross_eligible + 256; // Empirical-Bayes prior tau_0 = 256
    } else {
        const std::int32_t first_q  = pos0 > page_start ? pos0 : page_start;
        const std::int32_t span_q   = end_q - first_q;
        denom                       = span_q > 16 ? span_q : 16;
    }
    std::uint32_t score = 0U;
    if (raw_hits > 0U) {
        const std::uint64_t num =
            std::uint64_t(raw_hits) * std::uint64_t(window_q) + std::uint64_t(denom / 2);
        const std::uint64_t val = num / std::uint64_t(denom);
        score = val > 0x3fffffffULL ? 0x3fffffffU : static_cast<std::uint32_t>(val);
        if (score == 0U) { score = 1U; }
    }
    if (lp >= 0 && lp < 4) {
        score += static_cast<std::uint32_t>(window_q);
    }
    return score;
}

#undef NINFER_ANCHOR_HD

struct KvAnchorTelemetry {
    KvPolicy policy                 = KvPolicy::Vanilla;
    std::uint32_t budget_pct        = 0;
    std::uint64_t anchor_pages_used = 0;
    std::uint64_t anchor_pages_cap  = 0;
    std::uint64_t promotions_total  = 0;
    std::uint64_t demotions_total   = 0;
};

// Thread-safe process-level telemetry bridge for :8081/metrics without stalling CUDA streams.
void register_kv_anchor_telemetry_source(const void* owner,
                                         std::function<KvAnchorTelemetry()> provider) noexcept;
void clear_kv_anchor_telemetry_source(const void* owner) noexcept;
[[nodiscard]] KvAnchorTelemetry snapshot_kv_anchor_telemetry() noexcept;

} // namespace ninfer
