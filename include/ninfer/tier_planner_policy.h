#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace ninfer {

// Context-cache tiering & eviction policy (--tier-planner).
enum class TierPlannerPolicy : std::uint8_t {
    LruUniform            = 0, // Uniform LRU eviction (v0.1.0 baseline).
    RoundRobinTail        = 1, // Round-robin tail protection across active sessions.
    QuartetCostAware      = 2, // Quadratic recompute-vs-restore byte-normalized aging GDS + provenance.
    GdsFlashStates        = 3, // Naive total-byte aging GDS (without ancestor fallback / shared exclusion).
    GdsFlashStatesTrue    = 4, // Faithful FlashStates Eq.(7): ancestor-fallback recompute / exclusive bytes.
    GdsStateTier          = 5, // StateTier Eq.(2): ancestor-fallback recompute / exclusive bytes * (1 + hits).
    QuartetProvenanceOnly = 6, // Factor ablation: provenance weighting pi only (no reuse multiplier).
    QuartetReuseOnly      = 7, // Factor ablation: bounded reuse (1 + min(h, h_cap)) only (no provenance).
};

[[nodiscard]] inline std::optional<TierPlannerPolicy>
parse_tier_planner_policy(std::string_view value) noexcept {
    if (value == "lru-uniform") { return TierPlannerPolicy::LruUniform; }
    if (value == "rr-tail") { return TierPlannerPolicy::RoundRobinTail; }
    if (value == "quartet-cost-aware") { return TierPlannerPolicy::QuartetCostAware; }
    if (value == "gds-flashstates") { return TierPlannerPolicy::GdsFlashStates; }
    if (value == "gds-flashstates-true") { return TierPlannerPolicy::GdsFlashStatesTrue; }
    if (value == "gds-statetier") { return TierPlannerPolicy::GdsStateTier; }
    if (value == "quartet-prov-only") { return TierPlannerPolicy::QuartetProvenanceOnly; }
    if (value == "quartet-reuse-only") { return TierPlannerPolicy::QuartetReuseOnly; }
    return std::nullopt;
}

[[nodiscard]] inline constexpr std::string_view
tier_planner_policy_name(TierPlannerPolicy policy) noexcept {
    switch (policy) {
    case TierPlannerPolicy::LruUniform: return "lru-uniform";
    case TierPlannerPolicy::RoundRobinTail: return "rr-tail";
    case TierPlannerPolicy::QuartetCostAware: return "quartet-cost-aware";
    case TierPlannerPolicy::GdsFlashStates: return "gds-flashstates";
    case TierPlannerPolicy::GdsFlashStatesTrue: return "gds-flashstates-true";
    case TierPlannerPolicy::GdsStateTier: return "gds-statetier";
    case TierPlannerPolicy::QuartetProvenanceOnly: return "quartet-prov-only";
    case TierPlannerPolicy::QuartetReuseOnly: return "quartet-reuse-only";
    }
    return "lru-uniform";
}

// Empirically calibrated weakly-superlinear prefill cost model T(L) = a*L + b*L^2 (nanoseconds)
// fitted to RTX 5090 D 1K..256K measurements (`quadratic_cost_calibration_256k.json`, R^2=0.999965):
// linear base ~77.77 ms/Ktok plus QSA Indexer O(L^2/r) term ~3.05e-8 ms/tok^2.
[[nodiscard]] inline constexpr double quadratic_prefill_cost_ns(std::uint32_t tokens) noexcept {
    const double L     = static_cast<double>(tokens);
    constexpr double a = 77774.0; // 77.774 ms / Ktok linear base on RTX 5090 D
    constexpr double b = 0.0305;  // 3.05e-8 ms / tok^2 QSA superlinear term (1K..256K fit)
    return a * L + b * L * L;
}

struct QuartetEvictionCandidate {
    std::size_t index             = 0;
    std::uint32_t frontier_tokens = 0;
    std::uint32_t total_pages     = 0;
    std::uint32_t unshared_pages  = 0;
    std::uint64_t last_used_seq   = 0;
    std::uint64_t idle_ms         = 0;
    bool has_disk_tier            = false;
    bool is_anchor_or_shared      = false;
    std::uint32_t reuse_hits      = 0;
};

// Selects the lowest-utility eviction victim under `policy` (std::nullopt only if empty).
[[nodiscard]] std::optional<std::size_t>
select_quartet_eviction_victim(TierPlannerPolicy policy,
                               std::span<const QuartetEvictionCandidate> candidates) noexcept;

enum class TierRestoreKind : std::uint8_t {
    Vram = 0,
    Ram  = 1,
    Nvme = 2,
};

struct TierPlannerTelemetry {
    std::uint64_t restore_vram_total             = 0;
    std::uint64_t restore_ram_total              = 0;
    std::uint64_t restore_nvme_total             = 0;
    std::uint64_t recompute_avoided_tokens_total = 0;
    std::uint64_t collapse_protected_total       = 0;
    std::uint64_t rr_tail_evictions_total        = 0;
};

void record_tier_restore(TierRestoreKind kind, std::uint64_t avoided_tokens) noexcept;
void record_tier_collapse_protected() noexcept;
void record_tier_rr_tail_eviction() noexcept;
[[nodiscard]] TierPlannerTelemetry snapshot_tier_planner_telemetry() noexcept;

} // namespace ninfer
