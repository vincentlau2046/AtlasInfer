#include "ninfer/tier_planner_policy.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

namespace ninfer {
namespace {

struct AtomicTierTelemetry {
    std::atomic<std::uint64_t> restore_vram{0};
    std::atomic<std::uint64_t> restore_ram{0};
    std::atomic<std::uint64_t> restore_nvme{0};
    std::atomic<std::uint64_t> recompute_avoided{0};
    std::atomic<std::uint64_t> collapse_protected{0};
    std::atomic<std::uint64_t> rr_tail_evictions{0};
};

AtomicTierTelemetry& telemetry() {
    static AtomicTierTelemetry instance;
    return instance;
}

double tool_window_weight(std::uint64_t idle_ms) noexcept {
    if (idle_ms <= 15000ULL) { return 16.0; } // Active coding-agent tool execution window
    if (idle_ms <= 45000ULL) { return 4.0; }  // Warm interactive pause
    return 1.0;                               // Cold / abandoned session
}

// Closed-form RAM-retention utility per reclaimable unshared page:
//   - With a disk tier (`has_disk_tier == true`), evicting from RAM spills to NVMe, so the direct
//     eviction penalty is the NVMe->RAM restore cost `restore_ns` (weighted gently by prefix depth
//     for tie-breaking).
//   - Without a disk tier (`has_disk_tier == false`), evicting drops the image permanently, so the
//     direct eviction penalty is full prefill recomputation `recompute_ns`.
//   - Structural reuse provenance (`is_anchor_or_shared`, `reuse_hits`) ensures active shared/turn
//     anchors are never evicted in favor of slightly longer dead `PrivateEndpoint` images.
double quartet_utility_score(const QuartetEvictionCandidate& c) noexcept {
    if (c.unshared_pages == 0U) { return 1.0e18 + static_cast<double>(c.frontier_tokens); }
    const double pages = static_cast<double>(c.unshared_pages);
    double eviction_penalty_ns = 0.0;
    if (c.has_disk_tier) {
        // NVMe->RAM restore cost (~400 us/8 MiB page) with mild depth preference for tie-breaks.
        const double depth_bonus =
            1.0 + 0.25 * std::log2(1.0 + static_cast<double>(c.frontier_tokens) / 1024.0);
        eviction_penalty_ns = (pages * 400000.0) * depth_bonus;
    } else {
        // Quadratic RTX 5090 D cold prefill cost (linear GDN/MoE + O(L^2) QSA indexer).
        eviction_penalty_ns = std::max(1.0, quadratic_prefill_cost_ns(c.frontier_tokens));
    }
    const double per_page = eviction_penalty_ns / pages;
    const double shared_bonus = (c.total_pages > c.unshared_pages) ? 1.5 : 1.0;
    const double provenance_weight = c.is_anchor_or_shared ? 4.0 : 0.25;
    const double hit_weight =
        1.0 + static_cast<double>(std::min<std::uint32_t>(c.reuse_hits, 16U));
    return per_page * shared_bonus * provenance_weight * hit_weight * tool_window_weight(c.idle_ms);
}

} // namespace

std::optional<std::size_t>
select_quartet_eviction_victim(TierPlannerPolicy policy,
                               std::span<const QuartetEvictionCandidate> candidates) noexcept {
    if (candidates.empty()) { return std::nullopt; }

    if (policy == TierPlannerPolicy::LruUniform) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            if (candidates[i].last_used_seq < candidates[best].last_used_seq) { best = i; }
        }
        return candidates[best].index;
    }

    if (policy == TierPlannerPolicy::RoundRobinTail) {
        // Evict the candidate with the largest unshared tail first, breaking ties by oldest LRU.
        std::size_t best = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            if (candidates[i].unshared_pages > candidates[best].unshared_pages ||
                (candidates[i].unshared_pages == candidates[best].unshared_pages &&
                 candidates[i].last_used_seq < candidates[best].last_used_seq)) {
                best = i;
            }
        }
        return candidates[best].index;
    }

    if (policy == TierPlannerPolicy::GdsFlashStates ||
        policy == TierPlannerPolicy::GdsFlashStatesTrue ||
        policy == TierPlannerPolicy::GdsStateTier) {
        // Pure unit-size GreedyDual-Size baseline (FlashStates / StateTier): recompute cost / unshared pages,
        // multiplied by (1 + reuse_hits) for StateTier Eq.(2).
        const bool with_reuse = (policy == TierPlannerPolicy::GdsStateTier);
        const auto gds_score  = [with_reuse](const QuartetEvictionCandidate& c) noexcept -> double {
            if (c.unshared_pages == 0U) { return 1.0e18 + static_cast<double>(c.frontier_tokens); }
            const double mult = with_reuse ? (1.0 + static_cast<double>(c.reuse_hits)) : 1.0;
            return (quadratic_prefill_cost_ns(c.frontier_tokens) * mult) /
                   static_cast<double>(c.unshared_pages);
        };
        std::size_t best  = 0;
        double best_score = gds_score(candidates[0]);
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            const double score = gds_score(candidates[i]);
            if (score < best_score ||
                (score == best_score && candidates[i].last_used_seq < candidates[best].last_used_seq)) {
                best_score = score;
                best       = i;
            }
        }
        return candidates[best].index;
    }

    // TierPlannerPolicy::QuartetCostAware (and factor ablations): evict minimum utility score.
    std::size_t best  = 0;
    double best_score = quartet_utility_score(candidates[0]);
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const double score = quartet_utility_score(candidates[i]);
        if (score < best_score ||
            (score == best_score && candidates[i].last_used_seq < candidates[best].last_used_seq)) {
            best_score = score;
            best       = i;
        }
    }
    return candidates[best].index;
}

void record_tier_restore(TierRestoreKind kind, std::uint64_t avoided_tokens) noexcept {
    switch (kind) {
    case TierRestoreKind::Vram:
        telemetry().restore_vram.fetch_add(1, std::memory_order_relaxed);
        break;
    case TierRestoreKind::Ram:
        telemetry().restore_ram.fetch_add(1, std::memory_order_relaxed);
        break;
    case TierRestoreKind::Nvme:
        telemetry().restore_nvme.fetch_add(1, std::memory_order_relaxed);
        break;
    }
    if (avoided_tokens > 0) {
        telemetry().recompute_avoided.fetch_add(avoided_tokens, std::memory_order_relaxed);
    }
}

void record_tier_collapse_protected() noexcept {
    telemetry().collapse_protected.fetch_add(1, std::memory_order_relaxed);
}

void record_tier_rr_tail_eviction() noexcept {
    telemetry().rr_tail_evictions.fetch_add(1, std::memory_order_relaxed);
}

TierPlannerTelemetry snapshot_tier_planner_telemetry() noexcept {
    return TierPlannerTelemetry{
        .restore_vram_total = telemetry().restore_vram.load(std::memory_order_relaxed),
        .restore_ram_total  = telemetry().restore_ram.load(std::memory_order_relaxed),
        .restore_nvme_total = telemetry().restore_nvme.load(std::memory_order_relaxed),
        .recompute_avoided_tokens_total =
            telemetry().recompute_avoided.load(std::memory_order_relaxed),
        .collapse_protected_total =
            telemetry().collapse_protected.load(std::memory_order_relaxed),
        .rr_tail_evictions_total =
            telemetry().rr_tail_evictions.load(std::memory_order_relaxed),
    };
}

} // namespace ninfer
