// Gate-0 unit test for Quartet-Asymmetric Cost-Aware Tier Planner (anti-collapse eviction).
#include "ninfer/tier_planner_policy.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_policy_parsing() {
    check(parse_tier_planner_policy("lru-uniform") == TierPlannerPolicy::LruUniform, "lru-uniform");
    check(parse_tier_planner_policy("rr-tail") == TierPlannerPolicy::RoundRobinTail, "rr-tail");
    check(parse_tier_planner_policy("quartet-cost-aware") == TierPlannerPolicy::QuartetCostAware,
          "quartet-cost-aware");
    check(!parse_tier_planner_policy("bogus").has_value(), "reject bogus");
    check(tier_planner_policy_name(TierPlannerPolicy::QuartetCostAware) == "quartet-cost-aware",
          "name quartet");
}

struct SimImage {
    int id                   = 0;
    std::uint32_t tokens     = 0;
    std::uint32_t total_pg   = 0;
    std::uint32_t unshared   = 0;
    std::uint64_t last_used  = 0;
    std::uint64_t idle_ms    = 0;
    bool resident            = true;
    bool active_tool_session = false;
};

std::uint64_t simulate_8way_recompute(TierPlannerPolicy policy) {
    // 1 main + 7 subagents sharing a 32K root (32 pages), plus 4 cold abandoned sessions (64K each)
    // Budget holds 260 unshared pages; incoming turn needs 80 pages.
    std::vector<SimImage> imgs;
    // Active 8-way coding agent sessions inside their 1..8s tool-call window (slightly older LRU
    // than freshly-arrived one-shot cold noise queries, or mixed ages)
    for (int i = 0; i < 8; ++i) {
        imgs.push_back(SimImage{
            .id                  = i,
            .tokens              = 96000,
            .total_pg            = 96,
            .unshared            = 64,
            .last_used           = static_cast<std::uint64_t>(10 + i),
            .idle_ms             = static_cast<std::uint64_t>(2000 + i * 1000), // <= 15s tool window
            .resident            = true,
            .active_tool_session = true,
        });
    }
    // 4 cold/abandoned short-prefix noise sessions (no shared root, idle > 60s, more recent LRU tick
    // due to background health/one-shot queries)
    for (int i = 0; i < 4; ++i) {
        imgs.push_back(SimImage{
            .id                  = 100 + i,
            .tokens              = 16000,
            .total_pg            = 32,
            .unshared            = 32,
            .last_used           = static_cast<std::uint64_t>(50 + i),
            .idle_ms             = static_cast<std::uint64_t>(90000 + i * 5000), // > 60s cold
            .resident            = true,
            .active_tool_session = false,
        });
    }

    // Evict until >= 128 unshared pages are reclaimed
    std::uint32_t reclaimed = 0;
    while (reclaimed < 128) {
        std::vector<QuartetEvictionCandidate> cands;
        for (std::size_t i = 0; i < imgs.size(); ++i) {
            if (!imgs[i].resident) continue;
            cands.push_back(QuartetEvictionCandidate{
                .index          = i,
                .frontier_tokens = imgs[i].tokens,
                .total_pages    = imgs[i].total_pg,
                .unshared_pages = imgs[i].unshared,
                .last_used_seq  = imgs[i].last_used,
                .idle_ms        = imgs[i].idle_ms,
                .has_disk_tier  = true,
            });
        }
        const auto victim = select_quartet_eviction_victim(policy, cands);
        check(victim.has_value(), "victim must exist");
        imgs[*victim].resident = false;
        reclaimed += imgs[*victim].unshared;
    }

    // Now all 8 active coding agent sessions return from their tool calls; evicted ones recompute!
    std::uint64_t recomputed_tokens = 0;
    for (const auto& img : imgs) {
        if (img.active_tool_session && !img.resident) {
            recomputed_tokens += img.tokens;
        }
    }
    return recomputed_tokens;
}

void test_quartet_planner_prevents_8way_shared_prefix_collapse() {
    const std::uint64_t lru_recompute = simulate_8way_recompute(TierPlannerPolicy::LruUniform);
    const std::uint64_t quartet_recompute =
        simulate_8way_recompute(TierPlannerPolicy::QuartetCostAware);
    check(lru_recompute >= 192000, "LRU must suffer cascading eviction of active 96K sessions");
    check(quartet_recompute == 0, "QuartetCostAware must evict cold 90s sessions first -> 0 active recompute");
    check(quartet_recompute * 10 <= lru_recompute * 6,
          "QuartetCostAware must reduce recomputed tokens by >= 40%");

    // Verify zero-unshared-page image is skipped over an image with reclaimable pages
    std::vector<QuartetEvictionCandidate> shared_cands = {
        {.index = 0, .frontier_tokens = 32000, .total_pages = 32, .unshared_pages = 0, .last_used_seq = 1, .idle_ms = 50000, .has_disk_tier = false},
        {.index = 1, .frontier_tokens = 32000, .total_pages = 32, .unshared_pages = 32, .last_used_seq = 5, .idle_ms = 50000, .has_disk_tier = false},
    };
    const auto v = select_quartet_eviction_victim(TierPlannerPolicy::QuartetCostAware, shared_cands);
    check(v.has_value() && *v == 1, "must prefer evicting image with unshared reclaimable pages");
}

void test_quartet_protects_8192_shared_anchor_over_8260_dead_private_endpoint() {
    // Reproduces the exact v0.2.0 C=8 regression: an 8,260-token finished PrivateEndpoint
    // (never reused) must be evicted before an 8,192-token active shared/turn anchor, both
    // with and without a disk tier.
    for (bool has_disk : {false, true}) {
        std::vector<QuartetEvictionCandidate> cands = {
            {
                .index               = 0,
                .frontier_tokens     = 8192,
                .total_pages         = 17,
                .unshared_pages      = 17,
                .last_used_seq       = 1, // older LRU
                .idle_ms             = 2000,
                .has_disk_tier       = has_disk,
                .is_anchor_or_shared = true,
                .reuse_hits          = 1,
            },
            {
                .index               = 1,
                .frontier_tokens     = 8260,
                .total_pages         = 17,
                .unshared_pages      = 17,
                .last_used_seq       = 10, // newer LRU, longer dead PrivateEndpoint
                .idle_ms             = 500,
                .has_disk_tier       = has_disk,
                .is_anchor_or_shared = false,
                .reuse_hits          = 0,
            },
        };
        const auto victim =
            select_quartet_eviction_victim(TierPlannerPolicy::QuartetCostAware, cands);
        check(victim.has_value() && *victim == 1,
              "Quartet must evict dead 8260-token PrivateEndpoint over 8192-token shared anchor");
    }
}

void test_quartet_disk_tier_scores_by_nvme_restore_cost() {
    // With a disk tier, two equal-provenance candidates in the same idle window: the one with
    // higher reuse_hits (more avoided NVMe restores) must be retained over a 0-hit entry.
    std::vector<QuartetEvictionCandidate> cands = {
        {
            .index               = 0,
            .frontier_tokens     = 16384,
            .total_pages         = 32,
            .unshared_pages      = 32,
            .last_used_seq       = 1,
            .idle_ms             = 1000,
            .has_disk_tier       = true,
            .is_anchor_or_shared = true,
            .reuse_hits          = 4,
        },
        {
            .index               = 1,
            .frontier_tokens     = 20000,
            .total_pages         = 40,
            .unshared_pages      = 40,
            .last_used_seq       = 5,
            .idle_ms             = 1000,
            .has_disk_tier       = true,
            .is_anchor_or_shared = true,
            .reuse_hits          = 0,
        },
    };
    const auto victim =
        select_quartet_eviction_victim(TierPlannerPolicy::QuartetCostAware, cands);
    check(victim.has_value() && *victim == 1,
          "Quartet with disk tier must retain high-hit shared anchor over 0-hit entry");
}

void test_calibrated_quadratic_cost_matches_rtx5090d_fit() {
    // RTX 5090 D 1K..256K empirical calibration: ~77.8 ms at 1K, ~22.1 s at 258K.
    const double ms_1k   = quadratic_prefill_cost_ns(1000) * 1.0e-6;
    const double ms_256k = quadratic_prefill_cost_ns(262144) * 1.0e-6;
    check(ms_1k >= 75.0 && ms_1k <= 81.0, "1K cost must match RTX 5090 D ~77.8 ms calibration");
    check(ms_256k >= 21500.0 && ms_256k <= 23500.0,
          "256K cost must match RTX 5090 D ~22.4 s calibration");
}

} // namespace

int main() {
    test_policy_parsing();
    test_quartet_planner_prevents_8way_shared_prefix_collapse();
    test_quartet_protects_8192_shared_anchor_over_8260_dead_private_endpoint();
    test_quartet_disk_tier_scores_by_nvme_restore_cost();
    test_calibrated_quadratic_cost_matches_rtx5090d_fit();
    std::cout << "PASS: atlas_quartet_tier_planner_test\n";
    return 0;
}
