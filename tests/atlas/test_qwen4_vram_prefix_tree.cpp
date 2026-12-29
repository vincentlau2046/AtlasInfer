#include "models/qwen4_exp/kv_page_allocator.h"
#include "ninfer/tier_planner_policy.h"
#include "runtime/engine/qwen4_vram_prefix_tree.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::PrefixReusePath;
using ninfer::TierPlannerPolicy;
using ninfer::TokenId;
using ninfer::models::qwen4_exp::KvPageAllocator;
using ninfer::runtime::ContextMediaMark;
using ninfer::runtime::Qwen4VramPrefixTree;
using ninfer::runtime::VramPrefixKind;

struct MockSnapshot {
    std::vector<std::int32_t> pages;
};

void require(bool cond, const std::string& msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

std::vector<TokenId> make_tokens(std::uint32_t n, std::int32_t seed_base = 1000) {
    std::vector<TokenId> out(n);
    for (std::uint32_t i = 0; i < n; ++i) { out[i] = seed_base + static_cast<std::int32_t>(i); }
    return out;
}

void test_prefix_match_divergence_and_zero_page_leak() {
    constexpr std::uint32_t kTotalPages = 512;
    KvPageAllocator alloc(kTotalPages);
    Qwen4VramPrefixTree<MockSnapshot> tree;
    tree.configure(/*regular_slots=*/4, /*protected_specstitch_slots=*/2);

    const auto capture = [&](MockSnapshot& snap, std::uint32_t page_count) {
        snap.pages.clear();
        for (std::uint32_t i = 0; i < page_count; ++i) {
            const std::int32_t p = alloc.allocate();
            require(p >= 0, "allocator unexpectedly exhausted during capture");
            snap.pages.push_back(p);
        }
    };
    const auto release = [&](MockSnapshot& snap) {
        for (std::int32_t p : snap.pages) { alloc.unpin(p); }
        snap.pages.clear();
    };

    // Insert an 8,448-token (132-page) shared prefix checkpoint
    auto shared_8448 = make_tokens(8448, 100);
    require(tree.put(shared_8448, {}, PrefixReusePath::SharedStablePrefix, VramPrefixKind::Regular,
                     /*drafter_follows=*/true, /*loop_cd_off=*/false,
                     [&](MockSnapshot& s) { capture(s, 132); return true; }, release),
            "put 8448 failed");
    require(alloc.used_pages() == 132, "expected 132 pages pinned");

    // Query with an 8,466-token prompt sharing 8,456 tokens (diverging after 8,456)
    auto prompt_a = make_tokens(8466, 100);
    for (std::uint32_t i = 8456; i < 8466; ++i) { prompt_a[i] = 900000 + static_cast<int>(i); }
    const auto m1 = tree.match(prompt_a, {}, /*drafting=*/true, /*whole=*/false, false);
    require(m1.found && m1.reused_tokens == 8448 && !m1.is_specstitch_clean,
            "exact 8448 prefix match failed");
    require(m1.deepest_shared_block_tokens == 8448, "expected 8448 shared block frontier");

    // Insert 8 more distinct regular entries (forcing 5 LRU evictions) and verify zero leaks
    for (int k = 0; k < 8; ++k) {
        auto tok = make_tokens(128, 50000 + k * 1000);
        require(tree.put(std::move(tok), {}, PrefixReusePath::PrivateLongAnchor,
                         VramPrefixKind::Regular, true, false,
                         [&](MockSnapshot& s) { capture(s, 2); return true; }, release),
                "regular put failed");
    }
    require(tree.occupied_regular() == 4, "regular pool should stay capped at 4");
    require(alloc.used_pages() == 8, "expected exactly 4 * 2 = 8 pages pinned after evictions");

    // Clear and verify 100% page return
    tree.clear(release);
    require(alloc.used_pages() == 0 && alloc.free_pages() == kTotalPages,
            "tree clear leaked physical KV pages");
}

void test_protected_specstitch_isolation() {
    KvPageAllocator alloc(256);
    Qwen4VramPrefixTree<MockSnapshot> tree;
    tree.configure(/*regular_slots=*/4, /*protected_specstitch_slots=*/2);

    const auto capture = [&](MockSnapshot& snap, std::uint32_t page_count) {
        snap.pages.clear();
        for (std::uint32_t i = 0; i < page_count; ++i) {
            const std::int32_t p = alloc.allocate();
            require(p >= 0, "allocator exhausted");
            snap.pages.push_back(p);
        }
    };
    const auto release = [&](MockSnapshot& snap) {
        for (std::int32_t p : snap.pages) { alloc.unpin(p); }
        snap.pages.clear();
    };

    // Publish a SpecStitchClean checkpoint at 256 tokens (4 pages)
    auto cp_clean = make_tokens(256, 7000);
    require(tree.put(cp_clean, {}, PrefixReusePath::PrivateTurnClosure,
                     VramPrefixKind::SpecStitchClean, true, false,
                     [&](MockSnapshot& s) { capture(s, 4); return true; }, release),
            "SpecStitchClean put failed");
    require(tree.occupied_protected() == 1, "expected 1 protected SpecStitch slot occupied");

    // Flood 32 regular near-tail checkpoints: must NEVER evict cp_clean!
    for (int k = 0; k < 32; ++k) {
        auto tok = make_tokens(192, 20000 + k * 500);
        require(tree.put(std::move(tok), {}, PrefixReusePath::PrivateLongAnchor,
                         VramPrefixKind::Regular, true, false,
                         [&](MockSnapshot& s) { capture(s, 3); return true; }, release),
                "regular flood put failed");
    }

    // Turn 2 arrives continuing cp_clean: must hit SpecStitchClean!
    auto turn2 = cp_clean;
    turn2.push_back(424242);
    const auto m = tree.match(turn2, {}, true, false, false);
    require(m.found && m.reused_tokens == 256 && m.is_specstitch_clean,
            "SpecStitchClean checkpoint was evicted by regular checkpoints!");

    // Evicting regular under KV pressure must NOT evict protected unless allow_protected=true
    while (tree.evict_oldest(release, /*allow_protected=*/false)) {}
    require(tree.occupied_regular() == 0 && tree.occupied_protected() == 1,
            "regular-only eviction should preserve SpecStitchClean");

    // With allow_protected=true, protected entry can be reclaimed if VRAM is critically low
    require(tree.evict_oldest(release, /*allow_protected=*/true),
            "allow_protected eviction should reclaim SpecStitchClean");
    require(tree.occupied_protected() == 0 && alloc.used_pages() == 0,
            "final eviction leaked pages");
}

void test_quartet_tier1_protects_shared_prefix_from_endpoint_churn() {
    const auto run_with_policy = [](TierPlannerPolicy policy) -> bool {
        KvPageAllocator alloc(2048);
        Qwen4VramPrefixTree<MockSnapshot> tree;
        tree.configure(/*regular_slots=*/4, /*protected_specstitch_slots=*/2, policy);

        const auto capture = [&](MockSnapshot& snap, std::uint32_t page_count) {
            snap.pages.clear();
            for (std::uint32_t i = 0; i < page_count; ++i) {
                const std::int32_t p = alloc.allocate();
                require(p >= 0, "allocator exhausted");
                snap.pages.push_back(p);
            }
        };
        const auto release = [&](MockSnapshot& snap) {
            for (std::int32_t p : snap.pages) { alloc.unpin(p); }
            snap.pages.clear();
        };

        auto shared_32k = make_tokens(32768, 100);
        require(tree.put(shared_32k, {}, PrefixReusePath::SharedStablePrefix,
                         VramPrefixKind::Regular, true, false,
                         [&](MockSnapshot& s) { capture(s, 512); return true; }, release),
                "put 32k shared failed");
        const auto m0 = tree.match(shared_32k, {}, true, true, false);
        require(m0.found, "initial 32k match failed");
        tree.touch(m0.entry_index);
        tree.touch(m0.entry_index);

        // Flood 12 short 512-token disposable PrivateEndpoint snapshots
        for (int k = 0; k < 12; ++k) {
            auto ep = make_tokens(512, 90000 + k * 1000);
            require(tree.put(std::move(ep), {}, PrefixReusePath::PrivateEndpoint,
                             VramPrefixKind::Regular, true, false,
                             [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                    "put endpoint failed");
        }

        auto probe = shared_32k;
        probe.push_back(777);
        const auto m_after = tree.match(probe, {}, true, false, false);
        const bool survived = m_after.found && m_after.reused_tokens == 32768;
        tree.clear(release);
        require(alloc.used_pages() == 0, "Quartet Tier-1 test leaked pages");
        return survived;
    };

    require(!run_with_policy(TierPlannerPolicy::LruUniform),
            "LruUniform should evict untouched 32K shared prefix after 12 newer insertions");
    require(run_with_policy(TierPlannerPolicy::QuartetCostAware),
            "QuartetCostAware must protect 32K shared reused prefix against 512-tok endpoint churn");
}

void test_zero_protected_slots_shares_regular_pool() {
    KvPageAllocator alloc(128);
    Qwen4VramPrefixTree<MockSnapshot> tree;
    tree.configure(/*regular_slots=*/2, /*protected_specstitch_slots=*/0,
                   TierPlannerPolicy::LruUniform);
    const auto capture = [&](MockSnapshot& snap, std::uint32_t n) {
        snap.pages.clear();
        for (std::uint32_t i = 0; i < n; ++i) { snap.pages.push_back(alloc.allocate()); }
    };
    const auto release = [&](MockSnapshot& snap) {
        for (std::int32_t p : snap.pages) { alloc.unpin(p); }
        snap.pages.clear();
    };

    auto cp_clean = make_tokens(256, 3000);
    require(tree.put(cp_clean, {}, PrefixReusePath::PrivateTurnClosure,
                     VramPrefixKind::SpecStitchClean, true, false,
                     [&](MockSnapshot& s) { capture(s, 4); return true; }, release),
            "put SpecStitchClean with prot=0 must fall back to regular pool");
    require(tree.occupied_regular() == 1 && tree.occupied_protected() == 0,
            "expected SpecStitchClean in regular pool when protected_slots == 0");
    auto turn2 = cp_clean;
    turn2.push_back(99);
    const auto m = tree.match(turn2, {}, true, false, false);
    require(m.found && m.is_specstitch_clean && m.reused_tokens == 256,
            "expected SpecStitchClean match from shared regular pool");
    tree.clear(release);
    require(alloc.used_pages() == 0, "prot=0 test leaked pages");
}

void test_gds_aging_clock_evicts_abandoned_zombie_anchor() {
    KvPageAllocator alloc(8192);
    Qwen4VramPrefixTree<MockSnapshot> tree;
    tree.configure(/*regular_slots=*/3, /*protected_specstitch_slots=*/1,
                   TierPlannerPolicy::QuartetCostAware);
    const auto capture = [&](MockSnapshot& snap, std::uint32_t n) {
        snap.pages.clear();
        for (std::uint32_t i = 0; i < n; ++i) { snap.pages.push_back(alloc.allocate()); }
    };
    const auto release = [&](MockSnapshot& snap) {
        for (std::int32_t p : snap.pages) { alloc.unpin(p); }
        snap.pages.clear();
    };

    // Repo A (16K shared prefix) builds up max hits = 16, then is abandoned.
    auto repo_a = make_tokens(16384, 100);
    require(tree.put(repo_a, {}, PrefixReusePath::SharedStablePrefix, VramPrefixKind::Regular, true,
                     false, [&](MockSnapshot& s) { capture(s, 256); return true; }, release),
            "put repo_a failed");
    const auto ma = tree.match(repo_a, {}, true, true, false);
    require(ma.found, "repo_a match failed");
    for (int h = 0; h < 16; ++h) { tree.touch(ma.entry_index); }

    // User switches to new 16K shared repos B_0..B_39: monotonic aging clock L_clock must advance
    // across evictions and eventually evict abandoned zombie Repo A (never pinned forever!).
    for (int k = 0; k < 40; ++k) {
        auto repo_b = make_tokens(16384, 50000 + k * 20000);
        require(tree.put(repo_b, {}, PrefixReusePath::SharedStablePrefix, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 256); return true; },
                         release),
                "put repo_b failed");
        const auto mb = tree.match(repo_b, {}, true, true, false);
        if (mb.found) { tree.touch(mb.entry_index); }
    }
    auto probe_a = repo_a;
    probe_a.push_back(1);
    const auto ma_after = tree.match(probe_a, {}, true, false, false);
    require(!ma_after.found && tree.gds_clock() > 0.0,
            "aging clock L_clock must eventually evict abandoned hits=16 zombie anchor");
    tree.clear(release);
    require(alloc.used_pages() == 0, "zombie aging test leaked pages");
}

void test_elastic_slot_budget_expands_under_rest_int8_and_zeroes_protected_when_stitch_off() {
    constexpr std::size_t kAvail = 2450ULL << 20; // ~2.4 GiB free after reserve
    const auto [reg_fp32, prot_fp32] = ninfer::runtime::compute_elastic_vram_slot_counts(
        /*concurrency=*/8, kAvail, /*per_snap=*/114ULL << 20, ninfer::ThinkStitchPolicy::Off,
        std::nullopt);
    require(prot_fp32 == 0 && reg_fp32 == 21,
            "FP32 with think_stitch=Off must allocate 0 protected slots and 21 regular slots");

    const auto [reg_int8, prot_int8] = ninfer::runtime::compute_elastic_vram_slot_counts(
        /*concurrency=*/8, kAvail, /*per_snap=*/30ULL << 20, ninfer::ThinkStitchPolicy::Off,
        std::nullopt);
    require(prot_int8 == 0 && reg_int8 == 64,
            "Rest-INT8 must elastically expand regular pool up to 64 slots instead of capping at 16");

    const auto [reg_ss, prot_ss] = ninfer::runtime::compute_elastic_vram_slot_counts(
        /*concurrency=*/8, kAvail, /*per_snap=*/30ULL << 20,
        ninfer::ThinkStitchPolicy::ToolGapSpec, std::nullopt);
    require(prot_ss == 8 && reg_ss == 56,
            "ToolGapSpec must carve protected slots out of the elastic 64-slot total");
}

void test_true_flashstates_protects_shared_root_and_naive_evicts_it() {
    const auto run_case = [](TierPlannerPolicy policy, bool rest_int8) -> bool {
        KvPageAllocator alloc(2048);
        Qwen4VramPrefixTree<MockSnapshot> tree;
        tree.configure(/*regular_slots=*/2, /*protected_specstitch_slots=*/0, policy, rest_int8,
                       /*kv_bytes_per_token=*/5248U);
        const auto capture = [&](MockSnapshot& snap, std::uint32_t n) {
            snap.pages.clear();
            for (std::uint32_t i = 0; i < n; ++i) { snap.pages.push_back(alloc.allocate()); }
        };
        const auto release = [&](MockSnapshot& snap) {
            for (std::int32_t p : snap.pages) { alloc.unpin(p); }
            snap.pages.clear();
        };

        // Shared root (8,192 tokens) + deeper leaf (16,384 tokens) sharing root's exact prefix
        auto root = make_tokens(8192, 100);
        auto leaf = make_tokens(16384, 100);
        require(tree.put(root, {}, PrefixReusePath::SharedStablePrefix, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 128); return true; },
                         release),
                "put root failed");
        require(tree.put(leaf, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular, true,
                         false, [&](MockSnapshot& s) { capture(s, 128); return true; }, release),
                "put leaf failed");

        // Insert a third unrelated entry (12,000 tokens), forcing eviction of either root or leaf
        auto other = make_tokens(12000, 90000);
        require(tree.put(other, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular, true,
                         false, [&](MockSnapshot& s) { capture(s, 64); return true; }, release),
                "put other failed");

        auto probe = root;
        probe.push_back(777777);
        const bool root_survived = tree.match(probe, {}, true, false, false).found;
        tree.clear(release);
        require(tree.gds_clock() == 0.0, "clear() must reset gds_clock_ to 0.0");
        require(alloc.used_pages() == 0, "true_flashstates test leaked pages");
        return root_survived;
    };

    // Naive total-byte GDS evicts the 8K shared root because 8K < 16K monotonically
    require(!run_case(TierPlannerPolicy::GdsFlashStates, /*rest_int8=*/false),
            "Naive GdsFlashStates expected to evict 8K root in favor of 16K leaf");
    // True FlashStates Eq.(7) excludes root's shared KV pages & uses ancestor fallback for leaf,
    // protecting the 8K shared root under BOTH FP32 and Rest-INT8!
    require(run_case(TierPlannerPolicy::GdsFlashStatesTrue, /*rest_int8=*/false),
            "True FlashStates Eq.(7) must protect 8K shared root under FP32");
    require(run_case(TierPlannerPolicy::GdsFlashStatesTrue, /*rest_int8=*/true),
            "True FlashStates Eq.(7) must protect 8K shared root under Rest-INT8");
}

void test_collapse_protected_only_counts_shared_or_specstitch_saves() {
    KvPageAllocator alloc(512);
    Qwen4VramPrefixTree<MockSnapshot> tree;
    tree.configure(/*regular_slots=*/2, /*protected_specstitch_slots=*/0,
                   TierPlannerPolicy::QuartetCostAware, /*compressed_resting=*/true);
    const auto capture = [&](MockSnapshot& snap, std::uint32_t n) {
        snap.pages.clear();
        for (std::uint32_t i = 0; i < n; ++i) { snap.pages.push_back(alloc.allocate()); }
    };
    const auto release = [&](MockSnapshot& snap) {
        for (std::int32_t p : snap.pages) { alloc.unpin(p); }
        snap.pages.clear();
    };

    // Case 1: Two PrivateEndpoint entries (longer older one saved over shorter newer one):
    // must NOT inflate collapse_protected_total!
    const auto before1 = ninfer::snapshot_tier_planner_telemetry().collapse_protected_total;
    require(tree.put(make_tokens(8192, 1000), {}, PrefixReusePath::PrivateEndpoint,
                     VramPrefixKind::Regular, true, false,
                     [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
            "put ep1 failed");
    require(tree.put(make_tokens(512, 20000), {}, PrefixReusePath::PrivateEndpoint,
                     VramPrefixKind::Regular, true, false,
                     [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
            "put ep2 failed");
    require(tree.put(make_tokens(1024, 40000), {}, PrefixReusePath::PrivateEndpoint,
                     VramPrefixKind::Regular, true, false,
                     [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
            "put ep3 failed");
    const auto after1 = ninfer::snapshot_tier_planner_telemetry().collapse_protected_total;
    require(after1 == before1,
            "evicting PrivateEndpoint instead of another PrivateEndpoint must NOT count as collapse_protected");

    // Case 2: Oldest entry is SharedStablePrefix and is saved over newer PrivateEndpoint: MUST count!
    tree.clear(release);
    const auto before2 = ninfer::snapshot_tier_planner_telemetry().collapse_protected_total;
    require(tree.put(make_tokens(4096, 100), {}, PrefixReusePath::SharedStablePrefix,
                     VramPrefixKind::Regular, true, false,
                     [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
            "put shared failed");
    require(tree.put(make_tokens(512, 60000), {}, PrefixReusePath::PrivateEndpoint,
                     VramPrefixKind::Regular, true, false,
                     [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
            "put priv failed");
    require(tree.put(make_tokens(1024, 80000), {}, PrefixReusePath::PrivateEndpoint,
                     VramPrefixKind::Regular, true, false,
                     [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
            "put priv2 failed");
    const auto after2 = ninfer::snapshot_tier_planner_telemetry().collapse_protected_total;
    require(after2 == before2 + 1U,
            "saving oldest SharedStablePrefix over newer PrivateEndpoint must increment collapse_protected by 1");
    tree.clear(release);
    require(alloc.used_pages() == 0 && tree.gds_clock() == 0.0, "anti-inflation test leaked pages or clock");
}

void test_statetier_eq2_and_quartet_factor_ablations() {
    KvPageAllocator alloc(512);
    const auto capture = [&](MockSnapshot& snap, std::uint32_t n) {
        snap.pages.clear();
        for (std::uint32_t i = 0; i < n; ++i) { snap.pages.push_back(alloc.allocate()); }
    };
    const auto release = [&](MockSnapshot& snap) {
        for (std::int32_t p : snap.pages) { alloc.unpin(p); }
        snap.pages.clear();
    };

    // 1. GdsStateTier (StateTier Eq.2): reuse frequency (1 + reuse_hits) protects a repeatedly-hit
    //    entry even when both entries have PrivateEndpoint provenance and equal token length.
    {
        Qwen4VramPrefixTree<MockSnapshot> tree;
        tree.configure(/*regular_slots=*/2, /*protected_specstitch_slots=*/0,
                       TierPlannerPolicy::GdsStateTier, /*compressed_resting=*/true);
        const auto hot_toks  = make_tokens(2048, 100);
        const auto cold_toks = make_tokens(2048, 20000);
        const auto new_toks  = make_tokens(2048, 40000);
        require(tree.put(hot_toks, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put hot failed");
        for (int k = 0; k < 4; ++k) {
            const auto m = tree.match(hot_toks, {}, false, true, false);
            require(m.found, "hot lookup failed");
            tree.touch(m.entry_index);
        }
        require(tree.put(cold_toks, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put cold failed");
        require(tree.put(new_toks, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put new failed");
        require(tree.match(hot_toks, {}, false, true, false).found,
                "GdsStateTier must retain reused hot entry over unreused cold entry");
        require(!tree.match(cold_toks, {}, false, true, false).found,
                "GdsStateTier must evict unreused cold entry");
        tree.clear(release);
    }

    // 2. QuartetProvenanceOnly: protects SharedStablePrefix over PrivateEndpoint with 0 reuse hits.
    {
        Qwen4VramPrefixTree<MockSnapshot> tree;
        tree.configure(/*regular_slots=*/2, /*protected_specstitch_slots=*/0,
                       TierPlannerPolicy::QuartetProvenanceOnly, /*compressed_resting=*/true);
        const auto shared_toks = make_tokens(2048, 300);
        const auto priv_toks   = make_tokens(4096, 30000);
        const auto third_toks  = make_tokens(1024, 60000);
        require(tree.put(shared_toks, {}, PrefixReusePath::SharedStablePrefix, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put shared failed");
        require(tree.put(priv_toks, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put priv failed");
        require(tree.put(third_toks, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put third failed");
        require(tree.match(shared_toks, {}, false, true, false).found,
                "QuartetProvenanceOnly must retain SharedStablePrefix over longer PrivateEndpoint");
        tree.clear(release);
    }

    // 3. QuartetReuseOnly: ignores provenance (treats SharedStablePrefix same as PrivateEndpoint),
    //    retaining the entry with reuse hits.
    {
        Qwen4VramPrefixTree<MockSnapshot> tree;
        tree.configure(/*regular_slots=*/2, /*protected_specstitch_slots=*/0,
                       TierPlannerPolicy::QuartetReuseOnly, /*compressed_resting=*/true);
        const auto shared_cold = make_tokens(2048, 500);
        const auto priv_hot    = make_tokens(2048, 50000);
        const auto third_toks  = make_tokens(2048, 90000);
        require(tree.put(shared_cold, {}, PrefixReusePath::SharedStablePrefix, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put shared_cold failed");
        require(tree.put(priv_hot, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put priv_hot failed");
        for (int k = 0; k < 3; ++k) {
            const auto m = tree.match(priv_hot, {}, false, true, false);
            require(m.found, "priv_hot lookup failed");
            tree.touch(m.entry_index);
        }
        require(tree.put(third_toks, {}, PrefixReusePath::PrivateEndpoint, VramPrefixKind::Regular,
                         true, false, [&](MockSnapshot& s) { capture(s, 8); return true; }, release),
                "put third failed");
        require(tree.match(priv_hot, {}, false, true, false).found,
                "QuartetReuseOnly must retain reused entry regardless of provenance");
        tree.clear(release);
    }
    require(alloc.used_pages() == 0, "statetier/factor ablation test leaked pages");
}

} // namespace

int main() {
    try {
        test_prefix_match_divergence_and_zero_page_leak();
        test_protected_specstitch_isolation();
        test_quartet_tier1_protects_shared_prefix_from_endpoint_churn();
        test_zero_protected_slots_shares_regular_pool();
        test_gds_aging_clock_evicts_abandoned_zombie_anchor();
        test_elastic_slot_budget_expands_under_rest_int8_and_zeroes_protected_when_stitch_off();
        test_true_flashstates_protects_shared_root_and_naive_evicts_it();
        test_collapse_protected_only_counts_shared_or_specstitch_saves();
        test_statetier_eq2_and_quartet_factor_ablations();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << "PASS: atlas_qwen4_vram_prefix_tree_test\n";
    return 0;
}
