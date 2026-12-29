#pragma once

#include "ninfer/base.h"
#include "ninfer/observability/execution.h"
#include "ninfer/think_stitch_policy.h"
#include "ninfer/tier_planner_policy.h"
#include "runtime/engine/context_image_store.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Computes elastic (regular_slots, protected_specstitch_slots) from available VRAM after the
// runtime safety reserve. When `stitch == Off`, no protected slots are wasted (unless explicitly
// requested), and `Rest-INT8` (~30 MiB/snap) elastically scales up to `max_total_slots` (64).
[[nodiscard]] inline std::pair<std::size_t, std::size_t> compute_elastic_vram_slot_counts(
    std::size_t concurrency, std::size_t avail_vram_bytes, std::size_t per_snap_bytes,
    ThinkStitchPolicy stitch, std::optional<std::uint32_t> explicit_protected,
    std::size_t max_total_slots = 64) noexcept {
    if (per_snap_bytes == 0) { return {0, 0}; }
    const std::size_t raw_max = avail_vram_bytes / per_snap_bytes;
    const std::size_t total   = std::min(raw_max, max_total_slots);
    if (total < 2) { return {0, 0}; }
    std::size_t prot = 0;
    if (explicit_protected.has_value()) {
        prot = std::min<std::size_t>(*explicit_protected, total - 1);
    } else if (stitch != ThinkStitchPolicy::Off) {
        const std::size_t desired_prot = std::max<std::size_t>(concurrency, 4);
        prot = std::min(desired_prot, std::max<std::size_t>(1, total / 3));
    }
    const std::size_t reg = total - prot;
    return {reg, prot};
}

enum class VramPrefixKind : std::uint8_t {
    Regular         = 0,
    SpecStitchClean = 1,
};

// Host-indexed, VRAM-resident zero-copy prefix tree for Qwen4Exp.
//
// Maintains two strictly isolated slot pools:
//   - regular slots [0, regular_capacity): LRU-evicted routine prefix & near-tail checkpoints.
//   - protected SpecStitch slots [regular_capacity, total_capacity): exclusively for CP_clean
//     states published by background SpecStitch jobs so routine checkpoints can never evict them.
//
// Snapshot ownership (capturing/restoring/releasing physical KV page pins and D2D recurrent
// buffers) is delegated via callbacks so this index stays header-only and testable without CUDA.
template <typename Snapshot>
class Qwen4VramPrefixTree {
public:
    static constexpr std::uint32_t kBlockGrain = 64;

    struct Entry {
        std::vector<TokenId> tokens;
        std::vector<ContextMediaMark> media;
        PrefixReusePath path   = PrefixReusePath::SharedStablePrefix;
        VramPrefixKind kind    = VramPrefixKind::Regular;
        bool drafter_follows          = false;
        bool loop_cd_off              = false;
        std::uint64_t last_used       = 0;
        std::uint32_t reuse_hits      = 0;
        std::uint64_t exclusive_bytes = 0;
        double gds_base_clock         = 0.0;
        double gds_priority           = 0.0;
        bool occupied                 = false;
        Snapshot snapshot{};
    };

    struct Match {
        std::size_t entry_index                   = 0;
        std::uint32_t reused_tokens               = 0;
        std::uint32_t deepest_shared_block_tokens = 0;
        bool found                                = false;
        bool is_specstitch_clean                  = false;
        PrefixReusePath path                      = PrefixReusePath::SharedStablePrefix;
    };

    void configure(std::size_t regular_slots, std::size_t protected_specstitch_slots,
                   TierPlannerPolicy policy = TierPlannerPolicy::LruUniform,
                   bool compressed_resting  = false,
                   std::size_t kv_bytes_per_token = 6144U) {
        regular_cap_        = regular_slots;
        protected_cap_      = protected_specstitch_slots;
        policy_             = policy;
        compressed_resting_ = compressed_resting;
        kv_bytes_per_token_ = kv_bytes_per_token > 0 ? kv_bytes_per_token : 6144U;
        entries_.clear();
        entries_.resize(regular_cap_ + protected_cap_);
        clock_     = 0;
        gds_clock_ = 0.0;
    }

    [[nodiscard]] TierPlannerPolicy policy() const noexcept { return policy_; }
    [[nodiscard]] double gds_clock() const noexcept { return gds_clock_; }

    [[nodiscard]] bool enabled() const noexcept { return !entries_.empty(); }
    [[nodiscard]] std::size_t regular_capacity() const noexcept { return regular_cap_; }
    [[nodiscard]] std::size_t protected_capacity() const noexcept { return protected_cap_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return entries_.size(); }

    [[nodiscard]] std::size_t occupied_regular() const noexcept {
        std::size_t n = 0;
        for (std::size_t i = 0; i < regular_cap_; ++i) {
            if (entries_[i].occupied) { ++n; }
        }
        return n;
    }

    [[nodiscard]] std::size_t occupied_protected() const noexcept {
        std::size_t n = 0;
        for (std::size_t i = regular_cap_; i < entries_.size(); ++i) {
            if (entries_[i].occupied) { ++n; }
        }
        return n;
    }

    [[nodiscard]] std::vector<Entry>& entries() noexcept { return entries_; }
    [[nodiscard]] const std::vector<Entry>& entries() const noexcept { return entries_; }

    // Finds the deepest exact prefix match and the deepest 64-token aligned shared block frontier
    // across all occupied entries matching `loop_cd_off`.
    [[nodiscard]] Match match(std::span<const TokenId> prompt_tokens,
                              std::span<const ContextMediaMark> prompt_media,
                              bool drafting, bool whole, bool loop_cd_off) const {
        Match best;
        if (entries_.empty() || prompt_tokens.empty()) { return best; }
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (!e.occupied || e.loop_cd_off != loop_cd_off || e.tokens.empty()) { continue; }
            const std::uint32_t lcp = common_prefix_length(e.tokens, e.media, prompt_tokens,
                                                           prompt_media);
            const std::uint32_t aligned = (lcp / kBlockGrain) * kBlockGrain;
            if (aligned > best.deepest_shared_block_tokens) {
                best.deepest_shared_block_tokens = aligned;
            }
            if (drafting && !e.drafter_follows) { continue; }
            const std::uint32_t max_reuse = whole
                ? static_cast<std::uint32_t>(prompt_tokens.size())
                : static_cast<std::uint32_t>(prompt_tokens.size() - 1);
            if (e.tokens.size() > max_reuse) { continue; }
            if (lcp < e.tokens.size()) { continue; }
            const auto reused = static_cast<std::uint32_t>(e.tokens.size());
            const bool e_clean = e.kind == VramPrefixKind::SpecStitchClean;
            const bool better =
                !best.found || reused > best.reused_tokens ||
                (reused == best.reused_tokens && e_clean && !best.is_specstitch_clean) ||
                (reused == best.reused_tokens && e_clean == best.is_specstitch_clean &&
                 e.last_used > entries_[best.entry_index].last_used);
            if (better) {
                best.entry_index         = i;
                best.reused_tokens       = reused;
                best.found               = true;
                best.is_specstitch_clean = e_clean;
                best.path                = e.path;
            }
        }
        return best;
    }

    void touch(std::size_t entry_index) {
        if (entry_index < entries_.size() && entries_[entry_index].occupied) {
            Entry& e    = entries_[entry_index];
            e.last_used = ++clock_;
            if (e.reuse_hits < 0xfffffff0U) { ++e.reuse_hits; }
            e.gds_base_clock = gds_clock_;
            e.gds_priority   = compute_entry_gds_priority(e);
        }
    }

    // Stores a prefix snapshot into the appropriate isolated pool (Regular or SpecStitchClean).
    // When `protected_cap_ == 0`, SpecStitchClean falls back to sharing the Regular pool while
    // retaining its SpecStitchClean kind tag for telemetry/ablation.
    template <typename CaptureFn, typename ReleaseFn>
    bool put(std::vector<TokenId> tokens, std::vector<ContextMediaMark> media,
             PrefixReusePath path, VramPrefixKind kind, bool drafter_follows, bool loop_cd_off,
             CaptureFn&& capture_fn, ReleaseFn&& release_fn, std::uint64_t exclusive_bytes = 0) {
        if (tokens.empty()) { return false; }
        const bool use_protected =
            (kind == VramPrefixKind::SpecStitchClean) && (protected_cap_ > 0);
        const std::size_t begin = use_protected ? regular_cap_ : 0;
        const std::size_t end   = use_protected ? entries_.size() : regular_cap_;
        if (begin >= end) { return false; }

        // Check if already present in this pool.
        for (std::size_t i = begin; i < end; ++i) {
            Entry& e = entries_[i];
            if (e.occupied && e.loop_cd_off == loop_cd_off && e.tokens == tokens &&
                e.media == media) {
                if (drafter_follows && !e.drafter_follows) {
                    release_fn(e.snapshot);
                    if (!capture_fn(e.snapshot)) {
                        release_fn(e.snapshot);
                        e.occupied   = false;
                        e.reuse_hits = 0;
                        e.tokens.clear();
                        e.media.clear();
                        return false;
                    }
                    e.drafter_follows = true;
                }
                e.path = path;
                if (kind == VramPrefixKind::SpecStitchClean) { e.kind = kind; }
                if (exclusive_bytes > 0) { e.exclusive_bytes = exclusive_bytes; }
                e.last_used      = ++clock_;
                if (e.reuse_hits < 0xfffffff0U) { ++e.reuse_hits; }
                e.gds_base_clock = gds_clock_;
                e.gds_priority   = compute_entry_gds_priority(e);
                return true;
            }
        }

        // Find a free slot or eviction victim strictly inside [begin, end).
        std::size_t target     = begin;
        std::size_t lru_oldest = begin;
        bool found_free        = false;
        for (std::size_t i = begin; i < end; ++i) {
            if (!entries_[i].occupied) {
                target     = i;
                found_free = true;
                break;
            }
            if (entries_[i].last_used < entries_[lru_oldest].last_used) { lru_oldest = i; }
        }
        if (!found_free) {
            target = select_victim_in_range(begin, end, /*use_gds=*/!use_protected);
            if (!use_protected && is_gds_policy(policy_)) {
                const double victim_prio = effective_priority(target);
                gds_clock_               = std::max(gds_clock_, victim_prio);
                if (target != lru_oldest && policy_ == TierPlannerPolicy::QuartetCostAware &&
                    is_protected_provenance(entries_[lru_oldest])) {
                    record_tier_collapse_protected();
                }
            }
        }

        Entry& dst = entries_[target];
        if (!found_free && dst.occupied) {
            release_fn(dst.snapshot);
            dst.occupied   = false;
            dst.reuse_hits = 0;
            dst.tokens.clear();
            dst.media.clear();
        }
        if (!capture_fn(dst.snapshot)) {
            release_fn(dst.snapshot);
            dst.occupied   = false;
            dst.reuse_hits = 0;
            dst.tokens.clear();
            dst.media.clear();
            return false;
        }
        dst.tokens          = std::move(tokens);
        dst.media           = std::move(media);
        dst.path            = path;
        dst.kind            = kind;
        dst.drafter_follows = drafter_follows;
        dst.loop_cd_off     = loop_cd_off;
        dst.last_used       = ++clock_;
        dst.reuse_hits      = 0;
        dst.exclusive_bytes = exclusive_bytes > 0 ? exclusive_bytes : default_exclusive_bytes(dst.tokens.size());
        dst.gds_base_clock  = gds_clock_;
        dst.gds_priority    = compute_entry_gds_priority(dst);
        dst.occupied        = true;
        return true;
    }

    // Evicts the lowest-priority (under Aging GDS) or oldest (under LRU) Regular entry, never
    // touching protected SpecStitchClean entries unless `allow_protected` is explicitly set.
    template <typename ReleaseFn>
    bool evict_oldest(ReleaseFn&& release_fn, bool allow_protected = false) {
        const auto evict_range = [&](std::size_t begin, std::size_t end, bool use_gds) -> bool {
            bool any_occ = false;
            std::size_t lru_oldest = end;
            for (std::size_t i = begin; i < end; ++i) {
                if (!entries_[i].occupied) { continue; }
                any_occ = true;
                if (lru_oldest == end || entries_[i].last_used < entries_[lru_oldest].last_used) {
                    lru_oldest = i;
                }
            }
            if (!any_occ) { return false; }
            const std::size_t victim = select_victim_in_range(begin, end, use_gds);
            if (use_gds && is_gds_policy(policy_)) {
                const double victim_prio = effective_priority(victim);
                gds_clock_               = std::max(gds_clock_, victim_prio);
                if (victim != lru_oldest && policy_ == TierPlannerPolicy::QuartetCostAware &&
                    is_protected_provenance(entries_[lru_oldest])) {
                    record_tier_collapse_protected();
                }
            }
            Entry& e = entries_[victim];
            release_fn(e.snapshot);
            e.occupied   = false;
            e.reuse_hits = 0;
            e.tokens.clear();
            e.media.clear();
            return true;
        };
        if (evict_range(0, regular_cap_, /*use_gds=*/true)) { return true; }
        if (allow_protected) {
            return evict_range(regular_cap_, entries_.size(), /*use_gds=*/false);
        }
        return false;
    }

    template <typename ReleaseFn>
    void clear(ReleaseFn&& release_fn) {
        for (Entry& e : entries_) {
            if (e.occupied) {
                release_fn(e.snapshot);
                e.occupied       = false;
                e.reuse_hits     = 0;
                e.gds_base_clock = 0.0;
                e.gds_priority   = 0.0;
                e.tokens.clear();
                e.media.clear();
            }
        }
        clock_     = 0;
        gds_clock_ = 0.0;
    }

private:
    static std::uint32_t common_prefix_length(std::span<const TokenId> a,
                                              std::span<const ContextMediaMark> a_media,
                                              std::span<const TokenId> b,
                                              std::span<const ContextMediaMark> b_media) noexcept {
        const std::size_t limit = std::min(a.size(), b.size());
        std::size_t at          = 0;
        while (at < limit && a[at] == b[at]) { ++at; }
        if (a_media.empty() && b_media.empty()) { return static_cast<std::uint32_t>(at); }
        // Trim to the last position where media marks match identically and no mark straddles.
        std::size_t ia = 0, ib = 0;
        while (ia < a_media.size() && ib < b_media.size()) {
            const auto& ma = a_media[ia];
            const auto& mb = b_media[ib];
            if (ma.begin >= at && mb.begin >= at) { break; }
            if (!(ma == mb)) {
                at = std::min<std::size_t>(at, std::min(ma.begin, mb.begin));
                break;
            }
            if (ma.begin + ma.count > at) {
                at = ma.begin;
                break;
            }
            ++ia;
            ++ib;
        }
        if (ia < a_media.size() && a_media[ia].begin < at) { at = a_media[ia].begin; }
        if (ib < b_media.size() && b_media[ib].begin < at) { at = b_media[ib].begin; }
        return static_cast<std::uint32_t>(at);
    }

    [[nodiscard]] static constexpr bool is_gds_policy(TierPlannerPolicy p) noexcept {
        return p == TierPlannerPolicy::QuartetCostAware ||
               p == TierPlannerPolicy::QuartetProvenanceOnly ||
               p == TierPlannerPolicy::QuartetReuseOnly ||
               p == TierPlannerPolicy::GdsFlashStates ||
               p == TierPlannerPolicy::GdsFlashStatesTrue ||
               p == TierPlannerPolicy::GdsStateTier;
    }

    [[nodiscard]] static double configured_provenance_weight() noexcept {
        static const double kWeight = []() noexcept {
            const char* env = std::getenv("ATLAS_QUARTET_PROV_WEIGHT");
            if (env == nullptr || *env == '\0') { return 4.0; }
            char* end       = nullptr;
            const double v  = std::strtod(env, &end);
            return (end != env && v >= 1.0 && v <= 64.0) ? v : 4.0;
        }();
        return kWeight;
    }

    [[nodiscard]] static std::uint32_t configured_reuse_hit_cap() noexcept {
        static const std::uint32_t kCap = []() noexcept {
            const char* env = std::getenv("ATLAS_QUARTET_H_CAP");
            if (env == nullptr || *env == '\0') { return 16U; }
            char* end           = nullptr;
            const unsigned long v = std::strtoul(env, &end, 10);
            return (end != env && v >= 1UL && v <= 1024UL) ? static_cast<std::uint32_t>(v) : 16U;
        }();
        return kCap;
    }

    [[nodiscard]] static constexpr bool is_protected_provenance(const Entry& e) noexcept {
        return e.kind == VramPrefixKind::SpecStitchClean ||
               e.path != PrefixReusePath::PrivateEndpoint;
    }

    std::uint64_t recurrent_floor_bytes() const noexcept {
        return compressed_resting_ ? (30ULL << 20) : (114ULL << 20);
    }

    std::uint64_t default_exclusive_bytes(std::size_t tokens) const noexcept {
        // Resting recurrent snapshot (~30 MiB Rest-INT8 vs ~114 MiB Rest-FP32) + actual KV B/tok.
        return recurrent_floor_bytes() +
               std::uint64_t(tokens) * static_cast<std::uint64_t>(kv_bytes_per_token_);
    }

    // Faithful FlashStates Eq.(7) / StateTier Eq.(2) priority over the flat-slot table (O(N), N <= 64):
    //   FlashStates Eq.(7): P(e) = L_base + (C(L_e) - C(L_anc)) / (B_recurrent + B_kv_exclusive(e))
    //   StateTier   Eq.(2): P(e) = L_base + ((C(L_e) - C(L_anc)) * (1 + h_e)) / (B_recurrent + B_kv_exclusive(e))
    [[nodiscard]] double compute_true_flashstates_priority(std::size_t idx,
                                                           bool with_unbounded_reuse) const noexcept {
        const Entry& e = entries_[idx];
        const std::size_t L_e = e.tokens.size();
        std::size_t l_anc     = 0;
        bool has_descendant   = false;
        for (std::size_t j = 0; j < entries_.size(); ++j) {
            if (j == idx || !entries_[j].occupied || entries_[j].loop_cd_off != e.loop_cd_off) {
                continue;
            }
            const Entry& other = entries_[j];
            const std::size_t L_o = other.tokens.size();
            if (L_o == 0 || L_o == L_e) { continue; }
            if (L_o < L_e && L_o > l_anc) {
                const std::uint32_t lcp =
                    common_prefix_length(other.tokens, other.media, e.tokens, e.media);
                if (lcp == L_o) { l_anc = L_o; }
            } else if (L_o > L_e && !has_descendant) {
                const std::uint32_t lcp =
                    common_prefix_length(e.tokens, e.media, other.tokens, other.media);
                if (lcp == L_e) { has_descendant = true; }
            }
        }
        const double recompute_delta_ms =
            std::max(1.0e-3,
                     (quadratic_prefill_cost_ns(static_cast<std::uint32_t>(L_e)) -
                      quadratic_prefill_cost_ns(static_cast<std::uint32_t>(l_anc))) *
                         1.0e-6);
        const std::uint64_t excl_kv =
            has_descendant ? 0ULL
                           : static_cast<std::uint64_t>(L_e - l_anc) *
                                 static_cast<std::uint64_t>(kv_bytes_per_token_);
        const double b_excl_mib =
            static_cast<double>(std::max<std::uint64_t>(recurrent_floor_bytes() + excl_kv,
                                                        16ULL << 20)) /
            static_cast<double>(1ULL << 20);
        const double reuse_mult =
            with_unbounded_reuse ? (1.0 + static_cast<double>(e.reuse_hits)) : 1.0;
        return e.gds_base_clock + (recompute_delta_ms * reuse_mult / b_excl_mib);
    }

    [[nodiscard]] double effective_priority(std::size_t idx) const noexcept {
        if (policy_ == TierPlannerPolicy::GdsFlashStatesTrue) {
            return compute_true_flashstates_priority(idx, /*with_unbounded_reuse=*/false);
        }
        if (policy_ == TierPlannerPolicy::GdsStateTier) {
            return compute_true_flashstates_priority(idx, /*with_unbounded_reuse=*/true);
        }
        return entries_[idx].gds_priority;
    }

    [[nodiscard]] double compute_entry_gds_priority(const Entry& e) const noexcept {
        const double b_excl_mib =
            static_cast<double>(std::max<std::uint64_t>(e.exclusive_bytes, 16ULL << 20)) /
            static_cast<double>(1ULL << 20);
        const double recompute_ms =
            quadratic_prefill_cost_ns(static_cast<std::uint32_t>(e.tokens.size())) * 1.0e-6;
        if (policy_ == TierPlannerPolicy::GdsFlashStates ||
            policy_ == TierPlannerPolicy::GdsFlashStatesTrue ||
            policy_ == TierPlannerPolicy::GdsStateTier) {
            // Pure unit-byte GDS with monotonic aging clock (True/StateTier variants override dynamically).
            return e.gds_base_clock + (recompute_ms / b_excl_mib);
        }
        // Quartet-GDS (and factor ablations): provenance + bounded reuse normalized by exclusive MiB + aging.
        const double w_pos = configured_provenance_weight();
        const double prov  = (policy_ == TierPlannerPolicy::QuartetReuseOnly)
                                 ? 1.0
                                 : (is_protected_provenance(e) ? w_pos : (1.0 / w_pos));
        const std::uint32_t h_cap = configured_reuse_hit_cap();
        const double hits =
            (policy_ == TierPlannerPolicy::QuartetProvenanceOnly)
                ? 1.0
                : (1.0 + static_cast<double>(std::min<std::uint32_t>(e.reuse_hits, h_cap)));
        return e.gds_base_clock + (recompute_ms * prov * hits) / b_excl_mib;
    }

    [[nodiscard]] std::size_t select_victim_in_range(std::size_t begin, std::size_t end,
                                                     bool use_gds) const noexcept {
        std::size_t best      = end;
        double best_score     = 0.0;
        const bool gds_active = use_gds && is_gds_policy(policy_);
        for (std::size_t i = begin; i < end; ++i) {
            if (!entries_[i].occupied) { continue; }
            const double s = gds_active ? effective_priority(i) : 0.0;
            if (best == end) {
                best       = i;
                best_score = s;
                continue;
            }
            if (gds_active) {
                if (s < best_score ||
                    (s == best_score && entries_[i].last_used < entries_[best].last_used)) {
                    best       = i;
                    best_score = s;
                }
            } else if (use_gds && policy_ == TierPlannerPolicy::RoundRobinTail) {
                if (entries_[i].tokens.size() > entries_[best].tokens.size() ||
                    (entries_[i].tokens.size() == entries_[best].tokens.size() &&
                     entries_[i].last_used < entries_[best].last_used)) {
                    best = i;
                }
            } else {
                if (entries_[i].last_used < entries_[best].last_used) { best = i; }
            }
        }
        return best == end ? begin : best;
    }

    std::size_t regular_cap_        = 0;
    std::size_t protected_cap_      = 0;
    TierPlannerPolicy policy_       = TierPlannerPolicy::LruUniform;
    bool compressed_resting_        = false;
    std::size_t kv_bytes_per_token_ = 6144U;
    std::uint64_t clock_            = 0;
    double gds_clock_               = 0.0;
    std::vector<Entry> entries_;
};

} // namespace ninfer::runtime
