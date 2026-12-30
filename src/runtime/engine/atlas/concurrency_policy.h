#pragma once

#include <cstddef>
#include <cstdint>

namespace ninfer::runtime::atlas {

// Interactive/warm continuation threshold (tokens remaining in lead prompt).
// When the lead prompt has at most this many tokens left (e.g., multi-turn coding
// agent continuations with 99%+ prefix reuse), packing a multi-chunk cold prompt
// slice into the same forward_pieces() pass inflates warm TTFT by 5-12x while
// saving <1% on the cold prompt.
inline constexpr std::uint32_t kShortInteractiveLeadThreshold = 512U;

// Decides whether a candidate prefill peer may be packed into `lead`'s shared
// prefill pass.
//
// Invariants:
// - Short/warm bursts (`lead_remaining <= threshold` AND `peer_remaining <= threshold`)
//   ARE packed together when the peer's step fits in the remaining chunk room, preserving
//   single-pass batching for concurrent warm coding turns.
// - Long/cold peers (`peer_remaining > threshold`) are NOT packed or sliced into a
//   short/warm interactive lead's pass.
// - Long leads (`lead_remaining > threshold`) retain full chunk packing so bulk prefill
//   GPU utilization stays at 100%.
[[nodiscard]] constexpr bool allow_prefill_peer_pack(
    std::uint32_t lead_remaining,
    std::uint32_t peer_remaining,
    std::uint32_t packed_tokens,
    std::uint32_t peer_step,
    std::uint32_t chunk_tokens,
    std::uint32_t short_lead_threshold = kShortInteractiveLeadThreshold) noexcept {
    if (chunk_tokens == 0U || packed_tokens >= chunk_tokens) { return false; }
    if (lead_remaining <= short_lead_threshold) {
        if (peer_remaining > short_lead_threshold) { return false; }
        return peer_step <= (chunk_tokens - packed_tokens);
    }
    return true;
}

// Maximum number of queued requests admitted in a single worker loop iteration before
// yielding back to step().
//
// Invariants:
// - Explicit non-zero `configured_admission_batch` (--admission-batch) is always honoured.
// - When `active_decoding_slots > 0`, pace admissions to 1 per iteration so multi-session
//   churn (retire D2H / spill / restore H2D) never stacks N admissions synchronously in
//   front of live streaming decode steps (preventing >=1s token gaps).
// - When `active_decoding_slots == 0` (idle or cold-start burst), return 0 (unlimited)
//   so concurrent bursts still admit together for shared-prefix fork detection and packing.
[[nodiscard]] constexpr std::uint32_t admission_pacing_limit(
    std::uint32_t configured_admission_batch,
    std::uint32_t active_decoding_slots) noexcept {
    if (configured_admission_batch != 0U) { return configured_admission_batch; }
    return active_decoding_slots > 0U ? 1U : 0U;
}

// Decides whether to persist `slot.fed` when a new request on the same slot already
// matched `slot.anchor` (`anchored > live`), proving the client template rewrote or
// superseded the raw generated tokens in `slot.fed`.
//
// Suppressing unreachable dead-branch `PrivateEndpoint` copies eliminates ~40-50% of
// redundant D2H copies and SSD write amplification, while preserving `stitched_clean`
// SpecStitch prefixes.
[[nodiscard]] constexpr bool should_store_superseded_endpoint(
    bool stitched_clean) noexcept {
    return stitched_clean;
}

// Decides whether an evicted zero-hit `PrivateEndpoint` image is redundant on the
// NVMe disk tier because another resident/persisted non-endpoint image (e.g. its
// parent TurnClosure or SharedStablePrefix) already covers >=90% of its tokens and
// lies within `max_tail_gap` tokens (default 1024). Keeping `PrivateEndpoint` in
// shared-page RAM is cheap (~8-16 MiB incremental), whereas spilling it as an
// unshared ~320 MiB `.img` file duplicates its parent and saturates SSD pSLC cache
// for <=10 ms of theoretical prefill savings.
[[nodiscard]] constexpr bool is_redundant_disk_endpoint(
    bool is_private_endpoint,
    std::uint32_t heat,
    std::size_t forks,
    std::size_t image_tokens,
    std::size_t covered_prefix_tokens,
    std::size_t max_tail_gap = 1024U) noexcept {
    if (!is_private_endpoint || heat > 0U || forks > 0U) { return false; }
    if (covered_prefix_tokens == 0U || covered_prefix_tokens > image_tokens) { return false; }
    const std::size_t tail = image_tokens - covered_prefix_tokens;
    return tail <= max_tail_gap && covered_prefix_tokens * 10U >= image_tokens * 9U;
}

} // namespace ninfer::runtime::atlas
