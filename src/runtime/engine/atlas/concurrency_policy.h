#pragma once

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

} // namespace ninfer::runtime::atlas
