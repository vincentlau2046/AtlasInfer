#include "ninfer/think_stitch_policy.h"

#include <atomic>

namespace ninfer {
namespace {

std::atomic<std::uint64_t> g_specstitch_queued{0};
std::atomic<std::uint64_t> g_specstitch_completed{0};
std::atomic<std::uint64_t> g_specstitch_preempted{0};
std::atomic<std::uint64_t> g_specstitch_hits{0};
std::atomic<std::uint64_t> g_specstitch_miss_prefix_mismatch{0};
std::atomic<std::uint64_t> g_specstitch_miss_evicted{0};
std::atomic<std::uint64_t> g_specstitch_miss_not_ready{0};
std::atomic<std::uint64_t> g_specstitch_skipped_final_turn{0};

} // namespace

void record_specstitch_queued() noexcept {
    g_specstitch_queued.fetch_add(1, std::memory_order_relaxed);
}

void record_specstitch_completed() noexcept {
    g_specstitch_completed.fetch_add(1, std::memory_order_relaxed);
}

void record_specstitch_preempted() noexcept {
    g_specstitch_preempted.fetch_add(1, std::memory_order_relaxed);
}

void record_specstitch_hit() noexcept {
    g_specstitch_hits.fetch_add(1, std::memory_order_relaxed);
}

void record_specstitch_miss_prefix_mismatch() noexcept {
    g_specstitch_miss_prefix_mismatch.fetch_add(1, std::memory_order_relaxed);
}

void record_specstitch_miss_evicted() noexcept {
    g_specstitch_miss_evicted.fetch_add(1, std::memory_order_relaxed);
}

void record_specstitch_miss_not_ready() noexcept {
    g_specstitch_miss_not_ready.fetch_add(1, std::memory_order_relaxed);
}

void record_specstitch_skipped_final_turn() noexcept {
    g_specstitch_skipped_final_turn.fetch_add(1, std::memory_order_relaxed);
}

SpecStitchTelemetry snapshot_specstitch_telemetry() noexcept {
    return SpecStitchTelemetry{
        .queued_total               = g_specstitch_queued.load(std::memory_order_relaxed),
        .completed_total            = g_specstitch_completed.load(std::memory_order_relaxed),
        .preempted_total            = g_specstitch_preempted.load(std::memory_order_relaxed),
        .hits_total                 = g_specstitch_hits.load(std::memory_order_relaxed),
        .miss_prefix_mismatch_total = g_specstitch_miss_prefix_mismatch.load(std::memory_order_relaxed),
        .miss_evicted_total         = g_specstitch_miss_evicted.load(std::memory_order_relaxed),
        .miss_not_ready_total       = g_specstitch_miss_not_ready.load(std::memory_order_relaxed),
        .skipped_final_turn_total   = g_specstitch_skipped_final_turn.load(std::memory_order_relaxed),
    };
}

} // namespace ninfer
