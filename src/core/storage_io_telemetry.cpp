#include "ninfer/storage_io_telemetry.h"
#include "ninfer/runtime_knobs.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>

namespace ninfer {
namespace {

// Upper bounds in microseconds for decode-path PLE direct read latency histogram.
constexpr std::size_t kLatencyBuckets = 16;
constexpr std::array<std::uint64_t, kLatencyBuckets> kBucketUpperUs = {
    50ULL,      // 0.05 ms
    100ULL,     // 0.10 ms
    200ULL,     // 0.20 ms
    500ULL,     // 0.50 ms
    1000ULL,    // 1.00 ms
    2000ULL,    // 2.00 ms
    5000ULL,    // 5.00 ms
    10000ULL,   // 10.0 ms
    20000ULL,   // 20.0 ms
    25000ULL,   // 25.0 ms
    50000ULL,   // 50.0 ms
    100000ULL,  // 100 ms
    250000ULL,  // 250 ms
    500000ULL,  // 500 ms
    1000000ULL, // 1000 ms
    std::numeric_limits<std::uint64_t>::max(),
};

constexpr std::size_t kDecodeBatchMaxRows      = 256;
constexpr double      kPleTailDegradedMs       = 25.0;
constexpr double      kSpillWaitDegradedMs     = 500.0;
constexpr std::uint64_t kPleTailMinBatches     = 8;
constexpr std::uint64_t kPleActiveWindowNs       = 250ULL * 1000ULL * 1000ULL; // 250 ms
constexpr double        kPleElevatedThrottleMs   = 8.0;
constexpr double        kPleSevereThrottleMs     = 15.0;
constexpr double        kPleCriticalPauseMs      = 25.0;
constexpr std::uint64_t kPleHealthySpillCapMiBs  = 512ULL;
constexpr std::uint64_t kPleElevatedSpillCapMiBs = 256ULL;
constexpr std::uint64_t kPleSevereSpillCapMiBs   = 96ULL;
constexpr std::uint64_t kPleCriticalSpillCapMiBs = 64ULL;
constexpr std::uint64_t kDefaultSpillChunkBytes  = 4ULL << 20;
constexpr std::uint64_t kPleSpillChunkBytes      = 1ULL << 20;
constexpr std::uint64_t kPleSevereChunkBytes     = 512ULL << 10;

std::atomic<std::uint32_t> g_active_restore_reads{0};
std::atomic<std::uint64_t> g_last_ple_read_steady_ns{0};
std::atomic<std::uint64_t> g_recent_ple_window_start_ns{0};
std::atomic<std::uint64_t> g_recent_ple_max_ns{0};

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
}

std::atomic<std::uint64_t> g_host_cache_budget_bytes{0};
std::atomic<std::uint64_t> g_ref_checkpoint_bytes{0};

std::atomic<std::uint64_t> g_ple_read_batches{0};
std::atomic<std::uint64_t> g_ple_decode_read_batches{0};
std::atomic<std::uint64_t> g_ple_read_max_ns{0};
std::array<std::atomic<std::uint64_t>, kLatencyBuckets> g_ple_decode_hist{};

std::atomic<std::uint64_t> g_spill_sync_count{0};
std::atomic<std::uint64_t> g_spill_sync_wait_ns_total{0};
std::atomic<std::uint64_t> g_spill_sync_wait_ns_max{0};
std::atomic<std::uint64_t> g_spill_async_count{0};
std::atomic<std::uint64_t> g_spill_read_yields{0};
std::atomic<std::uint64_t> g_spill_ple_backoffs{0};

std::atomic<std::uint64_t> g_disk_cache_budget_bytes{0};
std::atomic<std::uint64_t> g_disk_cache_used_bytes{0};
std::atomic<std::uint64_t> g_disk_cache_evictions{0};
std::atomic<std::uint64_t> g_disk_spill_errors{0};
std::atomic<std::uint64_t> g_corrupt_disk_images_removed{0};
std::atomic<bool>          g_disk_write_backoff_active{false};

std::atomic<std::uint64_t> g_restore_read_count{0};
std::atomic<std::uint64_t> g_restore_read_max_ns{0};
std::atomic<std::uint64_t> g_restore_write_overlaps{0};

void atomic_max_u64(std::atomic<std::uint64_t>& target, std::uint64_t value) noexcept {
    std::uint64_t cur = target.load(std::memory_order_relaxed);
    while (value > cur &&
           !target.compare_exchange_weak(cur, value, std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {}
}

std::size_t bucket_index(std::uint64_t latency_ns) noexcept {
    const std::uint64_t us = (latency_ns + 999ULL) / 1000ULL;
    for (std::size_t i = 0; i < kLatencyBuckets - 1; ++i) {
        if (us <= kBucketUpperUs[i]) { return i; }
    }
    return kLatencyBuckets - 1;
}

double histogram_quantile_ms(const std::array<std::uint64_t, kLatencyBuckets>& counts,
                             std::uint64_t total, double q, double max_ms) noexcept {
    if (total == 0) { return 0.0; }
    const std::uint64_t target =
        std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(std::ceil(q * double(total))));
    std::uint64_t acc = 0;
    for (std::size_t i = 0; i < kLatencyBuckets; ++i) {
        acc += counts[i];
        if (acc >= target) {
            if (i == kLatencyBuckets - 1) { return max_ms; }
            const double upper_ms = static_cast<double>(kBucketUpperUs[i]) / 1000.0;
            return max_ms > 0.0 ? std::min(upper_ms, max_ms) : upper_ms;
        }
    }
    return max_ms;
}

} // namespace

PageOwnershipBound compute_page_ownership_bound(
    std::uint64_t host_budget_bytes,
    std::uint64_t occupied_bytes,
    std::uint64_t incoming_checkpoint_bytes) noexcept {
    PageOwnershipBound out;
    out.host_budget_bytes         = host_budget_bytes;
    out.occupied_bytes            = occupied_bytes;
    out.incoming_checkpoint_bytes = incoming_checkpoint_bytes;
    out.recommended_min_bytes     = incoming_checkpoint_bytes > (std::numeric_limits<std::uint64_t>::max() / 2)
                                        ? std::numeric_limits<std::uint64_t>::max()
                                        : (2ULL * incoming_checkpoint_bytes);

    if (host_budget_bytes == 0) {
        out.sync_wait_lower_bound_bytes = 0;
        out.advisory                    = "disabled";
        return out;
    }
    const std::uint64_t required =
        occupied_bytes > (std::numeric_limits<std::uint64_t>::max() - incoming_checkpoint_bytes)
            ? std::numeric_limits<std::uint64_t>::max()
            : (occupied_bytes + incoming_checkpoint_bytes);
    out.sync_wait_lower_bound_bytes =
        required > host_budget_bytes ? (required - host_budget_bytes) : 0ULL;

    if (incoming_checkpoint_bytes == 0 || host_budget_bytes >= out.recommended_min_bytes) {
        out.advisory = "healthy";
    } else if (host_budget_bytes < incoming_checkpoint_bytes) {
        out.advisory = "undersized";
    } else {
        out.advisory = "tight";
    }
    return out;
}

StorageRestoreReadGuard::StorageRestoreReadGuard() noexcept {
    g_active_restore_reads.fetch_add(1, std::memory_order_acq_rel);
}

StorageRestoreReadGuard::~StorageRestoreReadGuard() noexcept {
    if (g_active_restore_reads.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        g_active_restore_reads.notify_all();
    }
}

void yield_spill_writer_for_restore_reads() noexcept {
    std::uint32_t active = g_active_restore_reads.load(std::memory_order_acquire);
    if (active == 0) { return; }
    g_spill_read_yields.fetch_add(1, std::memory_order_relaxed);
    while (active != 0) {
        g_active_restore_reads.wait(active, std::memory_order_acquire);
        active = g_active_restore_reads.load(std::memory_order_acquire);
    }
}

void record_spill_write_chunk_overlap_check() noexcept {
    if (g_active_restore_reads.load(std::memory_order_acquire) != 0) {
        g_restore_write_overlaps.fetch_add(1, std::memory_order_relaxed);
    }
}

AdaptiveSpillWriteProfile compute_adaptive_spill_write_profile(
    std::uint64_t configured_cap_mib_s,
    bool ple_active_recently,
    double recent_ple_max_ms) noexcept {
    AdaptiveSpillWriteProfile out;
    out.rate_cap_mib_s = configured_cap_mib_s;
    out.chunk_bytes    = kDefaultSpillChunkBytes;
    out.pause_writes   = false;
    if (!ple_active_recently) { return out; }
    const double pause_ms    = runtime_knob_ple_backoff_pause_ms();
    const double severe_ms   = pause_ms * 0.60;
    const double elevated_ms = pause_ms * 0.32;
    std::uint64_t adaptive_cap = kPleHealthySpillCapMiBs;
    std::uint64_t chunk_bytes  = kPleSpillChunkBytes;
    if (recent_ple_max_ms >= pause_ms) {
        adaptive_cap     = kPleCriticalSpillCapMiBs;
        chunk_bytes      = kPleSevereChunkBytes;
        out.pause_writes = true;
    } else if (recent_ple_max_ms >= severe_ms) {
        adaptive_cap = kPleSevereSpillCapMiBs;
        chunk_bytes  = kPleSevereChunkBytes;
    } else if (recent_ple_max_ms >= elevated_ms) {
        adaptive_cap = kPleElevatedSpillCapMiBs;
    }
    out.rate_cap_mib_s =
        configured_cap_mib_s > 0 ? std::min(configured_cap_mib_s, adaptive_cap) : adaptive_cap;
    out.chunk_bytes = chunk_bytes;
    return out;
}

AdaptiveSpillWriteProfile current_adaptive_spill_write_profile(
    std::uint64_t configured_cap_mib_s) noexcept {
    const std::uint64_t last_ns = g_last_ple_read_steady_ns.load(std::memory_order_relaxed);
    if (last_ns == 0) {
        return compute_adaptive_spill_write_profile(configured_cap_mib_s, false, 0.0);
    }
    const std::uint64_t now_ns = steady_now_ns();
    const bool active          = now_ns >= last_ns && (now_ns - last_ns) <= kPleActiveWindowNs;
    const double recent_ms =
        active ? static_cast<double>(g_recent_ple_max_ns.load(std::memory_order_relaxed)) / 1e6
               : 0.0;
    return compute_adaptive_spill_write_profile(configured_cap_mib_s, active, recent_ms);
}

void record_storage_host_cache_config(std::uint64_t host_budget_bytes,
                                      std::uint64_t ref_checkpoint_bytes) noexcept {
    g_host_cache_budget_bytes.store(host_budget_bytes, std::memory_order_relaxed);
    g_ref_checkpoint_bytes.store(ref_checkpoint_bytes, std::memory_order_relaxed);
}

void record_ple_direct_read_ns(std::uint64_t latency_ns, std::size_t row_count) noexcept {
    const std::uint64_t now_ns = steady_now_ns();
    g_last_ple_read_steady_ns.store(now_ns, std::memory_order_relaxed);
    std::uint64_t win_start = g_recent_ple_window_start_ns.load(std::memory_order_relaxed);
    if (win_start == 0 || now_ns < win_start || (now_ns - win_start) > kPleActiveWindowNs) {
        if (g_recent_ple_window_start_ns.compare_exchange_strong(
                win_start, now_ns, std::memory_order_relaxed)) {
            g_recent_ple_max_ns.store(latency_ns, std::memory_order_relaxed);
        } else {
            atomic_max_u64(g_recent_ple_max_ns, latency_ns);
        }
    } else {
        atomic_max_u64(g_recent_ple_max_ns, latency_ns);
    }
    g_ple_read_batches.fetch_add(1, std::memory_order_relaxed);
    if (row_count <= kDecodeBatchMaxRows) {
        g_ple_decode_read_batches.fetch_add(1, std::memory_order_relaxed);
        atomic_max_u64(g_ple_read_max_ns, latency_ns);
        g_ple_decode_hist[bucket_index(latency_ns)].fetch_add(1, std::memory_order_relaxed);
    }
}

void record_spill_sync_wait_ns(std::uint64_t wait_ns) noexcept {
    g_spill_sync_count.fetch_add(1, std::memory_order_relaxed);
    g_spill_sync_wait_ns_total.fetch_add(wait_ns, std::memory_order_relaxed);
    atomic_max_u64(g_spill_sync_wait_ns_max, wait_ns);
}

void record_spill_async_completed() noexcept {
    g_spill_async_count.fetch_add(1, std::memory_order_relaxed);
}

void record_spill_ple_backoff() noexcept {
    g_spill_ple_backoffs.fetch_add(1, std::memory_order_relaxed);
}

void record_storage_disk_cache_usage(std::uint64_t budget_bytes,
                                     std::uint64_t used_bytes) noexcept {
    g_disk_cache_budget_bytes.store(budget_bytes, std::memory_order_relaxed);
    g_disk_cache_used_bytes.store(used_bytes, std::memory_order_relaxed);
}

void record_disk_cache_eviction() noexcept {
    g_disk_cache_evictions.fetch_add(1, std::memory_order_relaxed);
}

void record_disk_spill_error(bool /*enospc*/) noexcept {
    g_disk_spill_errors.fetch_add(1, std::memory_order_relaxed);
}

void record_corrupt_disk_image_removed() noexcept {
    g_corrupt_disk_images_removed.fetch_add(1, std::memory_order_relaxed);
}

void record_disk_write_backoff_state(bool active) noexcept {
    g_disk_write_backoff_active.store(active, std::memory_order_relaxed);
}

void record_restore_read_ns(std::uint64_t latency_ns) noexcept {
    g_restore_read_count.fetch_add(1, std::memory_order_relaxed);
    atomic_max_u64(g_restore_read_max_ns, latency_ns);
}

StorageIoTelemetry snapshot_storage_io_telemetry() noexcept {
    StorageIoTelemetry out;
    const std::uint64_t budget = g_host_cache_budget_bytes.load(std::memory_order_relaxed);
    const std::uint64_t ref_cp = g_ref_checkpoint_bytes.load(std::memory_order_relaxed);
    // Steady-state bound assumes one resident checkpoint plus one incoming checkpoint.
    const auto bound = compute_page_ownership_bound(budget, ref_cp, ref_cp);
    out.host_cache_budget_bytes     = bound.host_budget_bytes;
    out.ref_checkpoint_bytes        = bound.incoming_checkpoint_bytes;
    out.sync_wait_lower_bound_bytes = bound.sync_wait_lower_bound_bytes;
    out.recommended_min_bytes       = bound.recommended_min_bytes;
    out.host_cache_advisory         = bound.advisory;

    out.ple_read_batches        = g_ple_read_batches.load(std::memory_order_relaxed);
    out.ple_decode_read_batches = g_ple_decode_read_batches.load(std::memory_order_relaxed);
    out.ple_read_max_ms         = static_cast<double>(g_ple_read_max_ns.load(std::memory_order_relaxed)) / 1e6;

    std::array<std::uint64_t, kLatencyBuckets> hist{};
    std::uint64_t hist_total = 0;
    for (std::size_t i = 0; i < kLatencyBuckets; ++i) {
        hist[i] = g_ple_decode_hist[i].load(std::memory_order_relaxed);
        hist_total += hist[i];
    }
    out.ple_read_p50_ms = histogram_quantile_ms(hist, hist_total, 0.50, out.ple_read_max_ms);
    out.ple_read_p99_ms = histogram_quantile_ms(hist, hist_total, 0.99, out.ple_read_max_ms);

    out.spill_sync_count         = g_spill_sync_count.load(std::memory_order_relaxed);
    out.spill_sync_wait_ms_total = static_cast<double>(g_spill_sync_wait_ns_total.load(std::memory_order_relaxed)) / 1e6;
    out.spill_sync_wait_ms_max   = static_cast<double>(g_spill_sync_wait_ns_max.load(std::memory_order_relaxed)) / 1e6;
    out.spill_async_count        = g_spill_async_count.load(std::memory_order_relaxed);
    out.spill_read_yields        = g_spill_read_yields.load(std::memory_order_relaxed);
    out.spill_ple_backoffs       = g_spill_ple_backoffs.load(std::memory_order_relaxed);

    out.disk_cache_budget_bytes     = g_disk_cache_budget_bytes.load(std::memory_order_relaxed);
    out.disk_cache_used_bytes       = g_disk_cache_used_bytes.load(std::memory_order_relaxed);
    out.disk_cache_evictions        = g_disk_cache_evictions.load(std::memory_order_relaxed);
    out.disk_spill_errors           = g_disk_spill_errors.load(std::memory_order_relaxed);
    out.corrupt_disk_images_removed = g_corrupt_disk_images_removed.load(std::memory_order_relaxed);
    out.disk_write_backoff_active   = g_disk_write_backoff_active.load(std::memory_order_relaxed);

    out.restore_read_count     = g_restore_read_count.load(std::memory_order_relaxed);
    out.restore_read_ms_max    = static_cast<double>(g_restore_read_max_ns.load(std::memory_order_relaxed)) / 1e6;
    out.restore_write_overlaps = g_restore_write_overlaps.load(std::memory_order_relaxed);

    if (out.restore_write_overlaps > 0) {
        out.storage_io_status   = "degraded_rw_overlap";
        out.storage_io_degraded = true;
    } else if (out.disk_spill_errors > 0 || out.disk_write_backoff_active) {
        out.storage_io_status   = "degraded_disk_write_error";
        out.storage_io_degraded = true;
    } else if (out.ple_decode_read_batches >= kPleTailMinBatches &&
               out.ple_read_p99_ms > kPleTailDegradedMs) {
        out.storage_io_status   = "degraded_ple_read_tail";
        out.storage_io_degraded = true;
    } else if (out.spill_sync_wait_ms_max > kSpillWaitDegradedMs) {
        out.storage_io_status   = "degraded_spill_wait";
        out.storage_io_degraded = true;
    } else {
        out.storage_io_status   = "ok";
        out.storage_io_degraded = false;
    }
    return out;
}

void reset_storage_io_telemetry() noexcept {
    g_last_ple_read_steady_ns.store(0, std::memory_order_relaxed);
    g_recent_ple_window_start_ns.store(0, std::memory_order_relaxed);
    g_recent_ple_max_ns.store(0, std::memory_order_relaxed);
    g_ple_read_batches.store(0, std::memory_order_relaxed);
    g_ple_decode_read_batches.store(0, std::memory_order_relaxed);
    g_ple_read_max_ns.store(0, std::memory_order_relaxed);
    for (auto& b : g_ple_decode_hist) { b.store(0, std::memory_order_relaxed); }

    g_spill_sync_count.store(0, std::memory_order_relaxed);
    g_spill_sync_wait_ns_total.store(0, std::memory_order_relaxed);
    g_spill_sync_wait_ns_max.store(0, std::memory_order_relaxed);
    g_spill_async_count.store(0, std::memory_order_relaxed);
    g_spill_read_yields.store(0, std::memory_order_relaxed);
    g_spill_ple_backoffs.store(0, std::memory_order_relaxed);
    g_disk_spill_errors.store(0, std::memory_order_relaxed);

    g_restore_read_count.store(0, std::memory_order_relaxed);
    g_restore_read_max_ns.store(0, std::memory_order_relaxed);
    g_restore_write_overlaps.store(0, std::memory_order_relaxed);
}

} // namespace ninfer
