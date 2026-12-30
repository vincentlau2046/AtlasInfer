#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ninfer {

// Analytical page-ownership lower bound for synchronous spill progress before first read:
//   B_sync = max(0, occupied_bytes + incoming_checkpoint_bytes - host_budget_bytes).
struct PageOwnershipBound {
    std::uint64_t host_budget_bytes           = 0;
    std::uint64_t occupied_bytes              = 0;
    std::uint64_t incoming_checkpoint_bytes   = 0;
    std::uint64_t sync_wait_lower_bound_bytes = 0;
    std::uint64_t recommended_min_bytes       = 0;
    std::string_view advisory                 = "disabled";
};

[[nodiscard]] PageOwnershipBound compute_page_ownership_bound(
    std::uint64_t host_budget_bytes,
    std::uint64_t occupied_bytes,
    std::uint64_t incoming_checkpoint_bytes) noexcept;

// Process-wide read-priority coordinator for ContextImageStore background spill writers.
// Restore readers hold StorageRestoreReadGuard after acquiring host pages; async spill workers
// yield between 4 MiB chunks while any restore read is active so recovery reads do not contend
// with background write()/fdatasync() bursts on a shared SSD.
class StorageRestoreReadGuard {
public:
    StorageRestoreReadGuard() noexcept;
    ~StorageRestoreReadGuard() noexcept;
    StorageRestoreReadGuard(const StorageRestoreReadGuard&) = delete;
    StorageRestoreReadGuard& operator=(const StorageRestoreReadGuard&) = delete;
};

void yield_spill_writer_for_restore_reads() noexcept;
void record_spill_write_chunk_overlap_check() noexcept;

// Adaptive background spill write profile that throttles or briefly pauses NVMe spill bursts
// when concurrent PLE direct reads are active on a shared SSD, while running unthrottled
// (4 MiB chunks) when no PLE reads are active (e.g., Muse Glimmer 1.5 or shutdown).
struct AdaptiveSpillWriteProfile {
    std::uint64_t rate_cap_mib_s = 0;          // 0 = unthrottled
    std::uint64_t chunk_bytes    = 4ULL << 20; // 4 MiB idle/non-PLE, 1 MiB / 512 KiB under active PLE
    bool          pause_writes   = false;      // true when recent PLE tail crosses critical threshold (>=25ms)
};

[[nodiscard]] AdaptiveSpillWriteProfile compute_adaptive_spill_write_profile(
    std::uint64_t configured_cap_mib_s,
    bool ple_active_recently,
    double recent_ple_max_ms) noexcept;

[[nodiscard]] AdaptiveSpillWriteProfile current_adaptive_spill_write_profile(
    std::uint64_t configured_cap_mib_s) noexcept;

struct StorageIoTelemetry {
    std::uint64_t host_cache_budget_bytes     = 0;
    std::uint64_t ref_checkpoint_bytes        = 0;
    std::uint64_t sync_wait_lower_bound_bytes = 0;
    std::uint64_t recommended_min_bytes       = 0;
    std::string_view host_cache_advisory      = "disabled";

    std::uint64_t ple_read_batches            = 0;
    std::uint64_t ple_decode_read_batches     = 0;
    double        ple_read_p50_ms             = 0.0;
    double        ple_read_p99_ms             = 0.0;
    double        ple_read_max_ms             = 0.0;

    std::uint64_t spill_sync_count            = 0;
    double        spill_sync_wait_ms_total    = 0.0;
    double        spill_sync_wait_ms_max      = 0.0;
    std::uint64_t spill_async_count           = 0;
    std::uint64_t spill_read_yields           = 0;
    std::uint64_t spill_ple_backoffs          = 0;

    std::uint64_t disk_cache_budget_bytes     = 0;
    std::uint64_t disk_cache_used_bytes       = 0;
    std::uint64_t disk_cache_evictions        = 0;
    std::uint64_t disk_spill_errors           = 0;
    std::uint64_t corrupt_disk_images_removed = 0;
    bool          disk_write_backoff_active   = false;

    std::uint64_t restore_read_count          = 0;
    double        restore_read_ms_max         = 0.0;
    std::uint64_t restore_write_overlaps      = 0;

    std::string_view storage_io_status        = "ok";
    bool          storage_io_degraded         = false;
};

// Records configured host cache budget and typical single-checkpoint byte size for advisory output.
void record_storage_host_cache_config(std::uint64_t host_budget_bytes,
                                      std::uint64_t ref_checkpoint_bytes) noexcept;

// Records one completed PLE direct/disk read batch latency. Small batches (row_count <= 256,
// decode-path reads) feed the decode-tail histogram used for SSD interference detection.
void record_ple_direct_read_ns(std::uint64_t latency_ns, std::size_t row_count) noexcept;

// Records synchronous spill write/reclaim wait latency on the request path.
void record_spill_sync_wait_ns(std::uint64_t wait_ns) noexcept;

// Records completion of one background asynchronous checkpoint spill.
void record_spill_async_completed() noexcept;

// Records one PLE read-tail backoff pause by the background spill writer.
void record_spill_ple_backoff() noexcept;

// Records disk-tier cache quota budget and current disk bytes used.
void record_storage_disk_cache_usage(std::uint64_t budget_bytes,
                                     std::uint64_t used_bytes) noexcept;

// Records one disk-tier checkpoint eviction due to disk quota enforcement.
void record_disk_cache_eviction() noexcept;

// Records one disk-tier spill write failure (e.g. ENOSPC / EIO / EROFS).
void record_disk_spill_error(bool enospc = false) noexcept;

// Records one corrupt or truncated disk checkpoint image removed during scan or restore.
void record_corrupt_disk_image_removed() noexcept;

// Updates whether the disk-tier spill write circuit-breaker backoff is currently active.
void record_disk_write_backoff_state(bool active) noexcept;

// Records one completed disk checkpoint restore read latency.
void record_restore_read_ns(std::uint64_t latency_ns) noexcept;

// Snapshots current window storage I/O telemetry and computes status/degradation flags.
[[nodiscard]] StorageIoTelemetry snapshot_storage_io_telemetry() noexcept;

// Resets windowed latency histograms and counters (keeps host cache config intact).
void reset_storage_io_telemetry() noexcept;

} // namespace ninfer
