#include "ninfer/storage_io_telemetry.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <thread>

namespace {

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

constexpr std::uint64_t MiB(std::uint64_t n) { return n << 20U; }

void test_page_ownership_bound() {
    // Reproduces the three untested cache-budget lower bounds: 48, 16, and 64 MiB.
    {
        const auto b = ninfer::compute_page_ownership_bound(MiB(256), MiB(208), MiB(96));
        check(b.sync_wait_lower_bound_bytes == MiB(48), "bound 48 MiB mismatch");
        check(b.advisory == "healthy", "256 MiB >= 2*96 MiB should be healthy");
    }
    {
        const auto b = ninfer::compute_page_ownership_bound(MiB(320), MiB(240), MiB(96));
        check(b.sync_wait_lower_bound_bytes == MiB(16), "bound 16 MiB mismatch");
    }
    {
        const auto b = ninfer::compute_page_ownership_bound(MiB(192), MiB(160), MiB(96));
        check(b.sync_wait_lower_bound_bytes == MiB(64), "bound 64 MiB mismatch");
    }
    {
        const auto tight = ninfer::compute_page_ownership_bound(MiB(512), MiB(320), MiB(320));
        check(tight.advisory == "tight", "budget in [C, 2C) must report tight");
        check(tight.sync_wait_lower_bound_bytes == MiB(128), "tight bound must be 128 MiB");
    }
    {
        const auto under = ninfer::compute_page_ownership_bound(MiB(256), MiB(320), MiB(320));
        check(under.advisory == "undersized", "budget < C must report undersized");
    }
    {
        const auto off = ninfer::compute_page_ownership_bound(0, MiB(320), MiB(320));
        check(off.advisory == "disabled", "budget == 0 must report disabled");
        check(off.sync_wait_lower_bound_bytes == 0, "disabled bound must be 0");
    }
}

void test_read_priority_yield() {
    ninfer::reset_storage_io_telemetry();
    std::atomic<bool> writer_entered{false};
    std::atomic<bool> writer_passed{false};

    std::thread writer;
    {
        ninfer::StorageRestoreReadGuard guard;
        writer = std::thread([&] {
            writer_entered.store(true, std::memory_order_release);
            ninfer::yield_spill_writer_for_restore_reads();
            ninfer::record_spill_write_chunk_overlap_check();
            writer_passed.store(true, std::memory_order_release);
        });
        while (!writer_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        check(!writer_passed.load(std::memory_order_acquire),
              "spill writer must remain yielded while restore read guard is held");
    }
    writer.join();
    check(writer_passed.load(std::memory_order_acquire),
          "spill writer must resume after restore read guard exits");
    const auto snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.spill_read_yields >= 1, "spill_read_yields must increment");
    check(snap.restore_write_overlaps == 0, "restore_write_overlaps must remain 0");
    check(!snap.storage_io_degraded && snap.storage_io_status == "ok",
          "clean yield must keep storage_io_status ok");
}

void test_ple_histogram_and_reset() {
    ninfer::reset_storage_io_telemetry();
    ninfer::record_storage_host_cache_config(MiB(2048), MiB(320));

    // Large prefill batches (>256 rows) should NOT trigger decode-path tail degradation.
    for (int i = 0; i < 12; ++i) {
        ninfer::record_ple_direct_read_ns(45ULL * 1000ULL * 1000ULL, 4096);
    }
    auto snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.ple_read_batches == 12 && snap.ple_decode_read_batches == 0,
          "prefill batches must not count as decode batches");
    check(snap.storage_io_status == "ok" && !snap.storage_io_degraded,
          "prefill latency alone must not trigger decode tail degradation");

    // Healthy decode batches (1 ms).
    for (int i = 0; i < 20; ++i) {
        ninfer::record_ple_direct_read_ns(1ULL * 1000ULL * 1000ULL, 64);
    }
    snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.ple_decode_read_batches == 20, "expected 20 decode batches");
    check(snap.ple_read_p99_ms <= 2.0 && snap.storage_io_status == "ok",
          "1 ms decode batches must be healthy");

    // Inject one 60 ms SSD tail spike -> P99 crosses 25 ms threshold.
    ninfer::record_ple_direct_read_ns(60ULL * 1000ULL * 1000ULL, 64);
    snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.ple_read_p99_ms > 25.0 && snap.storage_io_degraded &&
              snap.storage_io_status == "degraded_ple_read_tail",
          "60 ms decode P99 spike must report degraded_ple_read_tail");

    // Window reset clears transient degradation while preserving host cache config.
    ninfer::reset_storage_io_telemetry();
    snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.ple_read_batches == 0 && !snap.storage_io_degraded &&
              snap.storage_io_status == "ok",
          "reset must clear counters and degradation");
    check(snap.host_cache_budget_bytes == MiB(2048) && snap.host_cache_advisory == "healthy",
          "reset must preserve configured host cache budget");
}

void test_adaptive_ple_spill_throttle() {
    // Pure policy checks: 4-tier PLE read-tail pacing + critical circuit-breaker pause.
    const auto idle = ninfer::compute_adaptive_spill_write_profile(0, false, 0.0);
    check(idle.rate_cap_mib_s == 0 && idle.chunk_bytes == MiB(4) && !idle.pause_writes,
          "non-PLE / idle workload must run unthrottled 4 MiB chunks");

    const auto healthy = ninfer::compute_adaptive_spill_write_profile(0, true, 1.5);
    check(healthy.rate_cap_mib_s == 512 && healthy.chunk_bytes == MiB(1) && !healthy.pause_writes,
          "active healthy PLE (<8ms) must pace spill to 512 MiB/s in 1 MiB chunks");

    const auto elevated = ninfer::compute_adaptive_spill_write_profile(0, true, 12.0);
    check(elevated.rate_cap_mib_s == 256 && elevated.chunk_bytes == MiB(1) &&
              !elevated.pause_writes,
          "elevated PLE (8..15ms) must throttle spill to 256 MiB/s in 1 MiB chunks");

    const auto severe = ninfer::compute_adaptive_spill_write_profile(0, true, 18.0);
    check(severe.rate_cap_mib_s == 96 && severe.chunk_bytes == (512ULL << 10) &&
              !severe.pause_writes,
          "severe PLE (15..25ms) must throttle spill to 96 MiB/s in 512 KiB chunks");

    const auto critical = ninfer::compute_adaptive_spill_write_profile(0, true, 28.0);
    check(critical.rate_cap_mib_s == 64 && critical.chunk_bytes == (512ULL << 10) &&
              critical.pause_writes,
          "critical PLE (>=25ms) must engage pause_writes circuit-breaker backoff");

    const auto explicit_low = ninfer::compute_adaptive_spill_write_profile(32, true, 28.0);
    check(explicit_low.rate_cap_mib_s == 32 && explicit_low.chunk_bytes == (512ULL << 10) &&
              explicit_low.pause_writes,
          "lower explicit user cap must never be exceeded");

    // Live telemetry integration checks + 250 ms epoch reset check.
    ninfer::reset_storage_io_telemetry();
    const auto before = ninfer::current_adaptive_spill_write_profile(0);
    check(before.rate_cap_mib_s == 0 && before.chunk_bytes == MiB(4) && !before.pause_writes,
          "after reset without PLE reads, adaptive profile must be unthrottled");

    ninfer::record_ple_direct_read_ns(2ULL * 1000ULL * 1000ULL, 32);
    const auto live_healthy = ninfer::current_adaptive_spill_write_profile(0);
    check(live_healthy.rate_cap_mib_s == 512 && live_healthy.chunk_bytes == MiB(1) &&
              !live_healthy.pause_writes,
          "recent 2 ms PLE read must engage 512 MiB/s 1 MiB chunk profile");

    ninfer::record_ple_direct_read_ns(12ULL * 1000ULL * 1000ULL, 32);
    const auto live_elevated = ninfer::current_adaptive_spill_write_profile(0);
    check(live_elevated.rate_cap_mib_s == 256 && live_elevated.chunk_bytes == MiB(1) &&
              !live_elevated.pause_writes,
          "recent 12 ms PLE read must engage 256 MiB/s 1 MiB chunk profile");

    ninfer::record_ple_direct_read_ns(18ULL * 1000ULL * 1000ULL, 32);
    const auto live_severe = ninfer::current_adaptive_spill_write_profile(0);
    check(live_severe.rate_cap_mib_s == 96 && live_severe.chunk_bytes == (512ULL << 10) &&
              !live_severe.pause_writes,
          "recent 18 ms PLE read must engage 96 MiB/s 512 KiB chunk profile");

    ninfer::record_ple_direct_read_ns(30ULL * 1000ULL * 1000ULL, 32);
    const auto live_critical = ninfer::current_adaptive_spill_write_profile(0);
    check(live_critical.pause_writes && live_critical.rate_cap_mib_s == 64,
          "recent 30 ms PLE read must engage critical pause_writes backoff");

    // Continuous PLE traffic past 250 ms must rotate the epoch window rather than sticking at 30 ms.
    std::this_thread::sleep_for(std::chrono::milliseconds(140));
    ninfer::record_ple_direct_read_ns(1ULL * 1000ULL * 1000ULL, 32);
    std::this_thread::sleep_for(std::chrono::milliseconds(140));
    ninfer::record_ple_direct_read_ns(1ULL * 1000ULL * 1000ULL, 32);
    const auto recovered = ninfer::current_adaptive_spill_write_profile(0);
    check(recovered.rate_cap_mib_s == 512 && recovered.chunk_bytes == MiB(1) &&
              !recovered.pause_writes,
          "epoch window must recover from old 30 ms spike under continuous PLE reads");

    // Disk quota & PLE backoff counter accounting + reset persistence check.
    ninfer::record_storage_disk_cache_usage(MiB(32768), MiB(4096));
    ninfer::record_disk_cache_eviction();
    ninfer::record_spill_ple_backoff();
    auto snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.disk_cache_budget_bytes == MiB(32768) && snap.disk_cache_used_bytes == MiB(4096) &&
              snap.disk_cache_evictions == 1 && snap.spill_ple_backoffs == 1,
          "disk cache usage/evictions and PLE backoff counters must be reported");

    ninfer::reset_storage_io_telemetry();
    snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.disk_cache_budget_bytes == MiB(32768) && snap.disk_cache_used_bytes == MiB(4096) &&
              snap.disk_cache_evictions == 1 && snap.spill_ple_backoffs == 0,
          "reset must clear windowed backoff counters while keeping cumulative disk usage/budget/evictions");
}

void test_disk_write_error_and_corrupt_image_telemetry() {
    ninfer::reset_storage_io_telemetry();
    ninfer::record_disk_write_backoff_state(false);
    const auto base = ninfer::snapshot_storage_io_telemetry();
    check(base.disk_spill_errors == 0 && !base.disk_write_backoff_active &&
              base.storage_io_status == "ok" && !base.storage_io_degraded,
          "clean baseline must have 0 disk spill errors and ok status");

    ninfer::record_disk_spill_error(true);
    ninfer::record_disk_write_backoff_state(true);
    ninfer::record_corrupt_disk_image_removed();
    auto snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.disk_spill_errors == 1 && snap.disk_write_backoff_active &&
              snap.corrupt_disk_images_removed == base.corrupt_disk_images_removed + 1,
          "disk spill error, backoff state, and corrupt image counters must update");
    check(snap.storage_io_degraded && snap.storage_io_status == "degraded_disk_write_error",
          "disk spill error must mark storage_io_status degraded_disk_write_error");

    // Window reset clears windowed disk_spill_errors but preserves live backoff state and
    // cumulative corrupt_disk_images_removed counter.
    ninfer::reset_storage_io_telemetry();
    snap = ninfer::snapshot_storage_io_telemetry();
    check(snap.disk_spill_errors == 0 && snap.disk_write_backoff_active &&
              snap.corrupt_disk_images_removed == base.corrupt_disk_images_removed + 1 &&
              snap.storage_io_status == "degraded_disk_write_error",
          "reset keeps active circuit-breaker degraded status and cumulative corrupt count");

    ninfer::record_disk_write_backoff_state(false);
    snap = ninfer::snapshot_storage_io_telemetry();
    check(!snap.disk_write_backoff_active && !snap.storage_io_degraded &&
              snap.storage_io_status == "ok",
          "clearing backoff returns storage_io_status to ok");
}

} // namespace

int main() {
    test_page_ownership_bound();
    test_read_priority_yield();
    test_ple_histogram_and_reset();
    test_adaptive_ple_spill_throttle();
    test_disk_write_error_and_corrupt_image_telemetry();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS: atlas_storage_io_telemetry_test\n";
    return 0;
}
