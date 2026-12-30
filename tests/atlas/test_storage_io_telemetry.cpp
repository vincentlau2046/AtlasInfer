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
    // Pure policy checks: 3-tier non-starving adaptive pacing.
    const auto idle = ninfer::compute_adaptive_spill_write_profile(0, false, 0.0);
    check(idle.rate_cap_mib_s == 0 && idle.chunk_bytes == MiB(4),
          "non-PLE / idle workload must run unthrottled 4 MiB chunks");

    const auto healthy = ninfer::compute_adaptive_spill_write_profile(0, true, 1.5);
    check(healthy.rate_cap_mib_s == 512 && healthy.chunk_bytes == MiB(1),
          "active healthy PLE (<8ms) must pace spill to 512 MiB/s in 1 MiB chunks");

    const auto elevated = ninfer::compute_adaptive_spill_write_profile(0, true, 12.0);
    check(elevated.rate_cap_mib_s == 256 && elevated.chunk_bytes == MiB(1),
          "elevated PLE (8..20ms) must throttle spill to 256 MiB/s in 1 MiB chunks");

    const auto severe = ninfer::compute_adaptive_spill_write_profile(0, true, 25.0);
    check(severe.rate_cap_mib_s == 160 && severe.chunk_bytes == MiB(1),
          "severe PLE (>=20ms) must throttle spill to 160 MiB/s in 1 MiB chunks");

    const auto explicit_low = ninfer::compute_adaptive_spill_write_profile(64, true, 25.0);
    check(explicit_low.rate_cap_mib_s == 64 && explicit_low.chunk_bytes == MiB(1),
          "lower explicit user cap must never be exceeded");

    // Live telemetry integration checks + 250 ms epoch reset check.
    ninfer::reset_storage_io_telemetry();
    const auto before = ninfer::current_adaptive_spill_write_profile(0);
    check(before.rate_cap_mib_s == 0 && before.chunk_bytes == MiB(4),
          "after reset without PLE reads, adaptive profile must be unthrottled");

    ninfer::record_ple_direct_read_ns(2ULL * 1000ULL * 1000ULL, 32);
    const auto live_healthy = ninfer::current_adaptive_spill_write_profile(0);
    check(live_healthy.rate_cap_mib_s == 512 && live_healthy.chunk_bytes == MiB(1),
          "recent 2 ms PLE read must engage 512 MiB/s 1 MiB chunk profile");

    ninfer::record_ple_direct_read_ns(15ULL * 1000ULL * 1000ULL, 32);
    const auto live_elevated = ninfer::current_adaptive_spill_write_profile(0);
    check(live_elevated.rate_cap_mib_s == 256 && live_elevated.chunk_bytes == MiB(1),
          "recent 15 ms PLE read must engage 256 MiB/s 1 MiB chunk profile");

    ninfer::record_ple_direct_read_ns(30ULL * 1000ULL * 1000ULL, 32);
    const auto live_severe = ninfer::current_adaptive_spill_write_profile(0);
    check(live_severe.rate_cap_mib_s == 160 && live_severe.chunk_bytes == MiB(1),
          "recent 30 ms PLE read must engage 160 MiB/s 1 MiB chunk profile");

    // Continuous PLE traffic past 250 ms must rotate the epoch window rather than sticking at 30 ms.
    std::this_thread::sleep_for(std::chrono::milliseconds(140));
    ninfer::record_ple_direct_read_ns(1ULL * 1000ULL * 1000ULL, 32);
    std::this_thread::sleep_for(std::chrono::milliseconds(140));
    ninfer::record_ple_direct_read_ns(1ULL * 1000ULL * 1000ULL, 32);
    const auto recovered = ninfer::current_adaptive_spill_write_profile(0);
    check(recovered.rate_cap_mib_s == 512 && recovered.chunk_bytes == MiB(1),
          "epoch window must recover from old 30 ms spike under continuous PLE reads");

    ninfer::reset_storage_io_telemetry();
}

} // namespace

int main() {
    test_page_ownership_bound();
    test_read_priority_yield();
    test_ple_histogram_and_reset();
    test_adaptive_ple_spill_throttle();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS: atlas_storage_io_telemetry_test\n";
    return 0;
}
