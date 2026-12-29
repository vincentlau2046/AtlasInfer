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

} // namespace

int main() {
    test_page_ownership_bound();
    test_read_priority_yield();
    test_ple_histogram_and_reset();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS: atlas_storage_io_telemetry_test\n";
    return 0;
}
