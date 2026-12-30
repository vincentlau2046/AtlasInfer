#include "ninfer/runtime_knobs.h"
#include "ninfer/storage_io_telemetry.h"
#include "ninfer/workload_fingerprint.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

void test_runtime_knobs_transactional_and_ple_scaling() {
    ninfer::RuntimeKnobsSnapshot base;
    base.decode_rounds_per_prefill = 32;
    base.short_lead_threshold      = 512;
    base.prefill_max_skip          = 8;
    base.admission_batch           = 0;
    base.think_stitch_enabled      = false;
    base.specstitch_min_tokens     = 256;
    base.draft_tokens_cap          = 7;
    base.tool_loop_guard           = 4;
    base.disk_kv_write_mib_s       = 0;
    base.ple_backoff_pause_ms      = 25.0;
    base.disk_redundant_tail_gap   = 1024;

    ninfer::RuntimeKnobBounds bounds;
    bounds.think_stitch_available = true;
    bounds.draft_tokens_max       = 7;
    ninfer::initialize_runtime_knobs(base, bounds);

    CHECK(ninfer::runtime_knobs_initialized());
    CHECK(ninfer::runtime_knobs_generation() == 1);
    CHECK(ninfer::runtime_knobs_overridden_keys().empty());
    CHECK(ninfer::runtime_knob_draft_tokens_cap(7) == 7);

    // Transactional rejection: valid field + out-of-bounds field must NOT mutate ANY atomic.
    ninfer::RuntimeKnobsPatch bad;
    bad.decode_rounds_per_prefill = 16;
    bad.draft_tokens_cap          = 9; // exceeds draft_tokens_max=7
    const auto r_bad = ninfer::apply_runtime_knobs_patch(bad);
    CHECK(!r_bad.ok);
    CHECK(ninfer::runtime_knobs_generation() == 1);
    CHECK(ninfer::runtime_knob_decode_rounds_per_prefill(99) == 32);

    // Valid multi-field hot patch
    ninfer::RuntimeKnobsPatch good;
    good.decode_rounds_per_prefill = 12;
    good.short_lead_threshold      = 1024;
    good.prefill_max_skip          = 4;
    good.think_stitch_enabled      = true;
    good.specstitch_min_tokens     = 64;
    good.draft_tokens_cap          = 4;
    good.disk_kv_write_mib_s       = 192;
    good.ple_backoff_pause_ms      = 15.0;
    good.disk_redundant_tail_gap   = 512;
    const auto r_ok = ninfer::apply_runtime_knobs_patch(good);
    CHECK(r_ok.ok);
    CHECK(r_ok.generation == 2);
    CHECK(r_ok.applied_keys.size() == 9);
    CHECK(ninfer::runtime_knob_decode_rounds_per_prefill(32) == 12);
    CHECK(ninfer::runtime_knob_short_lead_threshold() == 1024);
    CHECK(ninfer::runtime_knob_prefill_max_skip() == 4);
    CHECK(ninfer::runtime_knob_think_stitch_enabled(false));
    CHECK(ninfer::runtime_knob_specstitch_min_tokens(256) == 64);
    CHECK(ninfer::runtime_knob_draft_tokens_cap(7) == 4);
    CHECK(ninfer::runtime_knob_disk_kv_write_mib_s(0) == 192);
    CHECK(std::abs(ninfer::runtime_knob_ple_backoff_pause_ms() - 15.0) < 1e-6);
    CHECK(ninfer::runtime_knob_disk_redundant_tail_gap() == 512);
    CHECK(ninfer::runtime_knobs_overridden_keys().size() == 9);

    // Verify ple_backoff_pause_ms=15.0 immediately scales adaptive spill pause threshold
    const auto prof_pause = ninfer::compute_adaptive_spill_write_profile(0, true, 16.0);
    CHECK(prof_pause.pause_writes);
    const auto prof_severe = ninfer::compute_adaptive_spill_write_profile(0, true, 10.0);
    CHECK(!prof_severe.pause_writes);
    CHECK(prof_severe.rate_cap_mib_s == 96ULL);

    // Reset restores baseline atomically and bumps generation
    const auto restored = ninfer::reset_runtime_knobs_to_baseline();
    CHECK(restored.generation == 3);
    CHECK(restored.decode_rounds_per_prefill == 32);
    CHECK(!restored.think_stitch_enabled);
    CHECK(restored.draft_tokens_cap == 7);
    CHECK(std::abs(restored.ple_backoff_pause_ms - 25.0) < 1e-6);
    CHECK(ninfer::runtime_knobs_overridden_keys().empty());

    // After reset, 16.0 ms is severe (not pause) since pause threshold returned to 25.0 ms
    const auto prof_after = ninfer::compute_adaptive_spill_write_profile(0, true, 16.0);
    CHECK(!prof_after.pause_writes);
    CHECK(prof_after.rate_cap_mib_s == 96ULL);

    // Think stitch rejected when unavailable
    bounds.think_stitch_available = false;
    ninfer::initialize_runtime_knobs(base, bounds);
    ninfer::RuntimeKnobsPatch stitch_try;
    stitch_try.think_stitch_enabled = true;
    CHECK(!ninfer::apply_runtime_knobs_patch(stitch_try).ok);

    // Re-init back to available for subsequent tests
    bounds.think_stitch_available = true;
    ninfer::initialize_runtime_knobs(base, bounds);
}

void test_runtime_knobs_concurrent_stress() {
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            const auto d = ninfer::runtime_knob_decode_rounds_per_prefill(32);
            const auto s = ninfer::runtime_knob_short_lead_threshold();
            const auto k = ninfer::runtime_knob_draft_tokens_cap(7);
            CHECK(d >= 1 && d <= 4096);
            CHECK(s >= 64 && s <= 4096);
            CHECK(k <= 7);
        }
    });
    for (std::uint32_t i = 0; i < 200; ++i) {
        ninfer::RuntimeKnobsPatch p;
        p.decode_rounds_per_prefill = 8 + (i % 32);
        p.short_lead_threshold      = 256 + (i % 4) * 256;
        p.draft_tokens_cap          = i % 8;
        CHECK(ninfer::apply_runtime_knobs_patch(p).ok);
    }
    stop.store(true, std::memory_order_relaxed);
    reader.join();
    (void)ninfer::reset_runtime_knobs_to_baseline();
}

void test_workload_fingerprint_and_signals() {
    ninfer::reset_workload_fingerprint();
    ninfer::reset_storage_io_telemetry();

    // Idle while active_requests == 0 must be >= 0; active > 0 must report exact 0.0
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(ninfer::current_workload_idle_seconds(0) >= 0.01);
    CHECK(ninfer::current_workload_idle_seconds(1) == 0.0);

    // Feed 12 single-agent tool-heavy turns with low speculation acceptance + 1 context overflow
    for (int i = 0; i < 12; ++i) {
        ninfer::record_workload_request_admitted(1);
        ninfer::WorkloadRequestSample s;
        s.prompt_tokens        = 12000;
        s.reused_prompt_tokens = 11500;
        s.output_tokens        = 96;
        s.reasoning_tokens     = 40;
        s.concurrent_active    = 1;
        s.ttft_ms              = 180.0;
        s.total_ms             = 650.0;
        s.has_tools            = true;
        s.produced_tool_calls  = true;
        s.spec_proposed_tokens = 100;
        s.spec_accepted_tokens = 15; // 15% accept rate (< 25%)
        ninfer::record_workload_request_completed(s);
    }
    ninfer::record_workload_request_rejected(/*context_overflow=*/true);

    const auto fp = ninfer::snapshot_workload_fingerprint(0);
    CHECK(fp.requests_total == 13);
    CHECK(fp.requests_ok == 12);
    CHECK(fp.requests_context_overflow == 1);
    CHECK(fp.requests_with_tools == 12);
    CHECK(fp.requests_produced_tools == 12);
    CHECK(fp.concurrency_hist[0] == 12);
    CHECK(fp.prompt_len_hist[2] == 12); // 8K..24K
    CHECK(fp.output_len_hist[1] == 12); // 33..128
    CHECK(fp.prefix_reuse_hist[3] == 12); // >90%
    CHECK(fp.ttft_ms_hist[1] == 12); // 100..300 ms
    CHECK(fp.spec_proposed_tokens_total == 1200);
    CHECK(fp.spec_accepted_tokens_total == 180);

    ninfer::StorageIoTelemetry st;
    st.ple_read_p99_ms         = 20.0;
    st.spill_ple_backoffs      = 3;
    st.disk_cache_budget_bytes = 4ULL << 30;
    st.disk_cache_used_bytes   = 3800ULL << 20;
    st.disk_cache_evictions    = 60;

    const auto knobs   = ninfer::snapshot_runtime_knobs();
    const auto signals = ninfer::classify_workload_signals(fp, st, knobs);

    auto has_code = [&](const char* code) {
        for (const auto& sig : signals) {
            if (sig.code == code) { return true; }
        }
        return false;
    };
    CHECK(has_code("single_agent_tool_heavy"));
    CHECK(has_code("context_overflow_pressure"));
    CHECK(has_code("shared_nvme_ple_contention"));
    CHECK(has_code("disk_quota_thrashing"));
    CHECK(has_code("low_speculation_acceptance"));

    ninfer::reset_workload_fingerprint();
    const auto cleared = ninfer::snapshot_workload_fingerprint(0);
    CHECK(cleared.requests_total == 0);
    CHECK(cleared.requests_context_overflow == 0);
}

void test_foreground_preempt_latch() {
    ninfer::ForegroundPreemptLatch latch;
    CHECK(latch.seq() == 0);

    // Timeout path when no foreground request arrives
    std::uint64_t obs = 999;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(!latch.wait_after(0, 25, &obs));
    CHECK(obs == 0);
    const auto elapsed_to = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(elapsed_to >= 15);

    // Sub-millisecond wakeup when foreground request arrives while waiting
    std::atomic<bool> woken{false};
    std::uint64_t woke_seq = 0;
    std::thread waiter([&] {
        woken.store(latch.wait_after(0, 5000, &woke_seq), std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const auto t_notify = std::chrono::steady_clock::now();
    CHECK(latch.notify() == 1);
    waiter.join();
    const auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_notify).count();
    CHECK(woken.load(std::memory_order_acquire));
    CHECK(woke_seq == 1);
    CHECK(wake_ms < 200);

    // Stop unblocks pending waiter cleanly without marking preempted
    std::atomic<bool> stop_ret{true};
    std::thread waiter2([&] {
        stop_ret.store(latch.wait_after(1, 5000, &woke_seq), std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const auto t_stop = std::chrono::steady_clock::now();
    latch.stop();
    waiter2.join();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_stop).count();
    CHECK(!stop_ret.load(std::memory_order_acquire));
    CHECK(stop_ms < 200);
}

} // namespace

int main() {
    test_runtime_knobs_transactional_and_ple_scaling();
    test_runtime_knobs_concurrent_stress();
    test_workload_fingerprint_and_signals();
    test_foreground_preempt_latch();
    std::printf("PASS: atlas_runtime_knobs_and_fingerprint_test (all checks passed)\n");
    return 0;
}
