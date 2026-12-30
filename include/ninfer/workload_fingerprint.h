#pragma once

#include "ninfer/runtime_knobs.h"
#include "ninfer/storage_io_telemetry.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace ninfer {

// Privacy-preserving, zero-prompt workload telemetry sample recorded on request completion.
struct WorkloadRequestSample {
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t reused_prompt_tokens = 0;
    std::uint32_t output_tokens        = 0;
    std::uint32_t reasoning_tokens     = 0;
    std::uint32_t concurrent_active    = 1;
    double        ttft_ms              = 0.0;
    double        total_ms             = 0.0;
    bool          has_tools            = false;
    bool          produced_tool_calls  = false;
    bool          cancelled            = false;
    std::uint64_t spec_proposed_tokens = 0;
    std::uint64_t spec_accepted_tokens = 0;
};

struct WorkloadFingerprintSnapshot {
    std::uint64_t window_started_unix_s      = 0;
    std::uint64_t last_activity_unix_s       = 0;
    double        idle_seconds               = 0.0;

    std::uint64_t requests_total             = 0;
    std::uint64_t requests_ok                = 0;
    std::uint64_t requests_cancelled         = 0;
    std::uint64_t requests_context_overflow  = 0;
    std::uint64_t requests_rejected_other    = 0;
    std::uint64_t requests_failed            = 0;
    std::uint64_t requests_with_tools        = 0;
    std::uint64_t requests_produced_tools    = 0;
    std::uint64_t requests_with_reasoning    = 0;

    std::uint64_t total_prompt_tokens        = 0;
    std::uint64_t total_reused_prompt_tokens = 0;
    std::uint64_t total_output_tokens        = 0;

    // Concurrency at admission: [c1, c2_3, c4_6, c7_plus]
    std::array<std::uint64_t, 4> concurrency_hist{};
    // Prompt tokens: [<=2K, 2K..8K, 8K..24K, 24K..48K, >48K]
    std::array<std::uint64_t, 5> prompt_len_hist{};
    // Output tokens: [<=32, 33..128, 129..512, 513..2048, >2048]
    std::array<std::uint64_t, 5> output_len_hist{};
    // Prefix reuse ratio: [0%, 1..50%, 51..90%, >90%]
    std::array<std::uint64_t, 4> prefix_reuse_hist{};
    // TTFT ms: [<=100, 100..300, 300..1000, 1000..3000, 3000..10000, >10000]
    std::array<std::uint64_t, 6> ttft_ms_hist{};

    std::uint64_t spec_proposed_tokens_total = 0;
    std::uint64_t spec_accepted_tokens_total = 0;
};

struct WorkloadSignal {
    std::string code;
    std::string severity;            // "info" | "warning" | "actionable"
    std::string suggested_knob_class; // "A_hot_reload" | "B_idle_restart" | "C_hw_calibration"
    std::string summary;
};

void record_workload_request_admitted(std::uint32_t concurrent_active) noexcept;
void record_workload_request_completed(const WorkloadRequestSample& sample) noexcept;
void record_workload_request_rejected(bool context_overflow) noexcept;
void record_workload_request_failed() noexcept;

[[nodiscard]] double current_workload_idle_seconds(std::uint32_t active_requests) noexcept;
[[nodiscard]] WorkloadFingerprintSnapshot
snapshot_workload_fingerprint(std::uint32_t active_requests) noexcept;
void reset_workload_fingerprint() noexcept;

// Deterministic bottleneck signal classifier over anonymized traffic histograms + storage I/O.
[[nodiscard]] std::vector<WorkloadSignal>
classify_workload_signals(const WorkloadFingerprintSnapshot& fp,
                          const StorageIoTelemetry& storage,
                          const RuntimeKnobsSnapshot& knobs);

// Sub-millisecond foreground-request preemption latch for idle RSI trials.
// Real (non-probe) user requests call notify(); idle RSI sidecars long-poll wait_after().
class ForegroundPreemptLatch {
public:
    ForegroundPreemptLatch() = default;
    ForegroundPreemptLatch(const ForegroundPreemptLatch&) = delete;
    ForegroundPreemptLatch& operator=(const ForegroundPreemptLatch&) = delete;

    // Atomically increments the foreground request sequence and wakes all waiters.
    std::uint64_t notify() noexcept;

    // Marks the latch stopping and wakes all waiters immediately (called on server stop).
    void stop() noexcept;

    // Current monotonic foreground request sequence number.
    [[nodiscard]] std::uint64_t seq() const noexcept {
        return seq_.load(std::memory_order_acquire);
    }

    // Blocks until seq() > since_seq, stop() is called, or timeout_ms elapses.
    // Returns true iff seq() > since_seq (a real foreground request arrived).
    bool wait_after(std::uint64_t since_seq, std::uint32_t timeout_ms,
                    std::uint64_t* observed_seq = nullptr) noexcept;

private:
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<std::uint64_t> seq_{0};
    bool stopping_ = false;
};

} // namespace ninfer
