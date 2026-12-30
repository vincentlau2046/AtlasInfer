#include "ninfer/workload_fingerprint.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>

namespace ninfer {
namespace {

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
}

std::uint64_t unix_now_s() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

std::atomic<std::uint64_t> g_window_started_unix_s{unix_now_s()};
std::atomic<std::uint64_t> g_last_activity_steady_ns{steady_now_ns()};
std::atomic<std::uint64_t> g_last_activity_unix_s{unix_now_s()};

std::atomic<std::uint64_t> g_requests_total{0};
std::atomic<std::uint64_t> g_requests_ok{0};
std::atomic<std::uint64_t> g_requests_cancelled{0};
std::atomic<std::uint64_t> g_requests_context_overflow{0};
std::atomic<std::uint64_t> g_requests_rejected_other{0};
std::atomic<std::uint64_t> g_requests_failed{0};
std::atomic<std::uint64_t> g_requests_with_tools{0};
std::atomic<std::uint64_t> g_requests_produced_tools{0};
std::atomic<std::uint64_t> g_requests_with_reasoning{0};

std::atomic<std::uint64_t> g_total_prompt_tokens{0};
std::atomic<std::uint64_t> g_total_reused_prompt_tokens{0};
std::atomic<std::uint64_t> g_total_output_tokens{0};

std::array<std::atomic<std::uint64_t>, 4> g_conc_hist{};
std::array<std::atomic<std::uint64_t>, 5> g_prompt_len_hist{};
std::array<std::atomic<std::uint64_t>, 5> g_output_len_hist{};
std::array<std::atomic<std::uint64_t>, 4> g_prefix_reuse_hist{};
std::array<std::atomic<std::uint64_t>, 6> g_ttft_ms_hist{};

std::atomic<std::uint64_t> g_spec_proposed_total{0};
std::atomic<std::uint64_t> g_spec_accepted_total{0};

void touch_activity() noexcept {
    g_last_activity_steady_ns.store(steady_now_ns(), std::memory_order_relaxed);
    g_last_activity_unix_s.store(unix_now_s(), std::memory_order_relaxed);
}

std::size_t conc_bucket(std::uint32_t c) noexcept {
    if (c <= 1U) { return 0; }
    if (c <= 3U) { return 1; }
    if (c <= 6U) { return 2; }
    return 3;
}

std::size_t prompt_len_bucket(std::uint32_t n) noexcept {
    if (n <= 2048U) { return 0; }
    if (n <= 8192U) { return 1; }
    if (n <= 24576U) { return 2; }
    if (n <= 49152U) { return 3; }
    return 4;
}

std::size_t output_len_bucket(std::uint32_t n) noexcept {
    if (n <= 32U) { return 0; }
    if (n <= 128U) { return 1; }
    if (n <= 512U) { return 2; }
    if (n <= 2048U) { return 3; }
    return 4;
}

std::size_t prefix_reuse_bucket(std::uint32_t prompt, std::uint32_t reused) noexcept {
    if (prompt == 0U || reused == 0U) { return 0; }
    const double ratio = static_cast<double>(std::min(reused, prompt)) / static_cast<double>(prompt);
    if (ratio <= 0.50) { return 1; }
    if (ratio <= 0.90) { return 2; }
    return 3;
}

std::size_t ttft_bucket(double ms) noexcept {
    if (ms <= 100.0) { return 0; }
    if (ms <= 300.0) { return 1; }
    if (ms <= 1000.0) { return 2; }
    if (ms <= 3000.0) { return 3; }
    if (ms <= 10000.0) { return 4; }
    return 5;
}

} // namespace

void record_workload_request_admitted(std::uint32_t concurrent_active) noexcept {
    touch_activity();
    g_conc_hist[conc_bucket(concurrent_active)].fetch_add(1, std::memory_order_relaxed);
}

void record_workload_request_completed(const WorkloadRequestSample& sample) noexcept {
    touch_activity();
    g_requests_total.fetch_add(1, std::memory_order_relaxed);
    if (sample.cancelled) {
        g_requests_cancelled.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_requests_ok.fetch_add(1, std::memory_order_relaxed);
    }
    if (sample.has_tools) { g_requests_with_tools.fetch_add(1, std::memory_order_relaxed); }
    if (sample.produced_tool_calls) {
        g_requests_produced_tools.fetch_add(1, std::memory_order_relaxed);
    }
    if (sample.reasoning_tokens > 0U) {
        g_requests_with_reasoning.fetch_add(1, std::memory_order_relaxed);
    }

    g_total_prompt_tokens.fetch_add(sample.prompt_tokens, std::memory_order_relaxed);
    g_total_reused_prompt_tokens.fetch_add(
        std::min(sample.reused_prompt_tokens, sample.prompt_tokens), std::memory_order_relaxed);
    g_total_output_tokens.fetch_add(sample.output_tokens, std::memory_order_relaxed);

    g_prompt_len_hist[prompt_len_bucket(sample.prompt_tokens)].fetch_add(
        1, std::memory_order_relaxed);
    g_output_len_hist[output_len_bucket(sample.output_tokens)].fetch_add(
        1, std::memory_order_relaxed);
    g_prefix_reuse_hist[prefix_reuse_bucket(sample.prompt_tokens, sample.reused_prompt_tokens)]
        .fetch_add(1, std::memory_order_relaxed);
    if (sample.ttft_ms >= 0.0) {
        g_ttft_ms_hist[ttft_bucket(sample.ttft_ms)].fetch_add(1, std::memory_order_relaxed);
    }
    if (sample.spec_proposed_tokens > 0ULL) {
        g_spec_proposed_total.fetch_add(sample.spec_proposed_tokens, std::memory_order_relaxed);
        g_spec_accepted_total.fetch_add(
            std::min(sample.spec_accepted_tokens, sample.spec_proposed_tokens),
            std::memory_order_relaxed);
    }
}

void record_workload_request_rejected(bool context_overflow) noexcept {
    touch_activity();
    g_requests_total.fetch_add(1, std::memory_order_relaxed);
    if (context_overflow) {
        g_requests_context_overflow.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_requests_rejected_other.fetch_add(1, std::memory_order_relaxed);
    }
}

void record_workload_request_failed() noexcept {
    touch_activity();
    g_requests_total.fetch_add(1, std::memory_order_relaxed);
    g_requests_failed.fetch_add(1, std::memory_order_relaxed);
}

double current_workload_idle_seconds(std::uint32_t active_requests) noexcept {
    if (active_requests > 0U) { return 0.0; }
    const std::uint64_t now  = steady_now_ns();
    const std::uint64_t last = g_last_activity_steady_ns.load(std::memory_order_relaxed);
    if (now <= last) { return 0.0; }
    return static_cast<double>(now - last) / 1e9;
}

WorkloadFingerprintSnapshot
snapshot_workload_fingerprint(std::uint32_t active_requests) noexcept {
    WorkloadFingerprintSnapshot s;
    s.window_started_unix_s      = g_window_started_unix_s.load(std::memory_order_relaxed);
    s.last_activity_unix_s       = g_last_activity_unix_s.load(std::memory_order_relaxed);
    s.idle_seconds               = current_workload_idle_seconds(active_requests);
    s.requests_total             = g_requests_total.load(std::memory_order_relaxed);
    s.requests_ok                = g_requests_ok.load(std::memory_order_relaxed);
    s.requests_cancelled         = g_requests_cancelled.load(std::memory_order_relaxed);
    s.requests_context_overflow  = g_requests_context_overflow.load(std::memory_order_relaxed);
    s.requests_rejected_other    = g_requests_rejected_other.load(std::memory_order_relaxed);
    s.requests_failed            = g_requests_failed.load(std::memory_order_relaxed);
    s.requests_with_tools        = g_requests_with_tools.load(std::memory_order_relaxed);
    s.requests_produced_tools    = g_requests_produced_tools.load(std::memory_order_relaxed);
    s.requests_with_reasoning    = g_requests_with_reasoning.load(std::memory_order_relaxed);
    s.total_prompt_tokens        = g_total_prompt_tokens.load(std::memory_order_relaxed);
    s.total_reused_prompt_tokens = g_total_reused_prompt_tokens.load(std::memory_order_relaxed);
    s.total_output_tokens        = g_total_output_tokens.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < s.concurrency_hist.size(); ++i) {
        s.concurrency_hist[i] = g_conc_hist[i].load(std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < s.prompt_len_hist.size(); ++i) {
        s.prompt_len_hist[i] = g_prompt_len_hist[i].load(std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < s.output_len_hist.size(); ++i) {
        s.output_len_hist[i] = g_output_len_hist[i].load(std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < s.prefix_reuse_hist.size(); ++i) {
        s.prefix_reuse_hist[i] = g_prefix_reuse_hist[i].load(std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < s.ttft_ms_hist.size(); ++i) {
        s.ttft_ms_hist[i] = g_ttft_ms_hist[i].load(std::memory_order_relaxed);
    }
    s.spec_proposed_tokens_total = g_spec_proposed_total.load(std::memory_order_relaxed);
    s.spec_accepted_tokens_total = g_spec_accepted_total.load(std::memory_order_relaxed);
    return s;
}

void reset_workload_fingerprint() noexcept {
    g_window_started_unix_s.store(unix_now_s(), std::memory_order_relaxed);
    touch_activity();
    g_requests_total.store(0, std::memory_order_relaxed);
    g_requests_ok.store(0, std::memory_order_relaxed);
    g_requests_cancelled.store(0, std::memory_order_relaxed);
    g_requests_context_overflow.store(0, std::memory_order_relaxed);
    g_requests_rejected_other.store(0, std::memory_order_relaxed);
    g_requests_failed.store(0, std::memory_order_relaxed);
    g_requests_with_tools.store(0, std::memory_order_relaxed);
    g_requests_produced_tools.store(0, std::memory_order_relaxed);
    g_requests_with_reasoning.store(0, std::memory_order_relaxed);
    g_total_prompt_tokens.store(0, std::memory_order_relaxed);
    g_total_reused_prompt_tokens.store(0, std::memory_order_relaxed);
    g_total_output_tokens.store(0, std::memory_order_relaxed);
    for (auto& b : g_conc_hist) { b.store(0, std::memory_order_relaxed); }
    for (auto& b : g_prompt_len_hist) { b.store(0, std::memory_order_relaxed); }
    for (auto& b : g_output_len_hist) { b.store(0, std::memory_order_relaxed); }
    for (auto& b : g_prefix_reuse_hist) { b.store(0, std::memory_order_relaxed); }
    for (auto& b : g_ttft_ms_hist) { b.store(0, std::memory_order_relaxed); }
    g_spec_proposed_total.store(0, std::memory_order_relaxed);
    g_spec_accepted_total.store(0, std::memory_order_relaxed);
}

std::vector<WorkloadSignal> classify_workload_signals(const WorkloadFingerprintSnapshot& fp,
                                                      const StorageIoTelemetry& storage,
                                                      const RuntimeKnobsSnapshot& knobs) {
    std::vector<WorkloadSignal> signals;
    const std::uint64_t completed = fp.requests_ok + fp.requests_cancelled;
    const std::uint64_t conc_sum =
        fp.concurrency_hist[0] + fp.concurrency_hist[1] + fp.concurrency_hist[2] +
        fp.concurrency_hist[3];

    if (conc_sum >= 10ULL && completed >= 10ULL) {
        const double c1_share =
            static_cast<double>(fp.concurrency_hist[0]) / static_cast<double>(conc_sum);
        const double tool_share =
            static_cast<double>(fp.requests_with_tools) / static_cast<double>(completed);
        if (c1_share >= 0.70 && tool_share >= 0.30 && !knobs.think_stitch_enabled) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Single-agent tool traffic dominates (C=1 %.0f%%, tools %.0f%%); "
                          "enabling think_stitch_enabled can cut multi-turn tool-gap TTFT.",
                          c1_share * 100.0, tool_share * 100.0);
            signals.push_back(
                {"single_agent_tool_heavy", "actionable", "A_hot_reload", std::string(buf)});
        }

        const double high_c_share =
            static_cast<double>(fp.concurrency_hist[2] + fp.concurrency_hist[3]) /
            static_cast<double>(conc_sum);
        const double slow_ttft_share =
            static_cast<double>(fp.ttft_ms_hist[4] + fp.ttft_ms_hist[5]) /
            static_cast<double>(completed);
        if (high_c_share >= 0.35 && slow_ttft_share >= 0.15) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "High-concurrency load (C>=4 %.0f%%) with %.0f%% TTFT >3s; "
                          "tune decode_rounds_per_prefill / short_lead_threshold / prefill_max_skip.",
                          high_c_share * 100.0, slow_ttft_share * 100.0);
            signals.push_back({"high_concurrency_ttft_pressure", "actionable", "A_hot_reload",
                               std::string(buf)});
        }
    }

    if (fp.requests_context_overflow > 0ULL ||
        (completed >= 10ULL &&
         static_cast<double>(fp.prompt_len_hist[4]) / static_cast<double>(completed) >= 0.15)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "Observed %llu context_length_exceeded rejections and %llu prompts >48K; "
                      "consider switching to longctx profile in next idle window.",
                      static_cast<unsigned long long>(fp.requests_context_overflow),
                      static_cast<unsigned long long>(fp.prompt_len_hist[4]));
        signals.push_back(
            {"context_overflow_pressure", "warning", "B_idle_restart", std::string(buf)});
    }

    if (storage.ple_read_p99_ms > 15.0 || storage.spill_ple_backoffs > 0ULL) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "Shared NVMe PLE contention detected (ple_p99=%.1f ms, backoffs=%llu); "
                      "idle NVMe write-cap / ple_backoff_pause_ms tuning recommended.",
                      storage.ple_read_p99_ms,
                      static_cast<unsigned long long>(storage.spill_ple_backoffs));
        signals.push_back(
            {"shared_nvme_ple_contention", "warning", "A_hot_reload", std::string(buf)});
    }

    if (storage.disk_cache_budget_bytes > 0ULL && storage.disk_cache_evictions >= 50ULL) {
        const double used_ratio = static_cast<double>(storage.disk_cache_used_bytes) /
                                  static_cast<double>(storage.disk_cache_budget_bytes);
        if (used_ratio >= 0.85) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Disk cache quota near saturation (%.0f%% used, %llu LRU evictions); "
                          "raising ATLASINFER_DISK_KV_GIB can preserve warm prefix hit rate.",
                          used_ratio * 100.0,
                          static_cast<unsigned long long>(storage.disk_cache_evictions));
            signals.push_back(
                {"disk_quota_thrashing", "info", "B_idle_restart", std::string(buf)});
        }
    }

    if (fp.spec_proposed_tokens_total >= 500ULL) {
        const double accept_rate = static_cast<double>(fp.spec_accepted_tokens_total) /
                                   static_cast<double>(fp.spec_proposed_tokens_total);
        if (accept_rate < 0.25 && knobs.draft_tokens_cap > 2U) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Low speculation accept rate (%.1f%% across %llu proposed tokens); "
                          "lowering draft_tokens_cap can reduce wasted verify compute.",
                          accept_rate * 100.0,
                          static_cast<unsigned long long>(fp.spec_proposed_tokens_total));
            signals.push_back(
                {"low_speculation_acceptance", "actionable", "A_hot_reload", std::string(buf)});
        }
    }

    return signals;
}

std::uint64_t ForegroundPreemptLatch::notify() noexcept {
    std::uint64_t next = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        next = seq_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
    }
    cv_.notify_all();
    return next;
}

void ForegroundPreemptLatch::stop() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
}

bool ForegroundPreemptLatch::wait_after(std::uint64_t since_seq, std::uint32_t timeout_ms,
                                        std::uint64_t* observed_seq) noexcept {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto pred = [this, since_seq]() noexcept {
        return stopping_ || seq_.load(std::memory_order_acquire) > since_seq;
    };
    if (!pred() && timeout_ms > 0U) {
        cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), pred);
    }
    const std::uint64_t cur = seq_.load(std::memory_order_acquire);
    if (observed_seq != nullptr) { *observed_seq = cur; }
    return cur > since_seq;
}

} // namespace ninfer
