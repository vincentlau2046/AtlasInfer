#include "ninfer/runtime_knobs.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>

namespace ninfer {
namespace {

std::mutex g_knobs_write_mutex;

std::atomic<bool>          g_initialized{false};
std::atomic<std::uint64_t> g_generation{1};

std::atomic<std::uint32_t> g_decode_rounds{32};
std::atomic<std::uint32_t> g_short_lead_threshold{512};
std::atomic<std::uint32_t> g_prefill_max_skip{8};
std::atomic<std::uint32_t> g_admission_batch{0};
std::atomic<bool>          g_think_stitch_enabled{false};
std::atomic<std::uint32_t> g_specstitch_min_tokens{256};
std::atomic<std::uint32_t> g_draft_tokens_cap{0};
std::atomic<std::uint32_t> g_tool_loop_guard{4};
std::atomic<std::uint64_t> g_disk_kv_write_mib_s{0};
std::atomic<double>        g_ple_backoff_pause_ms{25.0};
std::atomic<std::uint32_t> g_disk_redundant_tail_gap{1024};

RuntimeKnobsSnapshot g_baseline{};
RuntimeKnobBounds    g_bounds{};

void store_all_locked(const RuntimeKnobsSnapshot& s) noexcept {
    g_decode_rounds.store(s.decode_rounds_per_prefill, std::memory_order_release);
    g_short_lead_threshold.store(s.short_lead_threshold, std::memory_order_release);
    g_prefill_max_skip.store(s.prefill_max_skip, std::memory_order_release);
    g_admission_batch.store(s.admission_batch, std::memory_order_release);
    g_think_stitch_enabled.store(s.think_stitch_enabled, std::memory_order_release);
    g_specstitch_min_tokens.store(s.specstitch_min_tokens, std::memory_order_release);
    g_draft_tokens_cap.store(s.draft_tokens_cap, std::memory_order_release);
    g_tool_loop_guard.store(s.tool_loop_guard, std::memory_order_release);
    g_disk_kv_write_mib_s.store(s.disk_kv_write_mib_s, std::memory_order_release);
    g_ple_backoff_pause_ms.store(s.ple_backoff_pause_ms, std::memory_order_release);
    g_disk_redundant_tail_gap.store(s.disk_redundant_tail_gap, std::memory_order_release);
}

} // namespace

void initialize_runtime_knobs(const RuntimeKnobsSnapshot& baseline,
                              const RuntimeKnobBounds& bounds) noexcept {
    std::lock_guard lock(g_knobs_write_mutex);
    g_bounds = bounds;
    RuntimeKnobsSnapshot clamped = baseline;
    clamped.decode_rounds_per_prefill =
        std::clamp(clamped.decode_rounds_per_prefill, bounds.decode_rounds_min,
                   bounds.decode_rounds_max);
    clamped.short_lead_threshold =
        std::clamp(clamped.short_lead_threshold, bounds.short_lead_min, bounds.short_lead_max);
    clamped.prefill_max_skip =
        std::clamp(clamped.prefill_max_skip, bounds.prefill_max_skip_min,
                   bounds.prefill_max_skip_max);
    clamped.admission_batch =
        std::clamp(clamped.admission_batch, bounds.admission_batch_min, bounds.admission_batch_max);
    if (!bounds.think_stitch_available) { clamped.think_stitch_enabled = false; }
    clamped.specstitch_min_tokens =
        std::clamp(clamped.specstitch_min_tokens, bounds.specstitch_min_lo,
                   bounds.specstitch_min_hi);
    clamped.draft_tokens_cap = std::min(clamped.draft_tokens_cap, bounds.draft_tokens_max);
    clamped.tool_loop_guard =
        std::clamp(clamped.tool_loop_guard, bounds.tool_loop_guard_min, bounds.tool_loop_guard_max);
    clamped.disk_kv_write_mib_s =
        std::clamp(clamped.disk_kv_write_mib_s, bounds.disk_write_mib_s_min,
                   bounds.disk_write_mib_s_max);
    if (!std::isfinite(clamped.ple_backoff_pause_ms)) { clamped.ple_backoff_pause_ms = 25.0; }
    clamped.ple_backoff_pause_ms =
        std::clamp(clamped.ple_backoff_pause_ms, bounds.ple_backoff_pause_min,
                   bounds.ple_backoff_pause_max);
    clamped.disk_redundant_tail_gap =
        std::clamp(clamped.disk_redundant_tail_gap, bounds.redundant_tail_gap_min,
                   bounds.redundant_tail_gap_max);
    clamped.generation = 1;
    g_baseline         = clamped;
    store_all_locked(clamped);
    g_generation.store(1, std::memory_order_release);
    g_initialized.store(true, std::memory_order_release);
}

RuntimeKnobsPatchResult apply_runtime_knobs_patch(const RuntimeKnobsPatch& patch) {
    std::lock_guard lock(g_knobs_write_mutex);
    RuntimeKnobsPatchResult res;
    const RuntimeKnobBounds b = g_bounds;

    auto fail = [&](std::string msg) -> RuntimeKnobsPatchResult {
        res.ok         = false;
        res.generation = g_generation.load(std::memory_order_acquire);
        res.error      = std::move(msg);
        return res;
    };

    // Phase 1: Validate every field transactionally before mutating any atomic.
    if (patch.decode_rounds_per_prefill) {
        const auto v = *patch.decode_rounds_per_prefill;
        if (v < b.decode_rounds_min || v > b.decode_rounds_max) {
            return fail("decode_rounds_per_prefill out of bounds [" +
                        std::to_string(b.decode_rounds_min) + ", " +
                        std::to_string(b.decode_rounds_max) + "]");
        }
    }
    if (patch.short_lead_threshold) {
        const auto v = *patch.short_lead_threshold;
        if (v < b.short_lead_min || v > b.short_lead_max) {
            return fail("short_lead_threshold out of bounds [" +
                        std::to_string(b.short_lead_min) + ", " +
                        std::to_string(b.short_lead_max) + "]");
        }
    }
    if (patch.prefill_max_skip) {
        const auto v = *patch.prefill_max_skip;
        if (v < b.prefill_max_skip_min || v > b.prefill_max_skip_max) {
            return fail("prefill_max_skip out of bounds [" +
                        std::to_string(b.prefill_max_skip_min) + ", " +
                        std::to_string(b.prefill_max_skip_max) + "]");
        }
    }
    if (patch.admission_batch) {
        const auto v = *patch.admission_batch;
        if (v < b.admission_batch_min || v > b.admission_batch_max) {
            return fail("admission_batch out of bounds [" +
                        std::to_string(b.admission_batch_min) + ", " +
                        std::to_string(b.admission_batch_max) + "]");
        }
    }
    if (patch.think_stitch_enabled && *patch.think_stitch_enabled && !b.think_stitch_available) {
        return fail("think_stitch_enabled cannot be enabled because prefix reuse is disabled");
    }
    if (patch.specstitch_min_tokens) {
        const auto v = *patch.specstitch_min_tokens;
        if (v < b.specstitch_min_lo || v > b.specstitch_min_hi) {
            return fail("specstitch_min_tokens out of bounds [" +
                        std::to_string(b.specstitch_min_lo) + ", " +
                        std::to_string(b.specstitch_min_hi) + "]");
        }
    }
    if (patch.draft_tokens_cap) {
        const auto v = *patch.draft_tokens_cap;
        if (v > b.draft_tokens_max) {
            return fail("draft_tokens_cap exceeds startup captured draft limit (" +
                        std::to_string(b.draft_tokens_max) + ")");
        }
    }
    if (patch.tool_loop_guard) {
        const auto v = *patch.tool_loop_guard;
        if (v < b.tool_loop_guard_min || v > b.tool_loop_guard_max) {
            return fail("tool_loop_guard out of bounds [" +
                        std::to_string(b.tool_loop_guard_min) + ", " +
                        std::to_string(b.tool_loop_guard_max) + "]");
        }
    }
    if (patch.disk_kv_write_mib_s) {
        const auto v = *patch.disk_kv_write_mib_s;
        if (v < b.disk_write_mib_s_min || v > b.disk_write_mib_s_max) {
            return fail("disk_kv_write_mib_s out of bounds [" +
                        std::to_string(b.disk_write_mib_s_min) + ", " +
                        std::to_string(b.disk_write_mib_s_max) + "]");
        }
    }
    if (patch.ple_backoff_pause_ms) {
        const double v = *patch.ple_backoff_pause_ms;
        if (!std::isfinite(v) || v < b.ple_backoff_pause_min || v > b.ple_backoff_pause_max) {
            return fail("ple_backoff_pause_ms out of bounds [" +
                        std::to_string(b.ple_backoff_pause_min) + ", " +
                        std::to_string(b.ple_backoff_pause_max) + "]");
        }
    }
    if (patch.disk_redundant_tail_gap) {
        const auto v = *patch.disk_redundant_tail_gap;
        if (v < b.redundant_tail_gap_min || v > b.redundant_tail_gap_max) {
            return fail("disk_redundant_tail_gap out of bounds [" +
                        std::to_string(b.redundant_tail_gap_min) + ", " +
                        std::to_string(b.redundant_tail_gap_max) + "]");
        }
    }

    // Phase 2: Commit validated changes atomically.
    if (patch.decode_rounds_per_prefill) {
        g_decode_rounds.store(*patch.decode_rounds_per_prefill, std::memory_order_release);
        res.applied_keys.emplace_back("decode_rounds_per_prefill");
    }
    if (patch.short_lead_threshold) {
        g_short_lead_threshold.store(*patch.short_lead_threshold, std::memory_order_release);
        res.applied_keys.emplace_back("short_lead_threshold");
    }
    if (patch.prefill_max_skip) {
        g_prefill_max_skip.store(*patch.prefill_max_skip, std::memory_order_release);
        res.applied_keys.emplace_back("prefill_max_skip");
    }
    if (patch.admission_batch) {
        g_admission_batch.store(*patch.admission_batch, std::memory_order_release);
        res.applied_keys.emplace_back("admission_batch");
    }
    if (patch.think_stitch_enabled) {
        g_think_stitch_enabled.store(*patch.think_stitch_enabled, std::memory_order_release);
        res.applied_keys.emplace_back("think_stitch_enabled");
    }
    if (patch.specstitch_min_tokens) {
        g_specstitch_min_tokens.store(*patch.specstitch_min_tokens, std::memory_order_release);
        res.applied_keys.emplace_back("specstitch_min_tokens");
    }
    if (patch.draft_tokens_cap) {
        g_draft_tokens_cap.store(*patch.draft_tokens_cap, std::memory_order_release);
        res.applied_keys.emplace_back("draft_tokens_cap");
    }
    if (patch.tool_loop_guard) {
        g_tool_loop_guard.store(*patch.tool_loop_guard, std::memory_order_release);
        res.applied_keys.emplace_back("tool_loop_guard");
    }
    if (patch.disk_kv_write_mib_s) {
        g_disk_kv_write_mib_s.store(*patch.disk_kv_write_mib_s, std::memory_order_release);
        res.applied_keys.emplace_back("disk_kv_write_mib_s");
    }
    if (patch.ple_backoff_pause_ms) {
        g_ple_backoff_pause_ms.store(*patch.ple_backoff_pause_ms, std::memory_order_release);
        res.applied_keys.emplace_back("ple_backoff_pause_ms");
    }
    if (patch.disk_redundant_tail_gap) {
        g_disk_redundant_tail_gap.store(*patch.disk_redundant_tail_gap, std::memory_order_release);
        res.applied_keys.emplace_back("disk_redundant_tail_gap");
    }

    g_initialized.store(true, std::memory_order_release);
    res.ok         = true;
    res.generation = res.applied_keys.empty()
                         ? g_generation.load(std::memory_order_acquire)
                         : (g_generation.fetch_add(1, std::memory_order_acq_rel) + 1);
    return res;
}

RuntimeKnobsSnapshot reset_runtime_knobs_to_baseline() noexcept {
    std::lock_guard lock(g_knobs_write_mutex);
    store_all_locked(g_baseline);
    const std::uint64_t gen = g_generation.fetch_add(1, std::memory_order_acq_rel) + 1;
    RuntimeKnobsSnapshot out = g_baseline;
    out.generation           = gen;
    return out;
}

RuntimeKnobsSnapshot snapshot_runtime_knobs() noexcept {
    RuntimeKnobsSnapshot s;
    s.generation                = g_generation.load(std::memory_order_acquire);
    s.decode_rounds_per_prefill = g_decode_rounds.load(std::memory_order_relaxed);
    s.short_lead_threshold      = g_short_lead_threshold.load(std::memory_order_relaxed);
    s.prefill_max_skip          = g_prefill_max_skip.load(std::memory_order_relaxed);
    s.admission_batch           = g_admission_batch.load(std::memory_order_relaxed);
    s.think_stitch_enabled      = g_think_stitch_enabled.load(std::memory_order_relaxed);
    s.specstitch_min_tokens     = g_specstitch_min_tokens.load(std::memory_order_relaxed);
    s.draft_tokens_cap          = g_draft_tokens_cap.load(std::memory_order_relaxed);
    s.tool_loop_guard           = g_tool_loop_guard.load(std::memory_order_relaxed);
    s.disk_kv_write_mib_s       = g_disk_kv_write_mib_s.load(std::memory_order_relaxed);
    s.ple_backoff_pause_ms      = g_ple_backoff_pause_ms.load(std::memory_order_relaxed);
    s.disk_redundant_tail_gap   = g_disk_redundant_tail_gap.load(std::memory_order_relaxed);
    return s;
}

RuntimeKnobsSnapshot baseline_runtime_knobs() noexcept {
    std::lock_guard lock(g_knobs_write_mutex);
    return g_baseline;
}

RuntimeKnobBounds runtime_knob_bounds() noexcept {
    std::lock_guard lock(g_knobs_write_mutex);
    return g_bounds;
}

std::uint64_t runtime_knobs_generation() noexcept {
    return g_generation.load(std::memory_order_acquire);
}

bool runtime_knobs_initialized() noexcept {
    return g_initialized.load(std::memory_order_acquire);
}

std::vector<std::string> runtime_knobs_overridden_keys() {
    const RuntimeKnobsSnapshot cur  = snapshot_runtime_knobs();
    const RuntimeKnobsSnapshot base = baseline_runtime_knobs();
    std::vector<std::string> keys;
    if (cur.decode_rounds_per_prefill != base.decode_rounds_per_prefill) {
        keys.emplace_back("decode_rounds_per_prefill");
    }
    if (cur.short_lead_threshold != base.short_lead_threshold) {
        keys.emplace_back("short_lead_threshold");
    }
    if (cur.prefill_max_skip != base.prefill_max_skip) { keys.emplace_back("prefill_max_skip"); }
    if (cur.admission_batch != base.admission_batch) { keys.emplace_back("admission_batch"); }
    if (cur.think_stitch_enabled != base.think_stitch_enabled) {
        keys.emplace_back("think_stitch_enabled");
    }
    if (cur.specstitch_min_tokens != base.specstitch_min_tokens) {
        keys.emplace_back("specstitch_min_tokens");
    }
    if (cur.draft_tokens_cap != base.draft_tokens_cap) { keys.emplace_back("draft_tokens_cap"); }
    if (cur.tool_loop_guard != base.tool_loop_guard) { keys.emplace_back("tool_loop_guard"); }
    if (cur.disk_kv_write_mib_s != base.disk_kv_write_mib_s) {
        keys.emplace_back("disk_kv_write_mib_s");
    }
    if (std::abs(cur.ple_backoff_pause_ms - base.ple_backoff_pause_ms) > 1e-6) {
        keys.emplace_back("ple_backoff_pause_ms");
    }
    if (cur.disk_redundant_tail_gap != base.disk_redundant_tail_gap) {
        keys.emplace_back("disk_redundant_tail_gap");
    }
    return keys;
}

std::uint32_t runtime_knob_decode_rounds_per_prefill(std::uint32_t fallback) noexcept {
    return g_initialized.load(std::memory_order_acquire)
               ? g_decode_rounds.load(std::memory_order_relaxed)
               : fallback;
}

std::uint32_t runtime_knob_short_lead_threshold() noexcept {
    return g_short_lead_threshold.load(std::memory_order_relaxed);
}

std::uint32_t runtime_knob_prefill_max_skip() noexcept {
    return g_prefill_max_skip.load(std::memory_order_relaxed);
}

std::uint32_t runtime_knob_admission_batch(std::uint32_t fallback) noexcept {
    return g_initialized.load(std::memory_order_acquire)
               ? g_admission_batch.load(std::memory_order_relaxed)
               : fallback;
}

bool runtime_knob_think_stitch_enabled(bool fallback) noexcept {
    return g_initialized.load(std::memory_order_acquire)
               ? g_think_stitch_enabled.load(std::memory_order_relaxed)
               : fallback;
}

std::uint32_t runtime_knob_specstitch_min_tokens(std::uint32_t fallback) noexcept {
    return g_initialized.load(std::memory_order_acquire)
               ? g_specstitch_min_tokens.load(std::memory_order_relaxed)
               : fallback;
}

std::uint32_t runtime_knob_draft_tokens_cap(std::uint32_t max_captured) noexcept {
    if (!g_initialized.load(std::memory_order_acquire)) { return max_captured; }
    return std::min(g_draft_tokens_cap.load(std::memory_order_relaxed), max_captured);
}

std::uint32_t runtime_knob_tool_loop_guard(std::uint32_t fallback) noexcept {
    return g_initialized.load(std::memory_order_acquire)
               ? g_tool_loop_guard.load(std::memory_order_relaxed)
               : fallback;
}

std::uint64_t runtime_knob_disk_kv_write_mib_s(std::uint64_t fallback) noexcept {
    return g_initialized.load(std::memory_order_acquire)
               ? g_disk_kv_write_mib_s.load(std::memory_order_relaxed)
               : fallback;
}

double runtime_knob_ple_backoff_pause_ms() noexcept {
    return g_ple_backoff_pause_ms.load(std::memory_order_relaxed);
}

std::uint32_t runtime_knob_disk_redundant_tail_gap() noexcept {
    return g_disk_redundant_tail_gap.load(std::memory_order_relaxed);
}

} // namespace ninfer
