#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer {

// Class A zero-restart hot-reloadable runtime hyperparameters.
// Every knob here is read atomically on the live scheduler/speculation/storage hot path
// without reallocating VRAM KV pools or recapturing CUDA graphs.
struct RuntimeKnobsSnapshot {
    std::uint64_t generation                = 1;
    std::uint32_t decode_rounds_per_prefill = 32;
    std::uint32_t short_lead_threshold      = 512;
    std::uint32_t prefill_max_skip          = 8;
    std::uint32_t admission_batch           = 0;
    bool          think_stitch_enabled      = false;
    std::uint32_t specstitch_min_tokens     = 256;
    std::uint32_t draft_tokens_cap          = 0;
    std::uint32_t tool_loop_guard           = 4;
    std::uint64_t disk_kv_write_mib_s       = 0;
    double        ple_backoff_pause_ms      = 25.0;
    std::uint32_t disk_redundant_tail_gap   = 1024;
};

struct RuntimeKnobBounds {
    std::uint32_t decode_rounds_min       = 1;
    std::uint32_t decode_rounds_max       = 4096;
    std::uint32_t short_lead_min          = 64;
    std::uint32_t short_lead_max          = 4096;
    std::uint32_t prefill_max_skip_min    = 1;
    std::uint32_t prefill_max_skip_max    = 64;
    std::uint32_t admission_batch_min     = 0;
    std::uint32_t admission_batch_max     = 64;
    bool          think_stitch_available  = true;
    std::uint32_t specstitch_min_lo       = 16;
    std::uint32_t specstitch_min_hi       = 4096;
    std::uint32_t draft_tokens_max        = 0; // fixed at startup to max pre-captured drafts
    std::uint32_t tool_loop_guard_min     = 0;
    std::uint32_t tool_loop_guard_max     = 32;
    std::uint64_t disk_write_mib_s_min    = 0;
    std::uint64_t disk_write_mib_s_max    = 2048;
    double        ple_backoff_pause_min   = 5.0;
    double        ple_backoff_pause_max   = 200.0;
    std::uint32_t redundant_tail_gap_min  = 0;
    std::uint32_t redundant_tail_gap_max  = 8192;
};

struct RuntimeKnobsPatch {
    std::optional<std::uint32_t> decode_rounds_per_prefill;
    std::optional<std::uint32_t> short_lead_threshold;
    std::optional<std::uint32_t> prefill_max_skip;
    std::optional<std::uint32_t> admission_batch;
    std::optional<bool>          think_stitch_enabled;
    std::optional<std::uint32_t> specstitch_min_tokens;
    std::optional<std::uint32_t> draft_tokens_cap;
    std::optional<std::uint32_t> tool_loop_guard;
    std::optional<std::uint64_t> disk_kv_write_mib_s;
    std::optional<double>        ple_backoff_pause_ms;
    std::optional<std::uint32_t> disk_redundant_tail_gap;
};

struct RuntimeKnobsPatchResult {
    bool                     ok         = false;
    std::uint64_t            generation = 0;
    std::string              error;
    std::vector<std::string> applied_keys;
};

// Initializes both baseline and active hot knobs once at engine/server startup.
void initialize_runtime_knobs(const RuntimeKnobsSnapshot& baseline,
                              const RuntimeKnobBounds& bounds) noexcept;

// Transactional validation + atomic application of a Class A patch (all-or-nothing).
[[nodiscard]] RuntimeKnobsPatchResult apply_runtime_knobs_patch(const RuntimeKnobsPatch& patch);

// Atomically restores all Class A knobs to startup baseline and bumps generation.
[[nodiscard]] RuntimeKnobsSnapshot reset_runtime_knobs_to_baseline() noexcept;

[[nodiscard]] RuntimeKnobsSnapshot snapshot_runtime_knobs() noexcept;
[[nodiscard]] RuntimeKnobsSnapshot baseline_runtime_knobs() noexcept;
[[nodiscard]] RuntimeKnobBounds    runtime_knob_bounds() noexcept;
[[nodiscard]] std::uint64_t        runtime_knobs_generation() noexcept;
[[nodiscard]] bool                 runtime_knobs_initialized() noexcept;

// Returns keys whose active values currently differ from startup baseline.
[[nodiscard]] std::vector<std::string> runtime_knobs_overridden_keys();

// Ultra-fast single-atomic hot-path readers (safe before initialize_runtime_knobs).
[[nodiscard]] std::uint32_t runtime_knob_decode_rounds_per_prefill(std::uint32_t fallback) noexcept;
[[nodiscard]] std::uint32_t runtime_knob_short_lead_threshold() noexcept;
[[nodiscard]] std::uint32_t runtime_knob_prefill_max_skip() noexcept;
[[nodiscard]] std::uint32_t runtime_knob_admission_batch(std::uint32_t fallback) noexcept;
[[nodiscard]] bool          runtime_knob_think_stitch_enabled(bool fallback) noexcept;
[[nodiscard]] std::uint32_t runtime_knob_specstitch_min_tokens(std::uint32_t fallback) noexcept;
[[nodiscard]] std::uint32_t runtime_knob_draft_tokens_cap(std::uint32_t max_captured) noexcept;
[[nodiscard]] std::uint32_t runtime_knob_tool_loop_guard(std::uint32_t fallback) noexcept;
[[nodiscard]] std::uint64_t runtime_knob_disk_kv_write_mib_s(std::uint64_t fallback) noexcept;
[[nodiscard]] double        runtime_knob_ple_backoff_pause_ms() noexcept;
[[nodiscard]] std::uint32_t runtime_knob_disk_redundant_tail_gap() noexcept;

} // namespace ninfer
