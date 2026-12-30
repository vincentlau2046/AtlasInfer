#pragma once

#include "ninfer/runtime_knobs.h"
#include "serve/load_report.h"
#include "serve/model_registry.h"
#include "serve/serve_metrics.h"
#include "serve/serve_options.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::serve {

// Monotonic metrics window counter incremented by POST /admin/metrics/reset (for RSI trials).
[[nodiscard]] std::uint64_t current_atlas_metrics_window_id() noexcept;
[[nodiscard]] std::uint64_t reset_atlas_metrics_window() noexcept;

// Maps ModelState to AtlasInfer residency state string ("L0_ACTIVE" | "L1_SLEEP" | "L2_UNLOADED" | "LOADING").
[[nodiscard]] std::string atlas_residency_state_name(std::optional<ModelState> state) noexcept;

// Flat JSON status snapshot for GET /v1/status (on both :8081 admin and read-only :8080 data).
[[nodiscard]] nlohmann::json build_atlas_status_json(
    const ServeOptions& options,
    const std::string& model_id,
    std::optional<ModelState> model_state,
    const LoadCapacity* capacity,
    const LoadSample* sample,
    std::span<const ninfer::GpuReading> gpus,
    std::optional<std::uint32_t> foreground_active_requests = std::nullopt,
    std::uint64_t foreground_request_seq                    = 0);

// Redacted config + machine-readable RSI Tier-1 tunables map for GET /debug/config.
[[nodiscard]] nlohmann::json build_atlas_debug_config_json(
    const ServeOptions& options, std::string_view model_id = {});

// Redacted memory breakdown (VRAM slab + smaps_rollup + Cgroup v2 + host weight shadow) for GET /debug/memory.
[[nodiscard]] nlohmann::json build_atlas_debug_memory_json(
    const LoadCapacity* capacity,
    std::span<const ninfer::GpuReading> gpus);

// Redacted active/queued slot summary for GET /debug/slots (never emits prompt or token text).
[[nodiscard]] nlohmann::json build_atlas_debug_slots_json(
    const ServeOptions& options,
    const LoadCapacity* capacity,
    const LoadSample* sample);

// Redacted 3-tier prefix cache structural summary for GET /debug/cache (never emits prompt or token text).
[[nodiscard]] nlohmann::json build_atlas_debug_cache_json(
    const LoadCapacity* capacity,
    const LoadSample* sample);

// Redacted lightweight profiling window summary for POST /debug/profile (gated by --enable-debug-endpoints=on).
[[nodiscard]] nlohmann::json build_atlas_debug_profile_json(
    const LoadCapacity* capacity,
    const LoadSample* sample,
    std::span<const ninfer::GpuReading> gpus);

// Appends AtlasInfer Prometheus metrics (model state, VRAM slab, host/cgroup memory, swap delta, window id).
void append_atlas_prometheus_metrics(
    std::string& out,
    std::optional<ModelState> model_state,
    const LoadCapacity* capacity,
    const LoadSample* sample,
    std::span<const ninfer::GpuReading> gpus);

// Logs the startup feature switch truth table once when the HTTP server initializes.
void log_atlas_startup_truth_table(const ServeOptions& options,
                                   const std::shared_ptr<spdlog::logger>& logger);

// Initializes lock-free Class A hot-reloadable runtime knobs from startup ServeOptions.
void initialize_atlas_runtime_knobs(const ServeOptions& options) noexcept;

// Serializes active/baseline Class A hot knobs, bounds, generation, and overridden keys.
[[nodiscard]] nlohmann::json build_atlas_runtime_knobs_json(
    const ServeOptions& options, std::string_view model_id = {});

// Strictly parses JSON patch ({"changes": {...}} or flat {...}) and applies atomically.
[[nodiscard]] ninfer::RuntimeKnobsPatchResult apply_atlas_runtime_knobs_patch_json(
    const nlohmann::json& body);

// Builds anonymized, zero-prompt workload fingerprint + deterministic bottleneck signals.
[[nodiscard]] nlohmann::json build_atlas_workload_profile_json(
    const ServeOptions& options,
    std::string_view model_id,
    std::optional<ModelState> model_state,
    std::uint32_t active_requests,
    std::optional<std::uint32_t> foreground_active_requests = std::nullopt,
    std::uint64_t foreground_request_seq                    = 0);

} // namespace ninfer::serve
