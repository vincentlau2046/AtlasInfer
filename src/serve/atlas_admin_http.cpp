#include "serve/atlas_admin_http.h"

#include "artifact/host_weight_evictor.h"
#include "ninfer/host_memory_policy.h"
#include "ninfer/kv_policy.h"
#include "ninfer/runtime_knobs.h"
#include "ninfer/storage_io_telemetry.h"
#include "ninfer/think_stitch_policy.h"
#include "ninfer/workload_fingerprint.h"
#include "serve/tool_loop_guard.h"
#include "ninfer/tier_planner_policy.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace ninfer::serve {
namespace {

std::atomic<std::uint64_t> g_metrics_window_id{1};

double bytes_to_mib(std::uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

std::string kv_dtype_str(ninfer::KvCacheStorage kv) {
    switch (kv) {
    case ninfer::KvCacheStorage::BFloat16: return "bf16";
    case ninfer::KvCacheStorage::Int8Group64: return "int8";
    case ninfer::KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case ninfer::KvCacheStorage::Float16: return "fp16";
    case ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return "rk8v4";
    case ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value: return "rk4v4";
    case ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueE8: return "rk4v4-e8";
    case ninfer::KvCacheStorage::RotatedE8RootKeyInt4Value: return "rk2v4-e8";
    case ninfer::KvCacheStorage::Nvfp4Group16: return "nvfp4";
    case ninfer::KvCacheStorage::Fp8KeyNvfp4Value: return "k8v4";
    case ninfer::KvCacheStorage::Bf16Packed: return "bf16p";
    case ninfer::KvCacheStorage::Mxfp8: return "mxfp8";
    }
    return "unknown";
}

void append_prom_gauge(std::string& out, const char* name, const char* help, double value) {
    char line[512];
    const double finite = std::isfinite(value) ? value : 0.0;
    std::snprintf(line, sizeof(line), "# HELP %s %s\n# TYPE %s gauge\n%s %.17g\n",
                  name, help, name, name, finite);
    out += line;
}

void append_prom_labeled_header(std::string& out, const char* name, const char* help) {
    out.append("# HELP ").append(name).append(" ").append(help).append("\n");
    out.append("# TYPE ").append(name).append(" gauge\n");
}

void append_prom_labeled_u64(std::string& out, const char* name, const char* key,
                             const char* val, std::uint64_t metric) {
    char line[256];
    std::snprintf(line, sizeof(line), "%s{%s=\"%s\"} %llu\n",
                  name, key, val, static_cast<unsigned long long>(metric));
    out += line;
}

std::string infer_atlas_model_family(std::string_view model_id,
                                     ninfer::KvCacheStorage kv) {
    std::string lower(model_id);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("muse") != std::string::npos || kv == ninfer::KvCacheStorage::Int8Group64 ||
        kv == ninfer::KvCacheStorage::Fp8KeyNvfp4Value) {
        return "muse_glimmer";
    }
    if (lower.find("qwen4") != std::string::npos ||
        kv == ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64) {
        return "qwen4_exp";
    }
    return "generic";
}

nlohmann::json allowed_kv_dtypes_for_family(std::string_view family) {
    if (family == "muse_glimmer") {
        return nlohmann::json::array({"int8", "k8v4", "bf16", "nvfp4"});
    }
    if (family == "qwen4_exp") {
        return nlohmann::json::array({"rk8v4", "nvfp4", "rk4v4", "fp8", "bf16"});
    }
    return nlohmann::json::array({"int8", "k8v4", "rk8v4", "nvfp4", "rk4v4", "fp8", "bf16"});
}

int model_state_code(std::optional<ModelState> state) noexcept {
    if (!state) { return 0; }
    switch (*state) {
    case ModelState::Loaded: return 1;
    case ModelState::Sleeping: return 2;
    case ModelState::Unloaded: return 3;
    case ModelState::Loading: return 0;
    }
    return 0;
}

} // namespace

std::uint64_t current_atlas_metrics_window_id() noexcept {
    return g_metrics_window_id.load(std::memory_order_relaxed);
}

std::uint64_t reset_atlas_metrics_window() noexcept {
    ninfer::reset_storage_io_telemetry();
    return g_metrics_window_id.fetch_add(1, std::memory_order_acq_rel) + 1;
}

std::string atlas_residency_state_name(std::optional<ModelState> state) noexcept {
    if (!state) { return "LOADING"; }
    switch (*state) {
    case ModelState::Loaded: return "L0_ACTIVE";
    case ModelState::Sleeping: return "L1_SLEEP";
    case ModelState::Unloaded: return "L2_UNLOADED";
    case ModelState::Loading: return "LOADING";
    }
    return "LOADING";
}

nlohmann::json build_atlas_status_json(
    const ServeOptions& options,
    const std::string& model_id,
    std::optional<ModelState> model_state,
    const LoadCapacity* capacity,
    const LoadSample* sample,
    std::span<const ninfer::GpuReading> gpus,
    std::optional<std::uint32_t> foreground_active_requests,
    std::uint64_t foreground_request_seq) {
    const auto host_acc    = ninfer::snapshot_host_residency_accounting();
    const auto cg          = ninfer::artifact::read_cgroup_v2_memory();
    const auto storage_tel = ninfer::snapshot_storage_io_telemetry();
    const auto stitch_tel  = ninfer::snapshot_specstitch_telemetry();
    const auto tier_tel    = ninfer::snapshot_tier_planner_telemetry();
    const std::uint64_t stitch_misses = stitch_tel.miss_prefix_mismatch_total +
                                        stitch_tel.miss_evicted_total +
                                        stitch_tel.miss_not_ready_total;
    const std::uint64_t stitch_lookups = stitch_tel.hits_total + stitch_misses;
    const double stitch_hit_rate =
        stitch_lookups > 0
            ? static_cast<double>(stitch_tel.hits_total) / static_cast<double>(stitch_lookups)
            : 0.0;

    const std::uint32_t kv_total = capacity ? capacity->kv_capacity_tokens : 0U;
    const std::uint32_t active   = sample ? sample->stats.running_requests : 0U;
    const std::uint32_t queued   = sample ? sample->stats.waiting_requests : 0U;
    const std::uint32_t cached_blocks = sample ? sample->stats.hybrid_cached_blocks : 0U;
    const std::uint32_t used_est = std::min<std::uint32_t>(kv_total, cached_blocks * 64U);
    const std::uint32_t kv_free  = kv_total > used_est ? (kv_total - used_est) : 0U;
    const double kv_util_pct =
        kv_total > 0 ? (100.0 * static_cast<double>(used_est) / static_cast<double>(kv_total)) : 0.0;

    double vram_used_mib = 0.0;
    bool gpu_p0_ok       = true;
    if (!gpus.empty()) {
        if (gpus[0].memory_used_bytes) {
            vram_used_mib = bytes_to_mib(*gpus[0].memory_used_bytes);
        }
        if (gpus[0].memory_clock_mhz) {
            gpu_p0_ok = (*gpus[0].memory_clock_mhz >= 10000);
        }
    }

    nlohmann::json j = {
        {"state", atlas_residency_state_name(model_state)},
        {"model_id", model_id},
        {"build_version", options.build_version},
        {"active_profile", options.atlas_profile},
        {"kv_dtype", kv_dtype_str(options.kv_cache)},
        {"kv_policy", std::string(ninfer::kv_policy_name(options.kv_policy))},
        {"kv_anchor_budget_pct", options.kv_anchor_budget_pct},
        {"tier_planner", std::string(ninfer::tier_planner_policy_name(options.tier_planner))},
        {"think_stitch", std::string(ninfer::think_stitch_policy_name(options.think_stitch))},
        {"host_weight_policy", std::string(ninfer::host_weight_policy_name(host_acc.policy))},
        {"max_concurrency", capacity ? capacity->max_concurrency : options.max_concurrency},
        {"max_context", capacity ? capacity->max_context : options.max_context},
        {"active_requests", active},
        {"queued_requests", queued},
        {"kv_pool_total_tokens", kv_total},
        {"kv_pool_free_tokens", kv_free},
        {"kv_pool_utilization_pct", kv_util_pct},
        {"prefill_stall_events", sample ? sample->stats.paced_prefill_steps : 0ULL},
        {"cache_thrash_evictions",
         sample ? (sample->stats.hybrid_evicted_blocks + sample->stats.hybrid_host_snapshot_evictions)
                : 0ULL},
        {"gpu_pstate_p0_ok", gpu_p0_ok},
        {"vram_used_mib", vram_used_mib},
        {"host_ple_mib", bytes_to_mib(host_acc.host_ple_bytes)},
        {"host_weight_shadow_mib", bytes_to_mib(host_acc.host_weight_shadow_bytes)},
        {"peak_host_weight_shadow_mib", bytes_to_mib(host_acc.peak_host_weight_shadow_bytes)},
        {"cgroup_active", cg.active},
        {"cgroup_limit_mib",
         (cg.active && cg.limit_bytes != UINT64_MAX) ? nlohmann::json(bytes_to_mib(cg.limit_bytes))
                                                     : nlohmann::json(nullptr)},
        {"cgroup_current_mib", bytes_to_mib(cg.current_bytes)},
        {"peak_cgroup_anon_mib", bytes_to_mib(host_acc.peak_cgroup_anon_bytes)},
        {"cgroup_file_mib", bytes_to_mib(cg.file_bytes)},
        {"swap_delta_mib", bytes_to_mib(host_acc.swap_delta_bytes)},
        {"host_cache_budget_mib", bytes_to_mib(storage_tel.host_cache_budget_bytes)},
        {"host_cache_advisory", std::string(storage_tel.host_cache_advisory)},
        {"sync_wait_lower_bound_mib", bytes_to_mib(storage_tel.sync_wait_lower_bound_bytes)},
        {"ple_read_batches", storage_tel.ple_read_batches},
        {"ple_decode_read_batches", storage_tel.ple_decode_read_batches},
        {"ple_read_p50_ms", storage_tel.ple_read_p50_ms},
        {"ple_read_p99_ms", storage_tel.ple_read_p99_ms},
        {"ple_read_max_ms", storage_tel.ple_read_max_ms},
        {"spill_sync_count", storage_tel.spill_sync_count},
        {"spill_sync_wait_ms_max", storage_tel.spill_sync_wait_ms_max},
        {"spill_async_count", storage_tel.spill_async_count},
        {"spill_read_yields", storage_tel.spill_read_yields},
        {"spill_ple_backoffs", storage_tel.spill_ple_backoffs},
        {"disk_cache_budget_mib", bytes_to_mib(storage_tel.disk_cache_budget_bytes)},
        {"disk_cache_used_mib", bytes_to_mib(storage_tel.disk_cache_used_bytes)},
        {"disk_cache_evictions", storage_tel.disk_cache_evictions},
        {"disk_spill_errors", storage_tel.disk_spill_errors},
        {"corrupt_disk_images_removed", storage_tel.corrupt_disk_images_removed},
        {"disk_write_backoff_active", storage_tel.disk_write_backoff_active},
        {"restore_read_count", storage_tel.restore_read_count},
        {"restore_read_ms_max", storage_tel.restore_read_ms_max},
        {"restore_write_overlaps", storage_tel.restore_write_overlaps},
        {"storage_io_status", std::string(storage_tel.storage_io_status)},
        {"storage_io_degraded", storage_tel.storage_io_degraded},
        {"specstitch",
         {
             {"queued", stitch_tel.queued_total},
             {"completed", stitch_tel.completed_total},
             {"preempted", stitch_tel.preempted_total},
             {"hits", stitch_tel.hits_total},
             {"miss_prefix_mismatch", stitch_tel.miss_prefix_mismatch_total},
             {"miss_evicted", stitch_tel.miss_evicted_total},
             {"miss_not_ready", stitch_tel.miss_not_ready_total},
             {"skipped_final_turn", stitch_tel.skipped_final_turn_total},
             {"hit_rate", stitch_hit_rate},
         }},
        {"tier_restore",
         {
             {"vram", tier_tel.restore_vram_total},
             {"ram", tier_tel.restore_ram_total},
             {"nvme", tier_tel.restore_nvme_total},
             {"recompute_avoided_tokens", tier_tel.recompute_avoided_tokens_total},
             {"collapse_protected", tier_tel.collapse_protected_total},
             {"rr_tail_evictions", tier_tel.rr_tail_evictions_total},
         }},
        {"tool_loop_guarded", ninfer::serve::snapshot_tool_loop_guarded_total()},
        {"runtime_knobs_generation", ninfer::runtime_knobs_generation()},
        {"runtime_knobs_overridden", ninfer::runtime_knobs_overridden_keys()},
        {"foreground_active_requests", foreground_active_requests.value_or(active)},
        {"foreground_request_seq", foreground_request_seq},
        {"idle_seconds",
         ninfer::current_workload_idle_seconds(foreground_active_requests.value_or(active))},
        {"metrics_window_id", current_atlas_metrics_window_id()},
    };
    return j;
}

nlohmann::json build_atlas_debug_config_json(const ServeOptions& options,
                                             std::string_view model_id) {
    const std::uint64_t host_cache_mib =
        options.context_cache.host_cache_budget_bytes
            ? static_cast<std::uint64_t>(*options.context_cache.host_cache_budget_bytes >> 20U)
            : 0ULL;
    const std::uint64_t disk_kv_gib =
        options.context_cache.disk_kv_path.empty()
            ? 0ULL
            : (options.context_cache.disk_kv_capacity_bytes != 0
                   ? (options.context_cache.disk_kv_capacity_bytes >> 30U)
                   : 64ULL);
    const std::string family = infer_atlas_model_family(model_id, options.kv_cache);

    return {
        {"build_version", options.build_version},
        {"build_toolchain", options.build_toolchain},
        {"model_id", std::string(model_id)},
        {"model_family", family},
        {"active_profile", options.atlas_profile},
        {"host", options.host},
        {"port", options.port},
        {"admin_host", options.admin_host.empty() ? options.host : options.admin_host},
        {"admin_port", options.admin_port != 0 ? options.admin_port : options.stats_port},
        {"enable_debug_endpoints", options.enable_debug_endpoints},
        {"api_key_configured", !options.api_key.empty()},
        {"admin_token_configured", !options.admin_token.empty()},
        {"tunables",
         {
             {"kv_dtype",
              {{"value", kv_dtype_str(options.kv_cache)},
               {"allowed", allowed_kv_dtypes_for_family(family)},
               {"requires_restart", true}}},
             {"kv_policy",
              {{"value", std::string(ninfer::kv_policy_name(options.kv_policy))},
               {"allowed", {"nvfp4-vanilla", "nvfp4-anchor-qsa"}},
               {"requires_restart", true}}},
             {"kv_anchor_budget_pct",
              {{"value", options.kv_anchor_budget_pct},
               {"min", 0},
               {"max", 25},
               {"requires_restart", true}}},
             {"tier_planner",
              {{"value", std::string(ninfer::tier_planner_policy_name(options.tier_planner))},
               {"allowed",
                {"lru-uniform", "rr-tail", "gds-flashstates", "gds-flashstates-true",
                 "gds-statetier", "quartet-prov-only", "quartet-reuse-only",
                 "quartet-cost-aware"}},
               {"requires_restart", true}}},
             {"think_stitch",
              {{"value", std::string(ninfer::think_stitch_policy_name(options.think_stitch))},
               {"allowed", {"off", "pre-anchor", "tool-gap-spec"}},
               {"requires_restart", true}}},
             {"max_concurrency",
              {{"value", options.max_concurrency},
               {"min", 1},
               {"max", 8},
               {"requires_restart", true}}},
             {"prefill_stall_budget_ms",
              {{"value", options.prefill_stall_budget_ms},
               {"min", 0},
               {"max", 500},
               {"requires_restart", true}}},
             {"host_cache_mib",
              {{"value", host_cache_mib},
               {"auto", options.context_cache.host_cache_auto},
               {"min", 0},
               {"max", 32768},
               {"requires_restart", true}}},
             {"host_weight_policy",
              {{"value", std::string(ninfer::host_weight_policy_name(options.host_weight_policy))},
               {"allowed", {"evict", "pagecache", "keep"}},
               {"requires_restart", true}}},
             {"max_context",
              {{"value", options.max_context},
               {"min", 4096},
               {"max", 524288},
               {"requires_restart", true}}},
             {"disk_kv_write_mib_s",
              {{"value", ninfer::runtime_knob_disk_kv_write_mib_s(
                             options.context_cache.disk_kv_write_mib_s)},
               {"min", 0},
               {"max", 2048},
               {"hot_reloadable", true},
               {"requires_restart", false}}},
             {"disk_kv_gib",
              {{"value", disk_kv_gib},
               {"min", 1},
               {"max", 512},
               {"requires_restart", true}}},
         }},
        {"runtime_knobs_endpoint", "/admin/runtime-knobs"},
        {"workload_profile_endpoint", "/v1/rsi/workload-profile"},
    };
}

nlohmann::json build_atlas_debug_memory_json(
    const LoadCapacity* capacity,
    std::span<const ninfer::GpuReading> gpus) {
    const auto host_acc = ninfer::snapshot_host_residency_accounting();
    const auto smaps    = ninfer::artifact::read_proc_smaps_rollup();
    const auto cg       = ninfer::artifact::read_cgroup_v2_memory();

    nlohmann::json gpu_arr = nlohmann::json::array();
    for (const auto& g : gpus) {
        gpu_arr.push_back({
            {"device", g.device},
            {"memory_used_bytes", g.memory_used_bytes.value_or(0ULL)},
            {"memory_total_bytes", g.memory_total_bytes.value_or(0ULL)},
            {"sm_clock_mhz", g.sm_clock_mhz.value_or(0U)},
            {"memory_clock_mhz", g.memory_clock_mhz.value_or(0U)},
            {"power_watts", g.power_watts.value_or(0.0)},
        });
    }

    return {
        {"policy", std::string(ninfer::host_weight_policy_name(host_acc.policy))},
        {"uploaded_device_weight_bytes", host_acc.uploaded_device_weight_bytes},
        {"evicted_file_cache_bytes", host_acc.evicted_file_cache_bytes},
        {"host_ple_bytes", host_acc.host_ple_bytes},
        {"host_weight_shadow_bytes", host_acc.host_weight_shadow_bytes},
        {"peak_host_weight_shadow_bytes", host_acc.peak_host_weight_shadow_bytes},
        {"load_ram_peak_delta_bytes", host_acc.load_ram_peak_delta_bytes},
        {"peak_cgroup_anon_bytes", host_acc.peak_cgroup_anon_bytes},
        {"swap_delta_bytes", host_acc.swap_delta_bytes},
        {"effective_ram_available_bytes", host_acc.effective_ram_available_bytes},
        {"smaps_rollup",
         {
             {"rss_bytes", smaps.rss_bytes},
             {"anon_bytes", smaps.anon_bytes},
             {"file_bytes", smaps.file_bytes},
             {"locked_bytes", smaps.locked_bytes},
             {"swap_bytes", smaps.swap_bytes},
         }},
        {"cgroup_v2",
         {
             {"active", cg.active},
             {"limit_bytes", cg.limit_bytes == UINT64_MAX ? nlohmann::json(nullptr)
                                                          : nlohmann::json(cg.limit_bytes)},
             {"current_bytes", cg.current_bytes},
             {"anon_bytes", cg.anon_bytes},
             {"file_bytes", cg.file_bytes},
             {"swap_current_bytes", cg.swap_current_bytes},
         }},
        {"kv_pool_capacity_tokens", capacity ? capacity->kv_capacity_tokens : 0U},
        {"gpus", gpu_arr},
    };
}

nlohmann::json build_atlas_debug_slots_json(
    const ServeOptions& options,
    const LoadCapacity* capacity,
    const LoadSample* sample) {
    return {
        {"max_concurrency", capacity ? capacity->max_concurrency : options.max_concurrency},
        {"max_pending_requests",
         capacity ? capacity->max_pending_requests : options.max_pending_requests},
        {"admitted_requests", sample ? sample->admitted_requests : 0ULL},
        {"peak_admitted_requests", sample ? sample->peak_admitted_requests : 0ULL},
        {"running_requests", sample ? sample->stats.running_requests : 0U},
        {"prefilling_requests", sample ? sample->stats.prefilling_requests : 0U},
        {"decode_ready_requests", sample ? sample->stats.decode_ready_requests : 0U},
        {"waiting_requests", sample ? sample->stats.waiting_requests : 0U},
        {"parked_requests", sample ? sample->stats.parked_requests : 0U},
        {"kv_pool_total_tokens", capacity ? capacity->kv_capacity_tokens : 0U},
        {"kv_pool_pages", capacity ? capacity->kv_capacity_pages : 0U},
    };
}

nlohmann::json build_atlas_debug_cache_json(
    const LoadCapacity* capacity,
    const LoadSample* sample) {
    return {
        {"device_state_slots", capacity ? capacity->device_state_slots : 0U},
        {"host_state_slots", capacity ? capacity->host_state_slots : 0U},
        {"host_kv_capacity_bytes", capacity ? capacity->host_kv_capacity_bytes : 0ULL},
        {"hybrid_cached_blocks", sample ? sample->stats.hybrid_cached_blocks : 0U},
        {"hybrid_evictable_blocks", sample ? sample->stats.hybrid_evictable_blocks : 0U},
        {"hybrid_tree_blocks", sample ? sample->stats.hybrid_tree_blocks : 0U},
        {"hybrid_snapshots", sample ? sample->stats.hybrid_snapshots : 0U},
        {"hybrid_host_capacity_bytes", sample ? sample->stats.hybrid_host_capacity_bytes : 0ULL},
        {"hybrid_host_used_bytes", sample ? sample->stats.hybrid_host_used_bytes : 0ULL},
        {"hybrid_snapshot_hits", sample ? sample->stats.hybrid_snapshot_hits : 0ULL},
        {"hybrid_reused_tokens", sample ? sample->stats.hybrid_reused_tokens : 0ULL},
        {"hybrid_evicted_blocks", sample ? sample->stats.hybrid_evicted_blocks : 0ULL},
        {"hybrid_host_snapshot_evictions",
         sample ? sample->stats.hybrid_host_snapshot_evictions : 0ULL},
        {"reused_prompt_tokens", sample ? sample->stats.reused_prompt_tokens : 0ULL},
    };
}

nlohmann::json build_atlas_debug_profile_json(
    const LoadCapacity* capacity,
    const LoadSample* sample,
    std::span<const ninfer::GpuReading> gpus) {
    return {
        {"window_id", current_atlas_metrics_window_id()},
        {"uptime_seconds", sample ? sample->uptime_seconds : 0.0},
        {"computed_prefill_tokens", sample ? sample->stats.computed_prefill_tokens : 0ULL},
        {"committed_decode_tokens", sample ? sample->stats.committed_decode_tokens : 0ULL},
        {"prefill_seconds_total", sample ? sample->stats.prefill_seconds_total : 0.0},
        {"decode_seconds_total", sample ? sample->stats.decode_seconds_total : 0.0},
        {"decode_rounds", sample ? sample->stats.decode_rounds : 0ULL},
        {"paced_prefill_steps", sample ? sample->stats.paced_prefill_steps : 0ULL},
        {"state_d2h_seconds", sample ? sample->stats.state_d2h_seconds : 0.0},
        {"state_h2d_seconds", sample ? sample->stats.state_h2d_seconds : 0.0},
        {"main_kv_d2h_seconds", sample ? sample->stats.main_kv_d2h_seconds : 0.0},
        {"main_kv_h2d_seconds", sample ? sample->stats.main_kv_h2d_seconds : 0.0},
        {"kv_capacity_tokens", capacity ? capacity->kv_capacity_tokens : 0U},
        {"gpu_count", gpus.size()},
    };
}

void append_atlas_prometheus_metrics(
    std::string& out,
    std::optional<ModelState> model_state,
    const LoadCapacity* capacity,
    const LoadSample* sample,
    std::span<const ninfer::GpuReading> gpus) {
    const auto host_acc = ninfer::snapshot_host_residency_accounting();
    const auto smaps    = ninfer::artifact::read_proc_smaps_rollup();
    const auto cg       = ninfer::artifact::read_cgroup_v2_memory();

    append_prom_gauge(out, "atlas_model_state",
                      "AtlasInfer residency state (0=loading, 1=L0_ACTIVE, 2=L1_SLEEP, 3=L2_UNLOADED).",
                      static_cast<double>(model_state_code(model_state)));
    append_prom_gauge(out, "atlas_metrics_window_id",
                      "Monotonic metrics window id incremented by POST /admin/metrics/reset.",
                      static_cast<double>(current_atlas_metrics_window_id()));

    append_prom_labeled_header(out, "atlas_host_ram_bytes",
                               "AtlasInfer process host RAM accounting in bytes.");
    append_prom_labeled_u64(out, "atlas_host_ram_bytes", "part", "ple", host_acc.host_ple_bytes);
    append_prom_labeled_u64(out, "atlas_host_ram_bytes", "part", "weight_shadow",
                            host_acc.host_weight_shadow_bytes);
    append_prom_labeled_u64(out, "atlas_host_ram_bytes", "part", "weight_shadow_peak",
                            host_acc.peak_host_weight_shadow_bytes);
    append_prom_labeled_u64(out, "atlas_host_ram_bytes", "part", "evicted_file_cache",
                            host_acc.evicted_file_cache_bytes);
    append_prom_labeled_u64(out, "atlas_host_ram_bytes", "part", "rss", smaps.rss_bytes);
    append_prom_labeled_u64(out, "atlas_host_ram_bytes", "part", "anon", smaps.anon_bytes);
    append_prom_labeled_u64(out, "atlas_host_ram_bytes", "part", "session_cache",
                            sample ? sample->stats.hybrid_host_used_bytes : 0ULL);

    append_prom_labeled_header(out, "atlas_cgroup_memory_bytes",
                               "Container Cgroup v2 memory accounting in bytes.");
    append_prom_labeled_u64(out, "atlas_cgroup_memory_bytes", "field", "limit",
                            cg.limit_bytes == UINT64_MAX ? 0ULL : cg.limit_bytes);
    append_prom_labeled_u64(out, "atlas_cgroup_memory_bytes", "field", "current", cg.current_bytes);
    append_prom_labeled_u64(out, "atlas_cgroup_memory_bytes", "field", "anon", cg.anon_bytes);
    append_prom_labeled_u64(out, "atlas_cgroup_memory_bytes", "field", "anon_peak",
                            host_acc.peak_cgroup_anon_bytes);
    append_prom_labeled_u64(out, "atlas_cgroup_memory_bytes", "field", "file", cg.file_bytes);
    append_prom_labeled_u64(out, "atlas_cgroup_memory_bytes", "field", "swap",
                            cg.swap_current_bytes);

    const auto anchor_tel = ninfer::snapshot_kv_anchor_telemetry();
    append_prom_gauge(out, "atlas_kv_anchor_pages_total",
                      "Total static INT8-group64 Anchor Key Overlay pages reserved across QSA layers.",
                      static_cast<double>(anchor_tel.anchor_pages_cap));
    append_prom_gauge(out, "atlas_kv_anchor_pages_used",
                      "Currently occupied INT8-group64 Anchor Key Overlay pages across QSA layers.",
                      static_cast<double>(anchor_tel.anchor_pages_used));
    append_prom_gauge(out, "atlas_kv_anchor_promotions_total",
                      "Total QSA-guided page promotions into the INT8-group64 Anchor Key Overlay.",
                      static_cast<double>(anchor_tel.promotions_total));
    append_prom_gauge(out, "atlas_kv_anchor_demotions_total",
                      "Total O(1) zero-copy page demotions from the INT8-group64 Anchor Key Overlay.",
                      static_cast<double>(anchor_tel.demotions_total));

    const auto tier_tel = ninfer::snapshot_tier_planner_telemetry();
    append_prom_labeled_header(out, "atlas_tier_restore_total",
                               "Total context-cache tier restores by source tier.");
    append_prom_labeled_u64(out, "atlas_tier_restore_total", "tier", "vram",
                            tier_tel.restore_vram_total);
    append_prom_labeled_u64(out, "atlas_tier_restore_total", "tier", "ram",
                            tier_tel.restore_ram_total);
    append_prom_labeled_u64(out, "atlas_tier_restore_total", "tier", "nvme",
                            tier_tel.restore_nvme_total);
    append_prom_gauge(out, "atlas_tier_recompute_avoided_tokens_total",
                      "Total prompt tokens whose prefill recomputation was avoided via tier restore.",
                      static_cast<double>(tier_tel.recompute_avoided_tokens_total));
    append_prom_gauge(out, "atlas_tier_collapse_protected_total",
                      "Total times Quartet tier planner avoided evicting a high-utility shared prefix.",
                      static_cast<double>(tier_tel.collapse_protected_total));
    append_prom_gauge(out, "atlas_tier_rr_tail_evictions_total",
                      "Total times RoundRobinTail policy evicted a larger unshared tail over LRU.",
                      static_cast<double>(tier_tel.rr_tail_evictions_total));

    const auto stitch_tel = ninfer::snapshot_specstitch_telemetry();
    append_prom_gauge(out, "atlas_specstitch_queued_total",
                      "Total Tool-Gap SpecStitch background stitching jobs queued.",
                      static_cast<double>(stitch_tel.queued_total));
    append_prom_gauge(out, "atlas_specstitch_completed_total",
                      "Total Tool-Gap SpecStitch jobs completed and published as CP_clean.",
                      static_cast<double>(stitch_tel.completed_total));
    append_prom_gauge(out, "atlas_specstitch_preempted_total",
                      "Total Tool-Gap SpecStitch jobs preempted by foreground request arrival.",
                      static_cast<double>(stitch_tel.preempted_total));
    append_prom_gauge(out, "atlas_specstitch_hits_total",
                      "Total multi-turn requests hitting a SpecStitch-prepared CP_clean state.",
                      static_cast<double>(stitch_tel.hits_total));
    out += "# HELP atlas_specstitch_miss_total Total follow-up requests matching a SpecStitch "
           "anchor that missed CP_clean, partitioned by reason.\n";
    out += "# TYPE atlas_specstitch_miss_total counter\n";
    out += "atlas_specstitch_miss_total{reason=\"prefix_mismatch\"} " +
           std::to_string(stitch_tel.miss_prefix_mismatch_total) + "\n";
    out += "atlas_specstitch_miss_total{reason=\"evicted\"} " +
           std::to_string(stitch_tel.miss_evicted_total) + "\n";
    out += "atlas_specstitch_miss_total{reason=\"not_ready\"} " +
           std::to_string(stitch_tel.miss_not_ready_total) + "\n";
    append_prom_gauge(out, "atlas_specstitch_skipped_final_turn_total",
                      "Total turns skipped by SpecStitch due to x_atlas_final_turn=true.",
                      static_cast<double>(stitch_tel.skipped_final_turn_total));
    append_prom_gauge(out, "atlas_tool_loop_guarded_total",
                      "Total repetitive tool-call polling loops intercepted by --tool-loop-guard.",
                      static_cast<double>(ninfer::serve::snapshot_tool_loop_guarded_total()));

    append_prom_gauge(out, "atlas_host_swap_delta_bytes",
                      "Swap usage delta since process baseline in bytes.",
                      static_cast<double>(host_acc.swap_delta_bytes));

    const auto storage_tel = ninfer::snapshot_storage_io_telemetry();
    append_prom_gauge(out, "atlas_host_cache_budget_bytes",
                      "Resolved ContextImageStore pinned host cache budget in bytes.",
                      static_cast<double>(storage_tel.host_cache_budget_bytes));
    append_prom_gauge(out, "atlas_host_cache_sync_lower_bound_bytes",
                      "Analytical page-ownership minimum synchronous spill bytes before first read.",
                      static_cast<double>(storage_tel.sync_wait_lower_bound_bytes));
    out += "# HELP atlas_ple_direct_read_latency_ms Decode-path PLE direct/disk read batch latency in milliseconds.\n";
    out += "# TYPE atlas_ple_direct_read_latency_ms gauge\n";
    out += "atlas_ple_direct_read_latency_ms{quantile=\"0.5\"} " +
           std::to_string(storage_tel.ple_read_p50_ms) + "\n";
    out += "atlas_ple_direct_read_latency_ms{quantile=\"0.99\"} " +
           std::to_string(storage_tel.ple_read_p99_ms) + "\n";
    out += "atlas_ple_direct_read_latency_ms{quantile=\"max\"} " +
           std::to_string(storage_tel.ple_read_max_ms) + "\n";
    append_prom_gauge(out, "atlas_ple_direct_read_batches_total",
                      "Total PLE direct/disk read batches completed in the current metrics window.",
                      static_cast<double>(storage_tel.ple_read_batches));
    append_prom_gauge(out, "atlas_spill_sync_wait_ms_total",
                      "Total synchronous checkpoint spill write or page-reclaim wait time in ms.",
                      storage_tel.spill_sync_wait_ms_total);
    append_prom_gauge(out, "atlas_spill_sync_wait_ms_max",
                      "Maximum single synchronous checkpoint spill write or wait duration in ms.",
                      storage_tel.spill_sync_wait_ms_max);
    append_prom_gauge(out, "atlas_spill_read_yields_total",
                      "Total times async checkpoint spill writer yielded to an active restore read.",
                      static_cast<double>(storage_tel.spill_read_yields));
    append_prom_gauge(out, "atlas_spill_ple_backoffs_total",
                      "Total times async checkpoint spill writer paused for critical PLE read tail.",
                      static_cast<double>(storage_tel.spill_ple_backoffs));
    append_prom_gauge(out, "atlas_disk_cache_budget_bytes",
                      "Configured disk-tier context cache capacity budget in bytes.",
                      static_cast<double>(storage_tel.disk_cache_budget_bytes));
    append_prom_gauge(out, "atlas_disk_cache_used_bytes",
                      "Current disk-tier context cache bytes occupied on disk.",
                      static_cast<double>(storage_tel.disk_cache_used_bytes));
    append_prom_gauge(out, "atlas_disk_cache_evictions_total",
                      "Total disk-tier checkpoint files evicted for quota enforcement.",
                      static_cast<double>(storage_tel.disk_cache_evictions));
    append_prom_gauge(out, "atlas_disk_spill_errors_total",
                      "Total disk-tier checkpoint spill write errors (e.g. ENOSPC/EIO).",
                      static_cast<double>(storage_tel.disk_spill_errors));
    append_prom_gauge(out, "atlas_corrupt_disk_images_removed_total",
                      "Total corrupt or truncated disk checkpoint images self-healed.",
                      static_cast<double>(storage_tel.corrupt_disk_images_removed));
    append_prom_gauge(out, "atlas_disk_write_backoff_active",
                      "Whether disk-tier spill write circuit-breaker backoff is active (0=off, 1=active).",
                      storage_tel.disk_write_backoff_active ? 1.0 : 0.0);
    append_prom_gauge(out, "atlas_restore_write_overlaps_total",
                      "Total 4 MiB async spill chunks that overlapped an active disk restore read.",
                      static_cast<double>(storage_tel.restore_write_overlaps));
    append_prom_gauge(out, "atlas_storage_io_degraded",
                      "Whether runtime storage I/O telemetry indicates SSD contention or overlap (0=ok, 1=degraded).",
                      storage_tel.storage_io_degraded ? 1.0 : 0.0);

    const std::uint32_t active_reqs = sample ? sample->stats.running_requests : 0U;
    const auto fp                   = ninfer::snapshot_workload_fingerprint(active_reqs);
    append_prom_gauge(out, "atlas_runtime_knobs_generation",
                      "Monotonic generation counter of live Class A hot-reloadable runtime knobs.",
                      static_cast<double>(ninfer::runtime_knobs_generation()));
    append_prom_gauge(out, "atlas_idle_seconds",
                      "Seconds elapsed since last request activity (0 while requests are active).",
                      fp.idle_seconds);
    append_prom_labeled_header(out, "atlas_workload_requests_total",
                               "Anonymized request outcome counters for workload fingerprinting.");
    append_prom_labeled_u64(out, "atlas_workload_requests_total", "status", "ok", fp.requests_ok);
    append_prom_labeled_u64(out, "atlas_workload_requests_total", "status", "cancelled",
                            fp.requests_cancelled);
    append_prom_labeled_u64(out, "atlas_workload_requests_total", "status", "context_overflow",
                            fp.requests_context_overflow);
    append_prom_labeled_u64(out, "atlas_workload_requests_total", "status", "rejected",
                            fp.requests_rejected_other);
    append_prom_labeled_u64(out, "atlas_workload_requests_total", "status", "failed",
                            fp.requests_failed);

    if (!gpus.empty() && gpus[0].memory_used_bytes && gpus[0].memory_total_bytes) {
        const std::uint64_t used  = *gpus[0].memory_used_bytes;
        const std::uint64_t total = *gpus[0].memory_total_bytes;
        const std::uint64_t free  = total > used ? (total - used) : 0ULL;
        append_prom_labeled_header(out, "atlas_vram_slab_bytes",
                                   "AtlasInfer GPU VRAM allocation summary in bytes.");
        append_prom_labeled_u64(out, "atlas_vram_slab_bytes", "part", "weights",
                                host_acc.uploaded_device_weight_bytes);
        append_prom_labeled_u64(out, "atlas_vram_slab_bytes", "part", "used", used);
        append_prom_labeled_u64(out, "atlas_vram_slab_bytes", "part", "free", free);
    }
    (void)capacity;
}

void log_atlas_startup_truth_table(const ServeOptions& options,
                                   const std::shared_ptr<spdlog::logger>& logger) {
    if (!logger) { return; }
    const int admin_port = options.admin_port != 0 ? options.admin_port : options.stats_port;
    const std::string admin_host = options.admin_host.empty() ? options.host : options.admin_host;
    logger->info(
        "atlas feature truth-table | data={}:{} | admin={}:{} | kv_dtype={} | kv_policy={} ({}%) | "
        "tier_planner={} | think_stitch={} | host_weight_policy={} | max_concurrency={} | "
        "max_context={} | debug_endpoints={}",
        options.host, options.port, admin_host, admin_port, kv_dtype_str(options.kv_cache),
        ninfer::kv_policy_name(options.kv_policy), options.kv_anchor_budget_pct,
        ninfer::tier_planner_policy_name(options.tier_planner),
        ninfer::think_stitch_policy_name(options.think_stitch),
        ninfer::host_weight_policy_name(options.host_weight_policy), options.max_concurrency,
        options.max_context, options.enable_debug_endpoints ? "on" : "off");
}

void initialize_atlas_runtime_knobs(const ServeOptions& options) noexcept {
    ninfer::RuntimeKnobsSnapshot base;
    base.decode_rounds_per_prefill =
        options.decode_rounds_per_prefill != 0U
            ? options.decode_rounds_per_prefill
            : std::clamp<std::uint32_t>((options.prefill_chunk ? options.prefill_chunk : 2048U) / 64U,
                                        1U, 4096U);
    base.short_lead_threshold    = 512U;
    base.prefill_max_skip        = 8U;
    base.admission_batch         = options.admission_batch;
    base.think_stitch_enabled    = (options.think_stitch == ninfer::ThinkStitchPolicy::ToolGapSpec);
    base.specstitch_min_tokens   = options.specstitch_min_tokens;
    const std::uint32_t max_draft =
        options.speculative.backend != ninfer::SpeculativeBackend::None
            ? options.speculative.draft_tokens
            : 0U;
    base.draft_tokens_cap        = max_draft;
    base.tool_loop_guard         = options.tool_loop_guard;
    base.disk_kv_write_mib_s     = options.context_cache.disk_kv_write_mib_s;
    base.ple_backoff_pause_ms    = 25.0;
    base.disk_redundant_tail_gap = 1024U;

    ninfer::RuntimeKnobBounds bounds;
    bounds.think_stitch_available = options.allow_prefix_reuse;
    bounds.draft_tokens_max       = max_draft;

    ninfer::initialize_runtime_knobs(base, bounds);
}

namespace {

nlohmann::json serialize_knobs_snapshot(const ninfer::RuntimeKnobsSnapshot& s) {
    return {
        {"decode_rounds_per_prefill", s.decode_rounds_per_prefill},
        {"short_lead_threshold", s.short_lead_threshold},
        {"prefill_max_skip", s.prefill_max_skip},
        {"admission_batch", s.admission_batch},
        {"think_stitch_enabled", s.think_stitch_enabled},
        {"specstitch_min_tokens", s.specstitch_min_tokens},
        {"draft_tokens_cap", s.draft_tokens_cap},
        {"tool_loop_guard", s.tool_loop_guard},
        {"disk_kv_write_mib_s", s.disk_kv_write_mib_s},
        {"ple_backoff_pause_ms", s.ple_backoff_pause_ms},
        {"disk_redundant_tail_gap", s.disk_redundant_tail_gap},
    };
}

} // namespace

nlohmann::json build_atlas_runtime_knobs_json(const ServeOptions& options,
                                              std::string_view model_id) {
    const auto cur    = ninfer::snapshot_runtime_knobs();
    const auto base   = ninfer::baseline_runtime_knobs();
    const auto bounds = ninfer::runtime_knob_bounds();
    const auto family = infer_atlas_model_family(model_id, options.kv_cache);
    return {
        {"schema_version", 1},
        {"knob_class", "A_hot_reload"},
        {"requires_restart", false},
        {"generation", cur.generation},
        {"model_id", std::string(model_id)},
        {"model_family", family},
        {"current", serialize_knobs_snapshot(cur)},
        {"baseline", serialize_knobs_snapshot(base)},
        {"overridden_keys", ninfer::runtime_knobs_overridden_keys()},
        {"bounds",
         {
             {"decode_rounds_per_prefill",
              {{"type", "int"}, {"min", bounds.decode_rounds_min}, {"max", bounds.decode_rounds_max}}},
             {"short_lead_threshold",
              {{"type", "int"}, {"min", bounds.short_lead_min}, {"max", bounds.short_lead_max}}},
             {"prefill_max_skip",
              {{"type", "int"}, {"min", bounds.prefill_max_skip_min}, {"max", bounds.prefill_max_skip_max}}},
             {"admission_batch",
              {{"type", "int"}, {"min", bounds.admission_batch_min}, {"max", bounds.admission_batch_max}}},
             {"think_stitch_enabled",
              {{"type", "bool"}, {"available", bounds.think_stitch_available}}},
             {"specstitch_min_tokens",
              {{"type", "int"}, {"min", bounds.specstitch_min_lo}, {"max", bounds.specstitch_min_hi}}},
             {"draft_tokens_cap",
              {{"type", "int"}, {"min", 0}, {"max", bounds.draft_tokens_max}}},
             {"tool_loop_guard",
              {{"type", "int"}, {"min", bounds.tool_loop_guard_min}, {"max", bounds.tool_loop_guard_max}}},
             {"disk_kv_write_mib_s",
              {{"type", "int"}, {"min", bounds.disk_write_mib_s_min}, {"max", bounds.disk_write_mib_s_max}}},
             {"ple_backoff_pause_ms",
              {{"type", "number"}, {"min", bounds.ple_backoff_pause_min}, {"max", bounds.ple_backoff_pause_max}}},
             {"disk_redundant_tail_gap",
              {{"type", "int"}, {"min", bounds.redundant_tail_gap_min}, {"max", bounds.redundant_tail_gap_max}}},
         }},
    };
}

ninfer::RuntimeKnobsPatchResult apply_atlas_runtime_knobs_patch_json(const nlohmann::json& body) {
    ninfer::RuntimeKnobsPatchResult err;
    err.generation = ninfer::runtime_knobs_generation();
    if (!body.is_object()) {
        err.error = "request body must be a JSON object";
        return err;
    }
    const nlohmann::json* obj = &body;
    if (body.contains("changes")) {
        if (!body["changes"].is_object()) {
            err.error = "changes field must be a JSON object";
            return err;
        }
        obj = &body["changes"];
    }

    auto read_u32 = [&](const nlohmann::json& v, std::string_view key,
                        std::optional<std::uint32_t>& dst) -> bool {
        if (!v.is_number_integer() || v.is_boolean()) {
            err.error = std::string(key) + " must be an integer";
            return false;
        }
        const auto raw = v.get<std::int64_t>();
        if (raw < 0 || raw > UINT32_MAX) {
            err.error = std::string(key) + " must be a non-negative 32-bit integer";
            return false;
        }
        dst = static_cast<std::uint32_t>(raw);
        return true;
    };

    auto read_u64 = [&](const nlohmann::json& v, std::string_view key,
                        std::optional<std::uint64_t>& dst) -> bool {
        if (!v.is_number_integer() || v.is_boolean()) {
            err.error = std::string(key) + " must be an integer";
            return false;
        }
        const auto raw = v.get<std::int64_t>();
        if (raw < 0) {
            err.error = std::string(key) + " must be non-negative";
            return false;
        }
        dst = static_cast<std::uint64_t>(raw);
        return true;
    };

    ninfer::RuntimeKnobsPatch patch;
    for (const auto& [key, val] : obj->items()) {
        if (key == "decode_rounds_per_prefill") {
            if (!read_u32(val, key, patch.decode_rounds_per_prefill)) { return err; }
        } else if (key == "short_lead_threshold") {
            if (!read_u32(val, key, patch.short_lead_threshold)) { return err; }
        } else if (key == "prefill_max_skip") {
            if (!read_u32(val, key, patch.prefill_max_skip)) { return err; }
        } else if (key == "admission_batch") {
            if (!read_u32(val, key, patch.admission_batch)) { return err; }
        } else if (key == "think_stitch_enabled") {
            if (!val.is_boolean()) {
                err.error = "think_stitch_enabled must be a boolean";
                return err;
            }
            patch.think_stitch_enabled = val.get<bool>();
        } else if (key == "specstitch_min_tokens") {
            if (!read_u32(val, key, patch.specstitch_min_tokens)) { return err; }
        } else if (key == "draft_tokens_cap") {
            if (!read_u32(val, key, patch.draft_tokens_cap)) { return err; }
        } else if (key == "tool_loop_guard") {
            if (!read_u32(val, key, patch.tool_loop_guard)) { return err; }
        } else if (key == "disk_kv_write_mib_s") {
            if (!read_u64(val, key, patch.disk_kv_write_mib_s)) { return err; }
        } else if (key == "ple_backoff_pause_ms") {
            if (!val.is_number() || val.is_boolean()) {
                err.error = "ple_backoff_pause_ms must be a number";
                return err;
            }
            patch.ple_backoff_pause_ms = val.get<double>();
        } else if (key == "disk_redundant_tail_gap") {
            if (!read_u32(val, key, patch.disk_redundant_tail_gap)) { return err; }
        } else {
            err.error = "unknown or non-hot-reloadable runtime knob: " + key;
            return err;
        }
    }
    return ninfer::apply_runtime_knobs_patch(patch);
}

nlohmann::json build_atlas_workload_profile_json(
    const ServeOptions& options,
    std::string_view model_id,
    std::optional<ModelState> model_state,
    std::uint32_t active_requests,
    std::optional<std::uint32_t> foreground_active_requests,
    std::uint64_t foreground_request_seq) {
    const std::uint32_t fg_active = foreground_active_requests.value_or(active_requests);
    const auto fp      = ninfer::snapshot_workload_fingerprint(fg_active);
    const auto storage = ninfer::snapshot_storage_io_telemetry();
    const auto knobs   = ninfer::snapshot_runtime_knobs();
    const auto signals = ninfer::classify_workload_signals(fp, storage, knobs);
    const auto family  = infer_atlas_model_family(model_id, options.kv_cache);

    const double prefix_reuse_rate =
        fp.total_prompt_tokens > 0ULL
            ? static_cast<double>(fp.total_reused_prompt_tokens) /
                  static_cast<double>(fp.total_prompt_tokens)
            : 0.0;
    const double spec_accept_rate =
        fp.spec_proposed_tokens_total > 0ULL
            ? static_cast<double>(fp.spec_accepted_tokens_total) /
                  static_cast<double>(fp.spec_proposed_tokens_total)
            : 0.0;

    nlohmann::json sig_arr = nlohmann::json::array();
    for (const auto& sig : signals) {
        sig_arr.push_back({
            {"code", sig.code},
            {"severity", sig.severity},
            {"suggested_knob_class", sig.suggested_knob_class},
            {"summary", sig.summary},
        });
    }

    return {
        {"schema_version", 1},
        {"privacy_policy", "zero_prompt_histograms_only"},
        {"model_id", std::string(model_id)},
        {"model_family", family},
        {"build_version", options.build_version},
        {"state", atlas_residency_state_name(model_state)},
        {"active_requests", active_requests},
        {"foreground_active_requests", fg_active},
        {"foreground_request_seq", foreground_request_seq},
        {"idle_seconds", fp.idle_seconds},
        {"window_started_unix_s", fp.window_started_unix_s},
        {"last_activity_unix_s", fp.last_activity_unix_s},
        {"runtime_knobs_generation", knobs.generation},
        {"totals",
         {
             {"requests_total", fp.requests_total},
             {"requests_ok", fp.requests_ok},
             {"requests_cancelled", fp.requests_cancelled},
             {"requests_context_overflow", fp.requests_context_overflow},
             {"requests_rejected_other", fp.requests_rejected_other},
             {"requests_failed", fp.requests_failed},
             {"requests_with_tools", fp.requests_with_tools},
             {"requests_produced_tools", fp.requests_produced_tools},
             {"requests_with_reasoning", fp.requests_with_reasoning},
             {"total_prompt_tokens", fp.total_prompt_tokens},
             {"total_reused_prompt_tokens", fp.total_reused_prompt_tokens},
             {"total_output_tokens", fp.total_output_tokens},
             {"prefix_reuse_rate", prefix_reuse_rate},
         }},
        {"distributions",
         {
             {"concurrency",
              {{"c1", fp.concurrency_hist[0]},
               {"c2_3", fp.concurrency_hist[1]},
               {"c4_6", fp.concurrency_hist[2]},
               {"c7_plus", fp.concurrency_hist[3]}}},
             {"prompt_tokens",
              {{"le_2k", fp.prompt_len_hist[0]},
               {"2k_8k", fp.prompt_len_hist[1]},
               {"8k_24k", fp.prompt_len_hist[2]},
               {"24k_48k", fp.prompt_len_hist[3]},
               {"gt_48k", fp.prompt_len_hist[4]}}},
             {"output_tokens",
              {{"le_32", fp.output_len_hist[0]},
               {"33_128", fp.output_len_hist[1]},
               {"129_512", fp.output_len_hist[2]},
               {"513_2048", fp.output_len_hist[3]},
               {"gt_2048", fp.output_len_hist[4]}}},
             {"prefix_reuse_ratio",
              {{"cold_0", fp.prefix_reuse_hist[0]},
               {"low_1_50", fp.prefix_reuse_hist[1]},
               {"mid_51_90", fp.prefix_reuse_hist[2]},
               {"warm_gt_90", fp.prefix_reuse_hist[3]}}},
             {"ttft_ms",
              {{"le_100", fp.ttft_ms_hist[0]},
               {"100_300", fp.ttft_ms_hist[1]},
               {"300_1000", fp.ttft_ms_hist[2]},
               {"1000_3000", fp.ttft_ms_hist[3]},
               {"3000_10000", fp.ttft_ms_hist[4]},
               {"gt_10000", fp.ttft_ms_hist[5]}}},
         }},
        {"speculation",
         {
             {"proposed_tokens_total", fp.spec_proposed_tokens_total},
             {"accepted_tokens_total", fp.spec_accepted_tokens_total},
             {"accept_rate", spec_accept_rate},
         }},
        {"storage_summary",
         {
             {"storage_io_status", std::string(storage.storage_io_status)},
             {"ple_read_p99_ms", storage.ple_read_p99_ms},
             {"spill_ple_backoffs", storage.spill_ple_backoffs},
             {"disk_cache_used_mib", bytes_to_mib(storage.disk_cache_used_bytes)},
             {"disk_cache_budget_mib", bytes_to_mib(storage.disk_cache_budget_bytes)},
             {"disk_cache_evictions", storage.disk_cache_evictions},
             {"disk_spill_errors", storage.disk_spill_errors},
             {"restore_write_overlaps", storage.restore_write_overlaps},
         }},
        {"signals", sig_arr},
    };
}

} // namespace ninfer::serve
