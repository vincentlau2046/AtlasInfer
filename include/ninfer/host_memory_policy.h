#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace ninfer {

// Policy controlling host OS / Cgroup v2 page-cache and allocator residency of uploaded GPU weights.
enum class HostWeightPolicy : std::uint8_t {
    Evict     = 0, // Default: evict /models:ro page cache after H2D sync and trim host heap.
    PageCache = 1, // Allow OS page cache retention without explicit pinned host copy.
    Keep      = 2, // Keep host copy/page cache intact (for dedicated large-RAM hosts).
};

[[nodiscard]] inline std::optional<HostWeightPolicy>
parse_host_weight_policy(std::string_view value) noexcept {
    if (value == "evict") { return HostWeightPolicy::Evict; }
    if (value == "pagecache") { return HostWeightPolicy::PageCache; }
    if (value == "keep") { return HostWeightPolicy::Keep; }
    return std::nullopt;
}

[[nodiscard]] inline constexpr std::string_view
host_weight_policy_name(HostWeightPolicy policy) noexcept {
    switch (policy) {
    case HostWeightPolicy::Evict: return "evict";
    case HostWeightPolicy::PageCache: return "pagecache";
    case HostWeightPolicy::Keep: return "keep";
    }
    return "evict";
}

struct ProcSmapsRollup {
    std::uint64_t rss_bytes    = 0;
    std::uint64_t anon_bytes   = 0;
    std::uint64_t file_bytes   = 0;
    std::uint64_t locked_bytes = 0;
    std::uint64_t swap_bytes   = 0;
};

struct CgroupV2MemoryStat {
    bool active                      = false;
    std::uint64_t limit_bytes        = UINT64_MAX; // UINT64_MAX when "max" or unlimited
    std::uint64_t current_bytes      = 0;
    std::uint64_t anon_bytes         = 0;
    std::uint64_t file_bytes         = 0;
    std::uint64_t swap_current_bytes = 0;
};

struct HostResidencyAccounting {
    HostWeightPolicy policy                     = HostWeightPolicy::Evict;
    std::uint64_t uploaded_device_weight_bytes  = 0;
    std::uint64_t evicted_file_cache_bytes      = 0;
    std::uint64_t host_ple_bytes                = 0;
    std::uint64_t host_weight_shadow_bytes      = 0;
    std::uint64_t load_ram_peak_delta_bytes     = 0;
    std::uint64_t peak_cgroup_anon_bytes        = 0;
    std::uint64_t peak_host_weight_shadow_bytes = 0;
    std::uint64_t swap_delta_bytes              = 0;
    std::uint64_t effective_ram_available_bytes = 0;
};

// Returns a thread-safe live snapshot of process host/cgroup residency and eviction accounting.
[[nodiscard]] HostResidencyAccounting snapshot_host_residency_accounting() noexcept;

} // namespace ninfer
