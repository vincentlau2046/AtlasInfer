#pragma once

#include "ninfer/host_memory_policy.h"

#include <cstdint>
#include <string_view>

namespace ninfer::artifact {

// Parses /proc/self/smaps_rollup (or a test fixture path) into byte counters.
[[nodiscard]] ProcSmapsRollup
read_proc_smaps_rollup(std::string_view path = "/proc/self/smaps_rollup") noexcept;

// Parses a Cgroup v2 directory (memory.max, memory.current, memory.stat, memory.swap.current).
[[nodiscard]] CgroupV2MemoryStat
read_cgroup_v2_memory(std::string_view dir = "/sys/fs/cgroup") noexcept;

// Computes the effective host RAM budget as min(host_mem_available, cgroup_remaining) minus
// reserve_bytes, clamping safely at zero without underflow.
[[nodiscard]] std::uint64_t
compute_effective_ram_budget(std::uint64_t host_mem_available,
                             const CgroupV2MemoryStat& cg,
                             std::uint64_t reserve_bytes) noexcept;

// Evicts the page-aligned file page-cache span on an O_RDONLY descriptor via
// posix_fadvise(POSIX_FADV_DONTNEED). Returns the aligned byte span advised, or 0 on failure/no-op.
[[nodiscard]] std::uint64_t
evict_file_page_cache_span(int fd, std::uint64_t offset, std::uint64_t length) noexcept;

// Measures exact OS page-cache resident bytes of a file span via mincore() (zero page faults).
[[nodiscard]] std::uint64_t
measure_file_resident_bytes(int fd, std::uint64_t offset, std::uint64_t length) noexcept;

// Advises the OS to drop resident pages for a mapped weight span (madvise MADV_DONTNEED).
void release_mmap_weight_span(void* base, std::uint64_t offset, std::uint64_t length) noexcept;

// Trims free arenas back to the OS on glibc (malloc_trim(0)); no-op on other allocators.
void trim_host_allocator_heap() noexcept;

// Process-wide host weight policy & residency accounting (thread-safe).
void set_active_host_weight_policy(HostWeightPolicy policy) noexcept;
[[nodiscard]] HostWeightPolicy active_host_weight_policy() noexcept;

// Records an uploaded device weight span and any evicted file page-cache bytes, updating peak
// watermarks (peak_cgroup_anon_bytes, peak_host_weight_shadow_bytes, swap_delta_bytes).
void record_device_weight_upload(std::uint64_t uploaded_bytes,
                                 std::uint64_t evicted_bytes,
                                 std::uint64_t residual_shadow_bytes = 0) noexcept;

// Resets accumulated counters (intended for unit tests and metric window resets).
void reset_host_residency_accounting_for_test() noexcept;

} // namespace ninfer::artifact
