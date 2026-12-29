#include "artifact/host_weight_evictor.h"

#include "core/host_memory.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace ninfer::artifact {
namespace {

bool parse_u64_token(std::string_view text, std::uint64_t& out) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) { text.remove_prefix(1); }
    if (text.empty()) { return false; }
    std::uint64_t value = 0;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{}) { return false; }
    out = value;
    return true;
}

bool read_first_line(const std::filesystem::path& path, std::string& out) noexcept {
    try {
        std::ifstream in(path);
        if (!in.is_open()) { return false; }
        return static_cast<bool>(std::getline(in, out));
    } catch (...) { return false; }
}

struct AccountingState {
    std::mutex mu;
    bool initialized                         = false;
    HostWeightPolicy policy                  = HostWeightPolicy::Evict;
    std::uint64_t baseline_rss_bytes         = 0;
    std::uint64_t baseline_file_bytes        = 0;
    std::uint64_t baseline_swap_bytes        = 0;
    std::uint64_t uploaded_bytes             = 0;
    std::uint64_t evicted_bytes              = 0;
    std::uint64_t host_ple_bytes             = 0;
    std::uint64_t last_weight_shadow_bytes   = 0;
    std::uint64_t peak_load_ram_delta_bytes  = 0;
    std::uint64_t peak_cgroup_anon_bytes     = 0;
    std::uint64_t peak_weight_shadow_bytes   = 0;
};

AccountingState& accounting_state() noexcept {
    static AccountingState state;
    return state;
}

void ensure_baseline_locked(AccountingState& s, const ProcSmapsRollup& smaps,
                            const CgroupV2MemoryStat& cg) noexcept {
    if (!s.initialized) {
        s.baseline_rss_bytes  = smaps.rss_bytes;
        s.baseline_file_bytes = cg.active ? cg.file_bytes : smaps.file_bytes;
        s.baseline_swap_bytes = cg.active ? cg.swap_current_bytes : smaps.swap_bytes;
        s.initialized         = true;
    }
}

} // namespace

ProcSmapsRollup read_proc_smaps_rollup(std::string_view path) noexcept {
    ProcSmapsRollup out{};
    try {
        std::ifstream in{std::string(path)};
        if (!in.is_open()) { return out; }
        bool has_pss_file            = false;
        std::uint64_t fallback_file  = 0;
        std::string line;
        while (std::getline(in, line)) {
            const auto colon = line.find(':');
            if (colon == std::string::npos) { continue; }
            const std::string_view key(line.data(), colon);
            const std::string_view rest(line.data() + colon + 1, line.size() - colon - 1);
            std::uint64_t kb = 0;
            if (!parse_u64_token(rest, kb)) { continue; }
            const std::uint64_t bytes = kb * 1024ULL;
            if (key == "Rss") {
                out.rss_bytes = bytes;
            } else if (key == "Anonymous") {
                out.anon_bytes = bytes;
            } else if (key == "Pss_File") {
                out.file_bytes = bytes;
                has_pss_file   = true;
            } else if (key == "Shared_Clean" || key == "Private_Clean") {
                fallback_file += bytes;
            } else if (key == "Locked") {
                out.locked_bytes = bytes;
            } else if (key == "Swap") {
                out.swap_bytes = bytes;
            }
        }
        if (!has_pss_file) { out.file_bytes = fallback_file; }
    } catch (...) {}
    return out;
}

CgroupV2MemoryStat read_cgroup_v2_memory(std::string_view dir) noexcept {
    CgroupV2MemoryStat out{};
    try {
        const std::filesystem::path root{std::string(dir)};
        std::string line;
        if (read_first_line(root / "memory.max", line)) {
            out.active = true;
            if (line == "max") {
                out.limit_bytes = UINT64_MAX;
            } else {
                std::uint64_t val = 0;
                if (parse_u64_token(line, val)) { out.limit_bytes = val; }
            }
        }
        if (read_first_line(root / "memory.current", line)) {
            out.active = true;
            std::uint64_t val = 0;
            if (parse_u64_token(line, val)) { out.current_bytes = val; }
        }
        if (read_first_line(root / "memory.swap.current", line)) {
            std::uint64_t val = 0;
            if (parse_u64_token(line, val)) { out.swap_current_bytes = val; }
        }
        std::ifstream stat_in(root / "memory.stat");
        if (stat_in.is_open()) {
            out.active = true;
            while (std::getline(stat_in, line)) {
                const auto sp = line.find(' ');
                if (sp == std::string::npos) { continue; }
                const std::string_view key(line.data(), sp);
                const std::string_view rest(line.data() + sp + 1, line.size() - sp - 1);
                std::uint64_t val = 0;
                if (!parse_u64_token(rest, val)) { continue; }
                if (key == "anon") {
                    out.anon_bytes = val;
                } else if (key == "file") {
                    out.file_bytes = val;
                }
            }
        }
    } catch (...) {}
    return out;
}

std::uint64_t compute_effective_ram_budget(std::uint64_t host_mem_available,
                                           const CgroupV2MemoryStat& cg,
                                           std::uint64_t reserve_bytes) noexcept {
    const std::uint64_t host_budget =
        host_mem_available > reserve_bytes ? (host_mem_available - reserve_bytes) : 0ULL;
    if (!cg.active || cg.limit_bytes == UINT64_MAX) { return host_budget; }
    const std::uint64_t cg_remaining =
        cg.limit_bytes > cg.current_bytes ? (cg.limit_bytes - cg.current_bytes) : 0ULL;
    const std::uint64_t cg_budget =
        cg_remaining > reserve_bytes ? (cg_remaining - reserve_bytes) : 0ULL;
    return std::min(host_budget, cg_budget);
}

std::uint64_t evict_file_page_cache_span(int fd, std::uint64_t offset,
                                         std::uint64_t length) noexcept {
#if defined(__linux__)
    if (fd < 0 || length == 0) { return 0; }
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const std::uint64_t page_size = ps_raw > 0 ? static_cast<std::uint64_t>(ps_raw) : 4096ULL;
    const std::uint64_t aligned_off = (offset / page_size) * page_size;
    if (offset > std::numeric_limits<std::uint64_t>::max() - length) { return 0; }
    const std::uint64_t end = offset + length;
    if (end > std::numeric_limits<std::uint64_t>::max() - (page_size - 1)) { return 0; }
    const std::uint64_t aligned_end = ((end + page_size - 1) / page_size) * page_size;
    const std::uint64_t aligned_len = aligned_end - aligned_off;
    if (aligned_off > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
        aligned_len > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
        return 0;
    }
    if (::posix_fadvise(fd, static_cast<off_t>(aligned_off), static_cast<off_t>(aligned_len),
                        POSIX_FADV_DONTNEED) == 0) {
        return aligned_len;
    }
    return 0;
#else
    (void)fd;
    (void)offset;
    (void)length;
    return 0;
#endif
}

std::uint64_t measure_file_resident_bytes(int fd, std::uint64_t offset,
                                          std::uint64_t length) noexcept {
#if defined(__linux__)
    if (fd < 0 || length == 0) { return 0; }
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const std::uint64_t page_size = ps_raw > 0 ? static_cast<std::uint64_t>(ps_raw) : 4096ULL;
    const std::uint64_t aligned_off = (offset / page_size) * page_size;
    if (offset > std::numeric_limits<std::uint64_t>::max() - length) { return 0; }
    const std::uint64_t end = offset + length;
    const std::uint64_t window_bytes = 256ULL * 1024ULL * 1024ULL;
    std::uint64_t resident_pages = 0;
    try {
        std::vector<unsigned char> vec;
        for (std::uint64_t cur = aligned_off; cur < end; cur += window_bytes) {
            const std::uint64_t chunk = std::min(window_bytes, end - cur);
            if (cur > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) { break; }
            void* mapped = ::mmap(nullptr, static_cast<std::size_t>(chunk), PROT_READ, MAP_SHARED,
                                  fd, static_cast<off_t>(cur));
            if (mapped == MAP_FAILED) { continue; }
            const std::size_t pages = static_cast<std::size_t>((chunk + page_size - 1) / page_size);
            vec.assign(pages, 0);
            if (::mincore(mapped, static_cast<std::size_t>(chunk), vec.data()) == 0) {
                for (unsigned char b : vec) {
                    if (b & 1U) { ++resident_pages; }
                }
            }
            ::munmap(mapped, static_cast<std::size_t>(chunk));
        }
    } catch (...) { return 0; }
    return resident_pages * page_size;
#else
    (void)fd;
    (void)offset;
    (void)length;
    return 0;
#endif
}

void release_mmap_weight_span(void* base, std::uint64_t offset, std::uint64_t length) noexcept {
#if defined(__linux__)
    if (base == nullptr || length == 0) { return; }
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const std::uint64_t page_size = ps_raw > 0 ? static_cast<std::uint64_t>(ps_raw) : 4096ULL;
    const auto addr = reinterpret_cast<std::uintptr_t>(base) + static_cast<std::uintptr_t>(offset);
    const std::uintptr_t aligned_start = (addr / page_size) * page_size;
    const std::uintptr_t end           = addr + static_cast<std::uintptr_t>(length);
    const std::uintptr_t aligned_end   = ((end + page_size - 1) / page_size) * page_size;
    if (aligned_end > aligned_start) {
        (void)::madvise(reinterpret_cast<void*>(aligned_start),
                        static_cast<std::size_t>(aligned_end - aligned_start), MADV_DONTNEED);
    }
#else
    (void)base;
    (void)offset;
    (void)length;
#endif
}

void trim_host_allocator_heap() noexcept {
#if defined(__linux__) && defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
}

void set_active_host_weight_policy(HostWeightPolicy policy) noexcept {
    const ProcSmapsRollup smaps = read_proc_smaps_rollup();
    const CgroupV2MemoryStat cg = read_cgroup_v2_memory();
    auto& s = accounting_state();
    const std::lock_guard lock(s.mu);
    ensure_baseline_locked(s, smaps, cg);
    s.policy = policy;
}

HostWeightPolicy active_host_weight_policy() noexcept {
    auto& s = accounting_state();
    const std::lock_guard lock(s.mu);
    return s.policy;
}

void record_device_weight_upload(std::uint64_t uploaded_bytes,
                                 std::uint64_t evicted_bytes,
                                 std::uint64_t residual_shadow_bytes) noexcept {
    const ProcSmapsRollup smaps = read_proc_smaps_rollup();
    const CgroupV2MemoryStat cg = read_cgroup_v2_memory();
    auto& s = accounting_state();
    const std::lock_guard lock(s.mu);
    ensure_baseline_locked(s, smaps, cg);
    s.uploaded_bytes += uploaded_bytes;
    s.evicted_bytes += evicted_bytes;
    s.last_weight_shadow_bytes = residual_shadow_bytes;

    const std::uint64_t ram_delta =
        smaps.rss_bytes > s.baseline_rss_bytes ? (smaps.rss_bytes - s.baseline_rss_bytes) : 0ULL;
    s.peak_load_ram_delta_bytes = std::max(s.peak_load_ram_delta_bytes, ram_delta);

    const std::uint64_t anon_now = cg.active ? cg.anon_bytes : smaps.anon_bytes;
    s.peak_cgroup_anon_bytes     = std::max(s.peak_cgroup_anon_bytes, anon_now);
    s.peak_weight_shadow_bytes   = std::max(s.peak_weight_shadow_bytes, residual_shadow_bytes);
}

void reset_host_residency_accounting_for_test() noexcept {
    auto& s = accounting_state();
    const std::lock_guard lock(s.mu);
    s.initialized               = false;
    s.policy                    = HostWeightPolicy::Evict;
    s.baseline_rss_bytes        = 0;
    s.baseline_file_bytes       = 0;
    s.baseline_swap_bytes       = 0;
    s.uploaded_bytes            = 0;
    s.evicted_bytes             = 0;
    s.host_ple_bytes            = 0;
    s.last_weight_shadow_bytes  = 0;
    s.peak_load_ram_delta_bytes = 0;
    s.peak_cgroup_anon_bytes    = 0;
    s.peak_weight_shadow_bytes  = 0;
}

} // namespace ninfer::artifact

namespace ninfer {

HostResidencyAccounting snapshot_host_residency_accounting() noexcept {
    const ProcSmapsRollup smaps    = artifact::read_proc_smaps_rollup();
    const CgroupV2MemoryStat cg    = artifact::read_cgroup_v2_memory();
    const std::uint64_t host_avail = available_host_memory_bytes().value_or(0ULL);

    auto& s = artifact::accounting_state();
    const std::lock_guard lock(s.mu);
    artifact::ensure_baseline_locked(s, smaps, cg);

    const std::uint64_t anon_now   = cg.active ? cg.anon_bytes : smaps.anon_bytes;
    const std::uint64_t swap_now   = cg.active ? cg.swap_current_bytes : smaps.swap_bytes;

    s.peak_cgroup_anon_bytes   = std::max(s.peak_cgroup_anon_bytes, anon_now);
    s.peak_weight_shadow_bytes = std::max(s.peak_weight_shadow_bytes, s.last_weight_shadow_bytes);

    HostResidencyAccounting out{};
    out.policy                        = s.policy;
    out.uploaded_device_weight_bytes  = s.uploaded_bytes;
    out.evicted_file_cache_bytes      = s.evicted_bytes;
    out.host_ple_bytes                = s.host_ple_bytes;
    out.host_weight_shadow_bytes      = s.last_weight_shadow_bytes;
    out.load_ram_peak_delta_bytes     = s.peak_load_ram_delta_bytes;
    out.peak_cgroup_anon_bytes        = s.peak_cgroup_anon_bytes;
    out.peak_host_weight_shadow_bytes = s.peak_weight_shadow_bytes;
    out.swap_delta_bytes =
        swap_now > s.baseline_swap_bytes ? (swap_now - s.baseline_swap_bytes) : 0ULL;
    out.effective_ram_available_bytes =
        artifact::compute_effective_ram_budget(host_avail, cg, 0ULL);
    return out;
}

} // namespace ninfer
