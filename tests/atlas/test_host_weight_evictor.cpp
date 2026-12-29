#include "artifact/host_weight_evictor.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

using namespace ninfer;
using namespace ninfer::artifact;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_policy_parsing() {
    check(parse_host_weight_policy("evict") == HostWeightPolicy::Evict, "parse evict");
    check(parse_host_weight_policy("pagecache") == HostWeightPolicy::PageCache, "parse pagecache");
    check(parse_host_weight_policy("keep") == HostWeightPolicy::Keep, "parse keep");
    check(!parse_host_weight_policy("invalid").has_value(), "reject invalid policy");
    check(host_weight_policy_name(HostWeightPolicy::Evict) == "evict", "name evict");
}

void test_smaps_rollup_parsing() {
    const auto dir = std::filesystem::temp_directory_path() / "atlas_smaps_test";
    std::filesystem::create_directories(dir);
    const auto file = dir / "smaps_rollup";
    {
        std::ofstream out(file);
        out << "55a000000000-7fff00000000 ---p 00000000 00:00 0 [rollup]\n"
            << "Rss:              262144 kB\n"
            << "Pss:              250000 kB\n"
            << "Anonymous:        131072 kB\n"
            << "Pss_File:          65536 kB\n"
            << "Shared_Clean:      32768 kB\n"
            << "Private_Clean:     32768 kB\n"
            << "Locked:            16384 kB\n"
            << "Swap:               4096 kB\n";
    }
    const ProcSmapsRollup s = read_proc_smaps_rollup(file.string());
    check(s.rss_bytes == 262144ULL * 1024ULL, "smaps rss_bytes");
    check(s.anon_bytes == 131072ULL * 1024ULL, "smaps anon_bytes");
    check(s.file_bytes == 65536ULL * 1024ULL, "smaps file_bytes");
    check(s.locked_bytes == 16384ULL * 1024ULL, "smaps locked_bytes");
    check(s.swap_bytes == 4096ULL * 1024ULL, "smaps swap_bytes");
    std::filesystem::remove_all(dir);
}

void test_cgroup_v2_and_budget() {
    const auto dir = std::filesystem::temp_directory_path() / "atlas_cgv2_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    // Case 1: numeric 24 GiB limit, 10 GiB current (2 GiB anon + 8 GiB file)
    const std::uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    {
        std::ofstream(dir / "memory.max") << (24ULL * GiB) << "\n";
        std::ofstream(dir / "memory.current") << (10ULL * GiB) << "\n";
        std::ofstream(dir / "memory.swap.current") << (0ULL) << "\n";
        std::ofstream(dir / "memory.stat")
            << "anon " << (2ULL * GiB) << "\n"
            << "file " << (8ULL * GiB) << "\n"
            << "slab 1048576\n";
    }
    const CgroupV2MemoryStat cg = read_cgroup_v2_memory(dir.string());
    check(cg.active, "cg active");
    check(cg.limit_bytes == 24ULL * GiB, "cg limit 24 GiB");
    check(cg.current_bytes == 10ULL * GiB, "cg current 10 GiB");
    check(cg.anon_bytes == 2ULL * GiB, "cg anon 2 GiB");
    check(cg.file_bytes == 8ULL * GiB, "cg file 8 GiB");
    check(cg.swap_current_bytes == 0, "cg swap 0");

    // Host has 40 GiB available, Cgroup has 14 GiB remaining; reserve 2 GiB -> min(38, 12) = 12 GiB
    const std::uint64_t budget = compute_effective_ram_budget(40ULL * GiB, cg, 2ULL * GiB);
    check(budget == 12ULL * GiB, "budget clamped by cgroup limit");

    // Host tighter than Cgroup: host 8 GiB available, reserve 2 GiB -> min(6, 12) = 6 GiB
    const std::uint64_t host_tight = compute_effective_ram_budget(8ULL * GiB, cg, 2ULL * GiB);
    check(host_tight == 6ULL * GiB, "budget clamped by host available");

    // Case 2: "max" unlimited cgroup -> uses host budget directly
    {
        std::ofstream(dir / "memory.max") << "max\n";
    }
    const CgroupV2MemoryStat cg_max = read_cgroup_v2_memory(dir.string());
    check(cg_max.active && cg_max.limit_bytes == UINT64_MAX, "cg max unlimited");
    check(compute_effective_ram_budget(20ULL * GiB, cg_max, 2ULL * GiB) == 18ULL * GiB,
          "unlimited cgroup uses host budget");

    // Case 3: reserve exceeds available -> clamps at 0 without underflow
    check(compute_effective_ram_budget(1ULL * GiB, cg, 4ULL * GiB) == 0, "zero clamp");

    std::filesystem::remove_all(dir);
}

void test_readonly_file_page_cache_eviction() {
#if defined(__linux__)
    const long page_size_raw = ::sysconf(_SC_PAGESIZE);
    check(page_size_raw > 0, "valid page size");
    const std::size_t page_size = static_cast<std::size_t>(page_size_raw);
    const std::size_t num_pages = 512; // 2 MiB
    const std::size_t total_bytes = num_pages * page_size;

    const auto path = std::filesystem::temp_directory_path() / "atlas_evict_test.bin";
    {
        const int wfd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        check(wfd >= 0, "create test file");
        std::vector<char> buf(page_size, 0x5A);
        for (std::size_t i = 0; i < num_pages; ++i) {
            check(::write(wfd, buf.data(), buf.size()) == static_cast<ssize_t>(buf.size()),
                  "write test file");
        }
        // Flush dirty pages to backing store so pages are clean, matching real /models:ro files.
        check(::fsync(wfd) == 0, "fsync test file");
        ::close(wfd);
    }

    // Open strictly O_RDONLY (simulating /models:ro container bind mount).
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    check(fd >= 0, "open O_RDONLY test file");

    // Populate page cache via buffered read.
    std::vector<char> sink(total_bytes);
    const ssize_t nread = ::pread(fd, sink.data(), sink.size(), 0);
    check(nread == static_cast<ssize_t>(total_bytes), "pread populated page cache");

    void* mapped = ::mmap(nullptr, total_bytes, PROT_READ, MAP_SHARED, fd, 0);
    check(mapped != MAP_FAILED, "mmap for mincore check");

    auto count_resident = [&]() -> std::size_t {
        std::vector<unsigned char> vec(num_pages, 0);
        check(::mincore(mapped, total_bytes, vec.data()) == 0, "mincore succeeded");
        std::size_t resident = 0;
        for (unsigned char b : vec) {
            if (b & 1U) { ++resident; }
        }
        return resident;
    };

    const std::size_t before = count_resident();
    check(before == num_pages, "100% pages resident before eviction");

    // Evict via O_RDONLY fd using posix_fadvise(POSIX_FADV_DONTNEED).
    const std::uint64_t advised = evict_file_page_cache_span(fd, 0, total_bytes);
    check(advised == total_bytes, "advised full span");

    const std::size_t after = count_resident();
    check(after == 0, "0% pages resident after eviction on O_RDONLY fd");

    ::munmap(mapped, total_bytes);
    ::close(fd);
    std::filesystem::remove(path);
#endif
}

void test_accounting_watermarks() {
    reset_host_residency_accounting_for_test();
    set_active_host_weight_policy(HostWeightPolicy::Evict);
    check(active_host_weight_policy() == HostWeightPolicy::Evict, "active policy evict");
    record_device_weight_upload(1024ULL * 1024ULL, 1024ULL * 1024ULL);
    const HostResidencyAccounting snap = snapshot_host_residency_accounting();
    check(snap.uploaded_device_weight_bytes == 1024ULL * 1024ULL, "uploaded bytes tracked");
    check(snap.evicted_file_cache_bytes == 1024ULL * 1024ULL, "evicted bytes tracked");
    trim_host_allocator_heap();
}

} // namespace

int main() {
    test_policy_parsing();
    test_smaps_rollup_parsing();
    test_cgroup_v2_and_budget();
    test_readonly_file_page_cache_eviction();
    test_accounting_watermarks();
    std::cout << "PASS: atlas_host_weight_evictor_test\n";
    return 0;
}
