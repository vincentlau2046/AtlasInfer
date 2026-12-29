#include "models/qwen4_exp/kv_page_allocator.h"

#include "core/device_buffer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::models::qwen4_exp::KvPageAllocator;

void require(bool cond, const std::string& msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

void test_allocator_basic_and_cow_invariants() {
    KvPageAllocator alloc(8);
    require(alloc.total_pages() == 8 && alloc.free_pages() == 8 && alloc.used_pages() == 0,
            "initial allocator counts wrong");

    // Sequential initial allocation 0..7
    std::vector<std::int32_t> pages;
    for (int i = 0; i < 8; ++i) {
        const std::int32_t p = alloc.allocate();
        require(p == i && alloc.ref_count(p) == 1 && !alloc.is_shared(p),
                "allocated page id or ref_count mismatch");
        pages.push_back(p);
    }
    require(alloc.allocate() == -1, "exhausted allocator must return -1");
    require(alloc.free_pages() == 0 && alloc.used_pages() == 8, "used/free mismatch at full");

    // Pinning marks page shared (triggers CoW on write)
    alloc.pin(pages[2]);
    require(alloc.ref_count(pages[2]) == 2 && alloc.is_shared(pages[2]),
            "pin did not increment ref_count");
    require(!alloc.unpin(pages[2]), "unpin from ref_count 2 must not free page");
    require(alloc.ref_count(pages[2]) == 1 && !alloc.is_shared(pages[2]),
            "unpin from ref_count 2 did not leave ref_count 1");

    // Unpinning last reference frees the page
    require(alloc.unpin(pages[2]), "unpin from ref_count 1 must free page");
    require(alloc.free_pages() == 1 && alloc.ref_count(pages[2]) == 0,
            "freed page not returned to free list");

    // Unpin remaining pages and confirm zero leak
    for (int i = 0; i < 8; ++i) {
        if (i == 2) { continue; }
        require(alloc.unpin(pages[i]), "remaining page failed to free");
    }
    require(alloc.free_pages() == 8 && alloc.used_pages() == 0, "page leak detected");
}

void test_allocator_randomized_churn_zero_leak() {
    constexpr std::uint32_t kTotalPages = 64;
    constexpr std::size_t kSlots        = 8;
    KvPageAllocator alloc(kTotalPages);
    std::array<std::vector<std::int32_t>, kSlots> slot_pages;
    std::mt19937 rng(20261223U);

    for (int step = 0; step < 4000; ++step) {
        const std::size_t s = rng() % kSlots;
        const int op        = static_cast<int>(rng() % 4);
        if (op == 0) {
            // Allocate a new private page for slot s
            const std::int32_t p = alloc.allocate();
            if (p >= 0) { slot_pages[s].push_back(p); }
        } else if (op == 1) {
            // Share prefix pages from another slot s2 into slot s (zero-copy pin)
            const std::size_t s2 = rng() % kSlots;
            if (s2 != s && !slot_pages[s2].empty()) {
                for (std::int32_t p : slot_pages[s]) { alloc.unpin(p); }
                slot_pages[s].clear();
                for (std::int32_t p : slot_pages[s2]) {
                    alloc.pin(p);
                    slot_pages[s].push_back(p);
                }
            }
        } else if (op == 2 && !slot_pages[s].empty()) {
            // Copy-on-Write tail page of slot s if shared
            std::int32_t& tail = slot_pages[s].back();
            if (alloc.is_shared(tail)) {
                const std::int32_t fresh = alloc.allocate();
                if (fresh >= 0) {
                    alloc.unpin(tail);
                    tail = fresh;
                }
            }
        } else if (op == 3) {
            // Cancel / reset slot s
            for (std::int32_t p : slot_pages[s]) { alloc.unpin(p); }
            slot_pages[s].clear();
        }
    }

    // Drain all slots: must return 100% of physical pages with zero leaks
    for (std::size_t s = 0; s < kSlots; ++s) {
        for (std::int32_t p : slot_pages[s]) { alloc.unpin(p); }
        slot_pages[s].clear();
    }
    require(alloc.free_pages() == kTotalPages && alloc.used_pages() == 0,
            "randomized churn leaked physical KV pages");
}

int test_gpu_cow_and_anchor_invalidation() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::cout << "SKIP: no physical CUDA device available for GPU CoW test (exit 77)\n";
        return 77;
    }

    // Verify that invalidating a reused physical page's anchor_page_to_slot entry with
    // cudaMemsetAsync(..., 0xFF, 4) produces exact -1 (int32_t) on the device.
    constexpr std::int32_t kPages = 16;
    ninfer::DeviceBuffer page_to_slot(std::size_t(kPages) * sizeof(std::int32_t));
    std::vector<std::int32_t> host_init(kPages, 7);
    page_to_slot.copy_from_host(host_init.data(), host_init.size() * sizeof(std::int32_t));

    // Invalidate physical page 5 (simulating page recycle after ref_count drops to 0)
    auto* dev_i32 = static_cast<std::int32_t*>(page_to_slot.p);
    if (cudaMemsetAsync(dev_i32 + 5, 0xFF, sizeof(std::int32_t), nullptr) != cudaSuccess) {
        throw std::runtime_error("cudaMemsetAsync failed on anchor page_to_slot invalidation");
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        throw std::runtime_error("cudaDeviceSynchronize failed");
    }
    std::vector<std::int32_t> host_after(kPages, 0);
    page_to_slot.copy_to_host(host_after.data(), host_after.size() * sizeof(std::int32_t));
    for (int i = 0; i < kPages; ++i) {
        const std::int32_t expected = (i == 5) ? -1 : 7;
        require(host_after[i] == expected,
                "anchor page_to_slot invalidation corrupted neighbor or failed to write -1");
    }
    return 0;
}

} // namespace

int main() {
    try {
        test_allocator_basic_and_cow_invariants();
        test_allocator_randomized_churn_zero_leak();
        const int gpu_rc = test_gpu_cow_and_anchor_invalidation();
        if (gpu_rc == 77) { return 77; }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << "PASS: atlas_qwen4_shared_kv_pool_test\n";
    return 0;
}
