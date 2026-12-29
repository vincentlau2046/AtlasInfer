#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4_exp {

// Deterministic O(1) physical KV page-bundle allocator with reference counting for Copy-on-Write
// (CoW) sharing across concurrent Qwen4Exp sequences and VRAM prefix-tree snapshots.
//
// All QSA layers (and optional MTP block) on a device share the same logical-to-physical page ID
// mapping lockstep, so one KvPageAllocator governs the entire device's physical page pool.
class KvPageAllocator {
public:
    KvPageAllocator() = default;

    explicit KvPageAllocator(std::uint32_t total_pages) { reset(total_pages); }

    void reset(std::uint32_t total_pages) {
        total_pages_ = total_pages;
        ref_counts_.assign(total_pages, 0U);
        free_list_.clear();
        free_list_.reserve(total_pages);
        // Push in reverse order so initial allocations hand out 0, 1, 2, ... sequentially.
        for (std::uint32_t i = total_pages; i > 0U; --i) {
            free_list_.push_back(static_cast<std::int32_t>(i - 1U));
        }
    }

    // Allocates a free physical page with ref_count == 1, or returns -1 if exhausted.
    [[nodiscard]] std::int32_t allocate() noexcept {
        if (free_list_.empty()) { return -1; }
        const std::int32_t page = free_list_.back();
        free_list_.pop_back();
        ref_counts_[static_cast<std::size_t>(page)] = 1U;
        return page;
    }

    // Increments ref_count on an already-allocated physical page.
    void pin(std::int32_t page) {
        if (page < 0 || static_cast<std::uint32_t>(page) >= total_pages_) {
            throw std::out_of_range("KvPageAllocator::pin: physical page out of range");
        }
        auto& rc = ref_counts_[static_cast<std::size_t>(page)];
        if (rc == 0U) {
            throw std::logic_error("KvPageAllocator::pin: cannot pin a free physical page");
        }
        ++rc;
    }

    // Decrements ref_count; returns true if the page reached ref_count == 0 and returned to the
    // free list.
    bool unpin(std::int32_t page) noexcept {
        if (page < 0 || static_cast<std::uint32_t>(page) >= total_pages_) { return false; }
        auto& rc = ref_counts_[static_cast<std::size_t>(page)];
        if (rc == 0U) { return false; }
        if (--rc == 0U) {
            free_list_.push_back(page);
            return true;
        }
        return false;
    }

    [[nodiscard]] std::uint32_t ref_count(std::int32_t page) const noexcept {
        if (page < 0 || static_cast<std::uint32_t>(page) >= total_pages_) { return 0U; }
        return ref_counts_[static_cast<std::size_t>(page)];
    }

    [[nodiscard]] bool is_shared(std::int32_t page) const noexcept { return ref_count(page) > 1U; }

    [[nodiscard]] std::uint32_t total_pages() const noexcept { return total_pages_; }

    [[nodiscard]] std::uint32_t free_pages() const noexcept {
        return static_cast<std::uint32_t>(free_list_.size());
    }

    [[nodiscard]] std::uint32_t used_pages() const noexcept { return total_pages_ - free_pages(); }

private:
    std::uint32_t total_pages_ = 0;
    std::vector<std::uint32_t> ref_counts_;
    std::vector<std::int32_t> free_list_;
};

} // namespace ninfer::models::qwen4_exp
