#pragma once

// Unified Cgroup host-cache Page-Ownership Lower Bound advisor shared by both SequenceCore and
// Qwen4ExpCore so host-cache sizing telemetry and diagnostic warnings never drift between families.

#include "ninfer/storage_io_telemetry.h"
#include "runtime/engine/diagnostics.h"

#include <cstdint>

namespace ninfer::runtime::atlas {

inline void publish_host_cache_advisory(std::uint64_t budget_bytes,
                                        std::uint64_t single_checkpoint_bytes, bool has_disk_tier,
                                        const DiagnosticObserver& diagnostics) {
    record_storage_host_cache_config(budget_bytes, single_checkpoint_bytes);
    if (budget_bytes == 0 || !has_disk_tier) { return; }
    const auto bound =
        compute_page_ownership_bound(budget_bytes, single_checkpoint_bytes, single_checkpoint_bytes);
    if (bound.advisory == "healthy") { return; }
    publish_diagnostic(
        diagnostics, DiagnosticLevel::Warning,
        "host cache (%llu MiB) is %.*s for full-context checkpoint (%llu MiB; "
        "recommended >= %llu MiB, B_sync >= %llu MiB)",
        static_cast<unsigned long long>(budget_bytes >> 20U),
        static_cast<int>(bound.advisory.size()), bound.advisory.data(),
        static_cast<unsigned long long>(single_checkpoint_bytes >> 20U),
        static_cast<unsigned long long>(bound.recommended_min_bytes >> 20U),
        static_cast<unsigned long long>(bound.sync_wait_lower_bound_bytes >> 20U));
}

} // namespace ninfer::runtime::atlas
