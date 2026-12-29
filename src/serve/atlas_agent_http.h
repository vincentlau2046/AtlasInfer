#pragma once

#include "serve/generation_service.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace ninfer::serve {

// Thread-safe active-request cancellation registry for POST /v1/requests/{id}/cancel.
class AtlasCancelRegistry {
public:
    [[nodiscard]] std::shared_ptr<std::atomic<bool>> enroll(std::string request_id);
    [[nodiscard]] bool cancel(std::string_view request_id);
    void release(std::string_view request_id);

private:
    std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<std::atomic<bool>>> active_;
};

// Removes all entries inside /cache/ephemeral (keeping the directory itself intact).
// Returns the number of filesystem entries removed. Safe to call on SIGTERM or admin cache evict.
std::uint64_t scrub_atlas_cache_dir(std::string_view dir = "/cache/ephemeral") noexcept;

// Builds the x_atlas_metrics JSON object attached to chat completions.
[[nodiscard]] nlohmann::json build_x_atlas_metrics_json(
    const GenerationOutcome& outcome,
    std::string_view trial_id = "");

} // namespace ninfer::serve
