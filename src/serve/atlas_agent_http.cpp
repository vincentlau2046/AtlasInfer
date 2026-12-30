#include "serve/atlas_agent_http.h"

#include <algorithm>
#include <filesystem>

namespace ninfer::serve {

std::shared_ptr<std::atomic<bool>> AtlasCancelRegistry::enroll(std::string request_id) {
    auto flag = std::make_shared<std::atomic<bool>>(false);
    const std::lock_guard lock(mu_);
    active_[std::move(request_id)] = flag;
    return flag;
}

bool AtlasCancelRegistry::cancel(std::string_view request_id) {
    const std::lock_guard lock(mu_);
    const auto it = active_.find(std::string(request_id));
    if (it == active_.end()) { return false; }
    it->second->store(true, std::memory_order_release);
    return true;
}

void AtlasCancelRegistry::release(std::string_view request_id) {
    const std::lock_guard lock(mu_);
    active_.erase(std::string(request_id));
}

std::uint64_t scrub_atlas_cache_dir(std::string_view dir) noexcept {
    std::uint64_t removed = 0;
    try {
        const std::filesystem::path root{std::string(dir)};
        std::error_code ec;
        if (!std::filesystem::is_directory(root, ec)) { return 0; }
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root, ec)) {
            if (ec) { break; }
            std::error_code type_ec;
            if (!entry.is_regular_file(type_ec) || type_ec) { continue; }
            std::error_code rm_ec;
            if (std::filesystem::remove(entry.path(), rm_ec) && !rm_ec) { ++removed; }
        }
    } catch (...) {}
    return removed;
}

nlohmann::json build_x_atlas_metrics_json(const GenerationOutcome& outcome,
                                          std::string_view trial_id) {
    const int prompt_tokens = std::max(0, outcome.prompt_tokens);
    const int cached_tokens =
        std::clamp(static_cast<int>(outcome.metrics.prefix_cache_hit_tokens), 0, prompt_tokens);
    const int completion_tokens = std::max(0, outcome.completion_tokens);
    const int think_tokens      = std::max(0, outcome.reasoning_tokens);
    const int answer_tokens     = std::max(0, completion_tokens - think_tokens);
    nlohmann::json j            = {
        {"ttft_ms", outcome.metrics.prompt_wall_seconds * 1000.0},
        {"decode_ms", outcome.metrics.generation_wall_seconds * 1000.0},
        {"prompt_tokens", prompt_tokens},
        {"cached_tokens", cached_tokens},
        {"completion_tokens", completion_tokens},
        {"think_tokens", think_tokens},
        {"answer_tokens", answer_tokens},
        {"kv_tier_reads",
         {{"vram_tokens", cached_tokens}, {"ram_tokens", 0}, {"nvme_tokens", 0}}},
    };
    if (!trial_id.empty()) { j["trial_id"] = std::string(trial_id); }
    return j;
}

} // namespace ninfer::serve
