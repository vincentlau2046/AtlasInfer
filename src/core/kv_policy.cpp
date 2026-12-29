#include "ninfer/kv_policy.h"

#include <mutex>
#include <utility>

namespace ninfer {
namespace {

struct Registry {
    std::mutex mu;
    const void* owner = nullptr;
    std::function<KvAnchorTelemetry()> provider;
};

Registry& registry() {
    static Registry instance;
    return instance;
}

} // namespace

void register_kv_anchor_telemetry_source(const void* owner,
                                         std::function<KvAnchorTelemetry()> provider) noexcept {
    std::lock_guard<std::mutex> lock(registry().mu);
    registry().owner    = owner;
    registry().provider = std::move(provider);
}

void clear_kv_anchor_telemetry_source(const void* owner) noexcept {
    std::lock_guard<std::mutex> lock(registry().mu);
    if (registry().owner == owner) {
        registry().owner    = nullptr;
        registry().provider = nullptr;
    }
}

KvAnchorTelemetry snapshot_kv_anchor_telemetry() noexcept {
    std::function<KvAnchorTelemetry()> fn;
    {
        std::lock_guard<std::mutex> lock(registry().mu);
        fn = registry().provider;
    }
    if (!fn) { return KvAnchorTelemetry{}; }
    try {
        return fn();
    } catch (...) {
        return KvAnchorTelemetry{};
    }
}

} // namespace ninfer
