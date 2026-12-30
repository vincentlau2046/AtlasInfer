#include "runtime/engine/atlas/concurrency_policy.h"
#include "runtime/engine/prefill_policy.h"

#include <cstdio>
#include <cstdlib>

namespace {

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_short_warm_lead_blocks_cold_peer() {
    using ninfer::runtime::atlas::allow_prefill_peer_pack;
    // Matrix 1 C=2..8 case: 145-token warm continuation vs 56K cold prompt (2048 step).
    CHECK(!allow_prefill_peer_pack(145U, 56000U, 136U, 2048U, 2048U));
    // Step 2 (9-token tail after anchor_at) vs 56K cold prompt.
    CHECK(!allow_prefill_peer_pack(9U, 42000U, 9U, 2048U, 2048U));
    // Even if a cold prompt's next step happens to fit (e.g., before a checkpoint), do not
    // piggyback a 30K cold prompt onto a 145-token warm turn.
    CHECK(!allow_prefill_peer_pack(145U, 30000U, 145U, 1024U, 2048U));
    // Boundary: peer_remaining == 513 (> 512) is still blocked for short lead.
    CHECK(!allow_prefill_peer_pack(512U, 513U, 200U, 513U, 2048U));
}

void test_short_warm_burst_packs_together() {
    using ninfer::runtime::atlas::allow_prefill_peer_pack;
    // 8 concurrent warm turns (~145 tokens each) must still pack into one 2048 pass.
    CHECK(allow_prefill_peer_pack(145U, 145U, 145U, 145U, 2048U));
    CHECK(allow_prefill_peer_pack(145U, 120U, 1015U, 120U, 2048U));
    // Boundary: both at threshold 512 and fitting in chunk.
    CHECK(allow_prefill_peer_pack(512U, 512U, 512U, 512U, 2048U));
    // Short peer whose step exceeds remaining room does not splice when lead is short.
    CHECK(!allow_prefill_peer_pack(200U, 400U, 1800U, 400U, 2048U));
}

void test_long_lead_preserves_full_packing() {
    using ninfer::runtime::atlas::allow_prefill_peer_pack;
    // When lead itself is a long cold prompt (remaining > 512) hitting a mid-prompt
    // boundary (e.g., 1024 tokens), packing peers into the remaining chunk is allowed.
    CHECK(allow_prefill_peer_pack(10000U, 56000U, 1024U, 2048U, 2048U));
    CHECK(allow_prefill_peer_pack(513U, 56000U, 513U, 2048U, 2048U));
    // Full or zero chunk guards.
    CHECK(!allow_prefill_peer_pack(10000U, 56000U, 2048U, 2048U, 2048U));
    CHECK(!allow_prefill_peer_pack(10000U, 56000U, 0U, 100U, 0U));
}

void test_admission_pacing_limit() {
    using ninfer::runtime::atlas::admission_pacing_limit;
    // Idle or all-prefilling cold burst: unlimited (0) so all C=8 cold prompts admit together.
    CHECK(admission_pacing_limit(0U, 0U) == 0U);
    // Active decoding streams present: pace to 1 admission per loop iteration to prevent
    // stacked retire/restore freezes across active decode streams.
    CHECK(admission_pacing_limit(0U, 1U) == 1U);
    CHECK(admission_pacing_limit(0U, 7U) == 1U);
    // Explicit user override (--admission-batch) always wins.
    CHECK(admission_pacing_limit(4U, 0U) == 4U);
    CHECK(admission_pacing_limit(4U, 7U) == 4U);
    CHECK(admission_pacing_limit(1U, 0U) == 1U);
}

void test_superseded_endpoint_suppression() {
    using ninfer::runtime::atlas::is_redundant_disk_endpoint;
    using ninfer::runtime::atlas::should_store_superseded_endpoint;
    // Raw PrivateEndpoint superseded by anchored > live must not trigger D2H/SSD amplification.
    CHECK(!should_store_superseded_endpoint(false));
    // Stitched clean SpecStitch prefix must still be persisted.
    CHECK(should_store_superseded_endpoint(true));

    // Zero-hit PrivateEndpoint within 1024 tokens and >=90% covered by a persisted anchor is
    // redundant on the NVMe disk tier.
    CHECK(is_redundant_disk_endpoint(true, 0U, 0U, 22592U, 22528U));
    CHECK(is_redundant_disk_endpoint(true, 0U, 0U, 56741U, 56641U));
    // Non-endpoint (TurnClosure/SharedPrefix), hot/forked endpoints, or uncovered endpoints MUST spill.
    CHECK(!is_redundant_disk_endpoint(false, 0U, 0U, 22592U, 22528U));
    CHECK(!is_redundant_disk_endpoint(true, 1U, 0U, 22592U, 22528U));
    CHECK(!is_redundant_disk_endpoint(true, 0U, 1U, 22592U, 22528U));
    CHECK(!is_redundant_disk_endpoint(true, 0U, 0U, 22592U, 0U));
    CHECK(!is_redundant_disk_endpoint(true, 0U, 0U, 22592U, 20000U)); // tail > 1024
    CHECK(!is_redundant_disk_endpoint(true, 0U, 0U, 500U, 400U));     // <90% covered
}

void test_prefill_priority_aging_prevents_starvation() {
    using ninfer::runtime::PrefillPriority;
    using ninfer::runtime::kPrefillMaxSkip;
    using ninfer::runtime::prefill_delay;

    // Normally a short warm prompt (18 tokens left) runs ahead of a long cold prompt (17,693 left).
    const auto cold_fresh = PrefillPriority::prompt(19207U, 1514U, 6U, 0U);
    const auto warm_new   = PrefillPriority::prompt(20094U, 20076U, 42U, 0U);
    CHECK(warm_new < cold_fresh);

    // Once the cold prompt has been skipped kPrefillMaxSkip times, aging overrides SRPT so it
    // cannot starve indefinitely behind steady warm coding-agent turns.
    const auto cold_starved = PrefillPriority::prompt(19207U, 1514U, 6U, kPrefillMaxSkip);
    CHECK(cold_starved < warm_new);
    // Among two starved prompts, the more skipped one goes first.
    const auto cold_more_starved = PrefillPriority::prompt(19207U, 1514U, 7U, kPrefillMaxSkip + 2U);
    CHECK(cold_more_starved < cold_starved);

    // Packed prefill debt math: packing 2048 tokens alongside a 128-token lead charges 30 extra rounds.
    CHECK(prefill_delay(32U, 2048U, 128U) == 2U);
    CHECK(prefill_delay(32U, 2048U, 2048U) == 32U);
    CHECK(prefill_delay(32U, 2048U, 2048U) - prefill_delay(32U, 2048U, 128U) == 30U);
}

} // namespace

int main() {
    test_short_warm_lead_blocks_cold_peer();
    test_short_warm_burst_packs_together();
    test_long_lead_preserves_full_packing();
    test_admission_pacing_limit();
    test_superseded_endpoint_suppression();
    test_prefill_priority_aging_prevents_starvation();
    std::printf("PASS: atlas_concurrency_policy_test (6 groups)\n");
    return 0;
}
