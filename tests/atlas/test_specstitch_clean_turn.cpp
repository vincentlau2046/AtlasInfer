#include "ninfer/think_stitch_policy.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

void test_preserves_trailing_newline_on_fenced_diff_reply() {
    const std::string tail = "<|im_start|>assistant\n<think>";
    const std::string raw  = "\n\n```diff\n--- a/x.py\n+++ b/x.py\n```\n<|im_end|>";
    const std::string got  = ninfer::build_specstitch_clean_turn_text(tail, raw);
    const std::string want =
        "<|im_start|>assistant\n<think></think>```diff\n--- a/x.py\n+++ b/x.py\n```\n<|im_end|>\n";
    require(got == want, "trailing newline inside assistant content before <|im_end|> must be "
                         "preserved; got=[" + got + "]");
}

void test_strips_im_end_and_trailing_ws_after_im_end_only() {
    const std::string tail = "<|im_start|>assistant\n<think>";
    const std::string raw  = "\nAnswer line\n<|im_end|>\n";
    const std::string got  = ninfer::build_specstitch_clean_turn_text(tail, raw);
    const std::string want = "<|im_start|>assistant\n<think></think>Answer line\n<|im_end|>\n";
    require(got == want, "should strip <|im_end|> and trailing ws after it, keeping content's "
                         "trailing newline; got=[" + got + "]");
}

void test_collapses_intermediate_think_blocks_in_prompt_tail() {
    const std::string tail =
        "<|im_start|>assistant\n<think>first thoughts</think>\n<tool_call>a</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>ok</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    const std::string raw = "\nDone.<|im_end|>";
    const std::string got = ninfer::build_specstitch_clean_turn_text(tail, raw);
    require(got.find("first thoughts") == std::string::npos,
            "intermediate think content must be collapsed");
    require(got.find("<think></think><tool_call>a</tool_call>") != std::string::npos,
            "tool_call XML must remain intact");
    require(got.ends_with("<think></think>Done.<|im_end|>\n"),
            "final clean turn must close properly; got=[" + got + "]");
}

void test_miss_attribution_and_final_turn_counters() {
    const auto before = ninfer::snapshot_specstitch_telemetry();
    ninfer::record_specstitch_miss_prefix_mismatch();
    ninfer::record_specstitch_miss_evicted();
    ninfer::record_specstitch_miss_not_ready();
    ninfer::record_specstitch_skipped_final_turn();
    const auto after = ninfer::snapshot_specstitch_telemetry();
    require(after.miss_prefix_mismatch_total == before.miss_prefix_mismatch_total + 1U,
            "miss_prefix_mismatch_total must increment");
    require(after.miss_evicted_total == before.miss_evicted_total + 1U,
            "miss_evicted_total must increment");
    require(after.miss_not_ready_total == before.miss_not_ready_total + 1U,
            "miss_not_ready_total must increment");
    require(after.skipped_final_turn_total == before.skipped_final_turn_total + 1U,
            "skipped_final_turn_total must increment");
}

void test_specstitch_concurrency_auto_gating() {
    using ninfer::ThinkStitchPolicy;
    // C=1..2 interactive with empty queue: allowed to enqueue
    require(ninfer::should_enqueue_specstitch(ThinkStitchPolicy::ToolGapSpec, 0, 0),
            "C=1 idle must enqueue SpecStitch");
    require(ninfer::should_enqueue_specstitch(ThinkStitchPolicy::ToolGapSpec, 1, 0),
            "C=2 low-load must enqueue SpecStitch");
    // C>=3 saturated or queued requests waiting: automatically bypass to avoid decode regression
    require(!ninfer::should_enqueue_specstitch(ThinkStitchPolicy::ToolGapSpec, 2, 0),
            "C>=3 saturated must auto-bypass SpecStitch enqueue");
    require(!ninfer::should_enqueue_specstitch(ThinkStitchPolicy::ToolGapSpec, 0, 1),
            "Queued foreground request must auto-bypass SpecStitch enqueue");
    require(!ninfer::should_enqueue_specstitch(ThinkStitchPolicy::Off, 0, 0),
            "Off policy must never enqueue");
    // Opportunistic interleaving only allowed when exactly 1 decode lane is active and queue empty
    require(ninfer::should_interleave_specstitch(1, 0), "1 active lane idle queue can interleave");
    require(!ninfer::should_interleave_specstitch(2, 0), "2+ active lanes must not steal decode cycles");
    require(!ninfer::should_interleave_specstitch(1, 1), "queued foreground request blocks interleave");

    // Concise tool-call suffix threshold parity between SequenceCore and Qwen4ExpCore
    require(ninfer::specstitch_min_suffix_tokens(64, false) == 64U,
            "plain text turn must keep configured min_tokens");
    require(ninfer::specstitch_min_suffix_tokens(64, true) == 16U,
            "tool-call turn must lower threshold to 16 tokens");
    require(ninfer::specstitch_min_suffix_tokens(8, true) == 8U,
            "tool-call threshold must never exceed smaller configured min_tokens");
}

void test_muse_atem_strips_to_self_and_preserves_tool_call() {
    const std::string raw =
        " to=self<|message|>Let me inspect src/foo.cpp before calling bash.<|eom|>"
        "<|start|>assistant to=bash<|message|>{\"cmd\":\"ls -la\"}<|eom|>";
    const std::string got  = ninfer::build_muse_specstitch_clean_turn_text(raw);
    const std::string want = " to=bash<|message|>{\"cmd\":\"ls -la\"}<|eom|>";
    require(got == want,
            "Muse ATEM to=self reasoning must be stripped while preserving tool call; got=[" + got +
                "]");
}

void test_muse_atem_strips_multiple_to_self_segments_in_one_turn() {
    const std::string raw =
        " to=self<|message|>Step 1 internal thought.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking files...<|eom|>"
        "<|start|>assistant to=self<|message|>Step 2 internal thought.<|eom|>"
        "<|start|>assistant to=read_file<|message|>{\"path\":\"a.h\"}<|eom|>";
    const std::string got = ninfer::build_muse_specstitch_clean_turn_text(raw);
    const std::string want =
        " to=commentary<|message|>Checking files...<|eom|>"
        "<|start|>assistant to=read_file<|message|>{\"path\":\"a.h\"}<|eom|>";
    require(got == want,
            "All Muse ATEM to=self segments must be stripped while preserving subsequent "
            "commentary and tool messages; got=[" +
                got + "]");
}

void test_muse_atem_returns_empty_when_no_to_self_or_only_reasoning() {
    const std::string no_reasoning =
        " to=bash<|message|>{\"cmd\":\"pwd\"}<|eom|>";
    require(ninfer::build_muse_specstitch_clean_turn_text(no_reasoning).empty(),
            "Turn without to=self reasoning must return empty (no rewrite needed)");

    const std::string only_reasoning =
        " to=self<|message|>Thinking without any visible output.<|eom|>";
    require(ninfer::build_muse_specstitch_clean_turn_text(only_reasoning).empty(),
            "Reasoning-only turn without visible continuation must return empty");
}

} // namespace

int main() {
    try {
        test_preserves_trailing_newline_on_fenced_diff_reply();
        test_strips_im_end_and_trailing_ws_after_im_end_only();
        test_collapses_intermediate_think_blocks_in_prompt_tail();
        test_miss_attribution_and_final_turn_counters();
        test_specstitch_concurrency_auto_gating();
        test_muse_atem_strips_to_self_and_preserves_tool_call();
        test_muse_atem_strips_multiple_to_self_segments_in_one_turn();
        test_muse_atem_returns_empty_when_no_to_self_or_only_reasoning();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << "PASS: atlas_specstitch_clean_turn_test\n";
    return 0;
}
