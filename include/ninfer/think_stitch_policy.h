#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer {

// Post-<think> KV/state stitching policy (--think-stitch).
enum class ThinkStitchPolicy : std::uint8_t {
    Off         = 0, // Baseline: no proactive CP_pre_think retention or background stitching.
    PreAnchor   = 1, // Keep CP_pre_think resident in VRAM and persist lazily on slot retire().
    ToolGapSpec = 2, // Preemptible background stitching of CP_pre_think + stripped A_k.
};

[[nodiscard]] inline std::uint32_t validate_specstitch_chunk_tokens(std::uint64_t value) {
    if (value < 64ULL || value > 2048ULL || (value % 64ULL) != 0ULL) {
        throw std::invalid_argument(
            "--specstitch-chunk-tokens must be a multiple of 64 in 64..2048");
    }
    return static_cast<std::uint32_t>(value);
}

[[nodiscard]] inline std::uint32_t validate_specstitch_protected_slots(std::uint64_t value) {
    if (value > 32ULL) {
        throw std::invalid_argument("--specstitch-protected-slots must be in 0..32");
    }
    return static_cast<std::uint32_t>(value);
}

[[nodiscard]] inline std::uint32_t validate_specstitch_min_tokens(std::uint64_t value) {
    if (value > 8192ULL) {
        throw std::invalid_argument("--specstitch-min-tokens must be in 0..8192");
    }
    return static_cast<std::uint32_t>(value);
}

// Reconstructs the exact post-rewrite clean turn text starting from `held.anchor`:
//   1. Preserves full post-</think> content (including both assistant prose AND <tool_call> XML).
//   2. Strips any intermediate <think>...</think> blocks inside `prompt_tail` (multi-step tool
//      loops where `held.anchor` sits at the first assistant turn after the last human query)
//      down to `<think></think>`, matching Qwen4's chat_template.jinja rewrite on the next query.
[[nodiscard]] inline std::string build_specstitch_clean_turn_text(std::string_view prompt_tail,
                                                                  std::string_view post_think_raw) {
    const auto is_ws = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    std::size_t first = 0;
    while (first < post_think_raw.size() && is_ws(static_cast<unsigned char>(post_think_raw[first]))) {
        ++first;
    }
    if (first >= post_think_raw.size()) { return {}; }
    std::string clean_answer(post_think_raw.substr(first));
    // Strip trailing `<|im_end|>` stop token (and any trailing whitespace *after* `<|im_end|>`)
    // while PRESERVING trailing whitespace inside the emitted assistant content before `<|im_end|>`
    // (e.g., fenced code blocks ending in "```\n"), because OpenAI/Anthropic clients echo
    // `message.content` verbatim into the next turn's chat template.
    constexpr std::string_view kImEnd = "<|im_end|>";
    {
        std::size_t scan = clean_answer.size();
        while (scan > 0 && is_ws(static_cast<unsigned char>(clean_answer[scan - 1]))) { --scan; }
        if (scan >= kImEnd.size() &&
            std::string_view(clean_answer.data() + scan - kImEnd.size(), kImEnd.size()) == kImEnd) {
            clean_answer.resize(scan - kImEnd.size());
            while (clean_answer.ends_with(kImEnd)) {
                clean_answer.resize(clean_answer.size() - kImEnd.size());
            }
        }
    }
    bool has_non_ws = false;
    for (unsigned char c : clean_answer) {
        if (!is_ws(c)) {
            has_non_ws = true;
            break;
        }
    }
    if (!has_non_ws) { return {}; }

    // Collapse any completed <think>...</think>\s* blocks inside prompt_tail to <think></think>.
    constexpr std::string_view kOpen  = "<think>";
    constexpr std::string_view kClose = "</think>";
    std::string stripped_tail;
    stripped_tail.reserve(prompt_tail.size());
    std::size_t pos = 0;
    while (pos < prompt_tail.size()) {
        const std::size_t open_at = prompt_tail.find(kOpen, pos);
        if (open_at == std::string_view::npos) {
            stripped_tail.append(prompt_tail.substr(pos));
            break;
        }
        const std::size_t close_at = prompt_tail.find(kClose, open_at + kOpen.size());
        if (close_at == std::string_view::npos) {
            // Trailing open `<think>` of the current turn's generation prompt: keep up to here.
            stripped_tail.append(prompt_tail.substr(pos));
            break;
        }
        stripped_tail.append(prompt_tail.substr(pos, open_at - pos));
        stripped_tail.append("<think></think>");
        std::size_t after = close_at + kClose.size();
        while (after < prompt_tail.size() && is_ws(static_cast<unsigned char>(prompt_tail[after]))) {
            ++after;
        }
        pos = after;
    }

    std::size_t tail_end = stripped_tail.size();
    while (tail_end > 0 && is_ws(static_cast<unsigned char>(stripped_tail[tail_end - 1]))) {
        --tail_end;
    }
    const std::string_view trimmed_tail(stripped_tail.data(), tail_end);
    if (trimmed_tail.ends_with(kOpen)) {
        return std::string(trimmed_tail) + "</think>" + clean_answer + "<|im_end|>\n";
    }
    return stripped_tail + "<think></think>" + clean_answer + "<|im_end|>\n";
}

// Reconstructs the post-rewrite clean turn continuation for Muse Glimmer 1.5's ATEM message
// format starting right after the prompt's trailing `<|start|>assistant`.
// A Muse assistant turn emits one or more messages separated by `<|start|>assistant`:
//   ` to=self<|message|>...reasoning...<|eom|>` (stripped by Coding Agents on the next turn)
//   ` to=<tool|user|commentary><|message|>...<|eom| or <|eot|>` (retained on the next turn)
// Returns empty string when no `to=self` reasoning message was stripped or no visible/tool
// message remains.
[[nodiscard]] inline std::string
build_muse_specstitch_clean_turn_text(std::string_view generated_text) {
    constexpr std::string_view kStartAssistant = "<|start|>assistant";
    constexpr std::string_view kMessage        = "<|message|>";

    const auto is_self_message = [&](std::string_view msg) -> bool {
        const std::size_t hdr_end = msg.find(kMessage);
        if (hdr_end == std::string_view::npos) { return false; }
        std::string_view hdr = msg.substr(0, hdr_end);
        while (!hdr.empty() && (hdr.front() == ' ' || hdr.front() == '\t' || hdr.front() == '\n' ||
                                hdr.front() == '\r')) {
            hdr.remove_prefix(1);
        }
        while (!hdr.empty() && (hdr.back() == ' ' || hdr.back() == '\t' || hdr.back() == '\n' ||
                                hdr.back() == '\r')) {
            hdr.remove_suffix(1);
        }
        return hdr == "to=self";
    };

    bool stripped_any = false;
    std::string out;
    out.reserve(generated_text.size());

    std::size_t pos = 0;
    while (pos <= generated_text.size()) {
        const std::size_t next = generated_text.find(kStartAssistant, pos);
        const std::string_view seg =
            next == std::string_view::npos ? generated_text.substr(pos)
                                           : generated_text.substr(pos, next - pos);
        if (!seg.empty()) {
            if (is_self_message(seg)) {
                stripped_any = true;
            } else {
                if (!out.empty()) { out.append(kStartAssistant); }
                out.append(seg);
            }
        }
        if (next == std::string_view::npos) { break; }
        pos = next + kStartAssistant.size();
    }
    if (!stripped_any || out.empty()) { return {}; }
    return out;
}

// Concurrency-aware auto-gating for SpecStitch (symmetric with C=1 MTP gating):
// Background tool-gap stitching targets low-concurrency interactive turns (C=1..2). Under
// saturated multi-request concurrency (>=2 other active requests or queued ingress waiting),
// skip queueing dead-end background stitch jobs to avoid stealing decode bandwidth.
[[nodiscard]] inline constexpr bool
should_enqueue_specstitch(ThinkStitchPolicy policy, std::size_t other_active_requests,
                          std::size_t queued_waiting_requests) noexcept {
    if (policy != ThinkStitchPolicy::ToolGapSpec) { return false; }
    return other_active_requests < 2U && queued_waiting_requests == 0U;
}

[[nodiscard]] inline constexpr bool
should_interleave_specstitch(std::size_t active_decode_lanes,
                             std::size_t queued_waiting_requests) noexcept {
    return active_decode_lanes == 1U && queued_waiting_requests == 0U;
}

// Concise Coding Agent tool-call payloads (e.g. a single run_grep/read_file JSON call) are
// often 16-48 tokens long after stripping reasoning; cap the minimum stitched suffix length
// to 16 tokens when the assistant turn emitted structured tool calls so both SequenceCore
// (Muse 1.5) and Qwen4ExpCore stitch tool-gap turns symmetrically.
[[nodiscard]] inline constexpr std::uint32_t
specstitch_min_suffix_tokens(std::uint32_t configured_min_tokens,
                             bool has_tool_calls) noexcept {
    return has_tool_calls ? (configured_min_tokens < 16U ? configured_min_tokens : 16U)
                          : configured_min_tokens;
}

[[nodiscard]] inline std::optional<ThinkStitchPolicy>
parse_think_stitch_policy(std::string_view value) noexcept {
    if (value == "off") { return ThinkStitchPolicy::Off; }
    if (value == "pre-anchor") { return ThinkStitchPolicy::PreAnchor; }
    if (value == "tool-gap-spec") { return ThinkStitchPolicy::ToolGapSpec; }
    return std::nullopt;
}

[[nodiscard]] inline constexpr std::string_view
think_stitch_policy_name(ThinkStitchPolicy policy) noexcept {
    switch (policy) {
    case ThinkStitchPolicy::Off: return "off";
    case ThinkStitchPolicy::PreAnchor: return "pre-anchor";
    case ThinkStitchPolicy::ToolGapSpec: return "tool-gap-spec";
    }
    return "off";
}

struct SpecStitchTelemetry {
    std::uint64_t queued_total               = 0;
    std::uint64_t completed_total            = 0;
    std::uint64_t preempted_total            = 0;
    std::uint64_t hits_total                 = 0;
    std::uint64_t miss_prefix_mismatch_total = 0;
    std::uint64_t miss_evicted_total         = 0;
    std::uint64_t miss_not_ready_total       = 0;
    std::uint64_t skipped_final_turn_total   = 0;
};

void record_specstitch_queued() noexcept;
void record_specstitch_completed() noexcept;
void record_specstitch_preempted() noexcept;
void record_specstitch_hit() noexcept;
void record_specstitch_miss_prefix_mismatch() noexcept;
void record_specstitch_miss_evicted() noexcept;
void record_specstitch_miss_not_ready() noexcept;
void record_specstitch_skipped_final_turn() noexcept;
[[nodiscard]] SpecStitchTelemetry snapshot_specstitch_telemetry() noexcept;

} // namespace ninfer
