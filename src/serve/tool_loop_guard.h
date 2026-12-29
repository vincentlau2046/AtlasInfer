#pragma once

#include "serve/request.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {

[[nodiscard]] inline std::uint32_t validate_tool_loop_guard(std::uint64_t value) {
    if (value > 64ULL) {
        throw std::invalid_argument("--tool-loop-guard must be in 0..64");
    }
    return static_cast<std::uint32_t>(value);
}

inline std::atomic<std::uint64_t>& tool_loop_guard_counter() noexcept {
    static std::atomic<std::uint64_t> counter{0};
    return counter;
}

inline void record_tool_loop_guarded() noexcept {
    tool_loop_guard_counter().fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] inline std::uint64_t snapshot_tool_loop_guarded_total() noexcept {
    return tool_loop_guard_counter().load(std::memory_order_relaxed);
}

[[nodiscard]] inline std::string canonicalize_json_whitespace(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    bool in_string = false;
    bool escaped   = false;
    for (const unsigned char ch : raw) {
        if (in_string) {
            out.push_back(static_cast<char>(ch));
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
        } else {
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') { continue; }
            if (ch == '"') { in_string = true; }
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

// Canonicalizes a JSON arguments payload by stripping non-string whitespace and sorting top-level
// object keys lexicographically so key-order permutations produce identical signatures while
// string-literal internal whitespace stays verbatim.
[[nodiscard]] inline std::string canonicalize_json_args(std::string_view raw) {
    const std::string compact = canonicalize_json_whitespace(raw);
    if (compact.size() < 2 || compact.front() != '{' || compact.back() != '}') { return compact; }
    std::vector<std::pair<std::string, std::string>> fields;
    std::size_t i = 1;
    const std::size_t end = compact.size() - 1;
    while (i < end) {
        if (compact[i] != '"') { return compact; } // Not a simple JSON object; keep compact form.
        std::size_t kstart = i++;
        bool esc           = false;
        while (i < end) {
            const char c = compact[i++];
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                break;
            }
        }
        if (i >= end || compact[i] != ':') { return compact; }
        std::string key = compact.substr(kstart, i - kstart);
        ++i; // skip ':'
        const std::size_t vstart = i;
        int depth                = 0;
        bool in_str              = false;
        esc                      = false;
        while (i < end) {
            const char c = compact[i];
            if (in_str) {
                if (esc) {
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    in_str = false;
                }
            } else {
                if (c == '"') {
                    in_str = true;
                } else if (c == '{' || c == '[') {
                    ++depth;
                } else if (c == '}' || c == ']') {
                    --depth;
                } else if (c == ',' && depth == 0) {
                    break;
                }
            }
            ++i;
        }
        fields.emplace_back(std::move(key), compact.substr(vstart, i - vstart));
        if (i < end && compact[i] == ',') { ++i; }
    }
    std::sort(fields.begin(), fields.end());
    std::string sorted = "{";
    for (std::size_t f = 0; f < fields.size(); ++f) {
        if (f > 0) { sorted.push_back(','); }
        sorted += fields[f].first;
        sorted.push_back(':');
        sorted += fields[f].second;
    }
    sorted.push_back('}');
    return sorted;
}

[[nodiscard]] inline std::string canonicalize_tool_calls_signature(const ChatTurn& turn) {
    if (turn.role != ChatRole::Assistant || turn.tool_calls.empty()) { return {}; }
    std::string sig;
    bool has_valid = false;
    for (std::size_t i = 0; i < turn.tool_calls.size(); ++i) {
        const auto& tc = turn.tool_calls[i];
        if (tc.name.empty() && tc.arguments_json.empty()) { continue; }
        has_valid = true;
        if (!sig.empty()) { sig.push_back('\x1e'); }
        sig += tc.name;
        sig.push_back('\x1f');
        sig += canonicalize_json_args(tc.arguments_json);
    }
    return has_valid ? sig : std::string{};
}

// Counts consecutive trailing identical assistant tool-call turns within the current tool loop
// (stopping as soon as a User or System message or a distinct tool call is encountered).
[[nodiscard]] inline std::uint32_t
count_trailing_identical_tool_turns(std::span<const ChatTurn> messages) {
    std::string expected;
    std::uint32_t streak = 0;
    for (std::size_t i = messages.size(); i-- > 0;) {
        const ChatTurn& turn = messages[i];
        if (turn.role == ChatRole::Tool) { continue; }
        if (turn.role == ChatRole::User || turn.role == ChatRole::System ||
            turn.role == ChatRole::Developer) {
            break;
        }
        const std::string sig = canonicalize_tool_calls_signature(turn);
        if (sig.empty()) { break; }
        if (expected.empty()) {
            expected = sig;
            streak   = 1;
        } else if (sig == expected) {
            ++streak;
        } else {
            break;
        }
    }
    return streak;
}

// When `threshold > 0` and the trailing tool-call loop has repeated the exact same
// (tool_name, canonical_args) at least `threshold` consecutive times (Qwen4 Issue #16 polling
// pathology), appends a deterministic convergence directive to the trailing Tool turn and returns
// true. Non-repetitive tool sequences are untouched.
[[nodiscard]] inline bool apply_tool_loop_guard(std::vector<ChatTurn>& messages,
                                                std::uint32_t threshold) {
    if (threshold == 0U || messages.empty()) { return false; }
    if (messages.back().role != ChatRole::Tool) { return false; }
    const std::uint32_t streak = count_trailing_identical_tool_turns(messages);
    if (streak < threshold) { return false; }
    const std::string directive =
        "\n\n[AtlasInfer Tool Loop Guard: identical tool call repeated " + std::to_string(streak) +
        " consecutive times; stop polling, synthesize your findings, and conclude or choose a "
        "different action.]";
    if (!messages.back().content.empty() && messages.back().content.back().kind == ContentKind::Text) {
        messages.back().content.back().text += directive;
    } else {
        ContentPart part;
        part.kind = ContentKind::Text;
        part.text = directive;
        messages.back().content.push_back(std::move(part));
    }
    record_tool_loop_guarded();
    return true;
}

} // namespace ninfer::serve
