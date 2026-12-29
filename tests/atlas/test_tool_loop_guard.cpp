#include "serve/tool_loop_guard.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::ChatRole;
using ninfer::serve::ChatTurn;
using ninfer::serve::ContentKind;
using ninfer::serve::ContentPart;
using ninfer::serve::ToolCall;

void require(bool cond, const std::string& msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

ChatTurn make_text_turn(ChatRole role, std::string text) {
    ChatTurn t;
    t.role = role;
    ContentPart p;
    p.kind = ContentKind::Text;
    p.text = std::move(text);
    t.content.push_back(std::move(p));
    return t;
}

ChatTurn make_tool_call_turn(std::string name, std::string args_json) {
    ChatTurn t;
    t.role = ChatRole::Assistant;
    ToolCall tc;
    tc.id             = "call_1";
    tc.name           = std::move(name);
    tc.arguments_json = std::move(args_json);
    t.tool_calls.push_back(std::move(tc));
    return t;
}

void test_detects_four_identical_polling_calls() {
    std::vector<ChatTurn> msgs;
    msgs.push_back(make_text_turn(ChatRole::User, "Wait for background job and summarize."));
    for (int i = 0; i < 4; ++i) {
        msgs.push_back(make_tool_call_turn(
            "Bash", i % 2 == 0 ? "{\"command\": \"ps aux\"}" : "{ \"command\":\"ps aux\" }"));
        msgs.push_back(make_text_turn(ChatRole::Tool, "still running..."));
    }
    require(ninfer::serve::count_trailing_identical_tool_turns(msgs) == 4U,
            "expected streak == 4 across whitespace-equivalent identical tool calls");
    const auto before = ninfer::serve::snapshot_tool_loop_guarded_total();
    require(ninfer::serve::apply_tool_loop_guard(msgs, 4U),
            "expected loop guard to trigger at threshold == 4");
    require(ninfer::serve::snapshot_tool_loop_guarded_total() == before + 1U,
            "expected guarded telemetry counter to increment");
    require(msgs.back().content.back().text.find("Tool Loop Guard") != std::string::npos,
            "expected convergence directive appended to trailing Tool turn");
}

void test_ignores_distinct_tool_calls() {
    std::vector<ChatTurn> msgs;
    msgs.push_back(make_text_turn(ChatRole::User, "Inspect four files."));
    for (int i = 0; i < 4; ++i) {
        msgs.push_back(
            make_tool_call_turn("Read", "{\"path\": \"file_" + std::to_string(i) + ".py\"}"));
        msgs.push_back(make_text_turn(ChatRole::Tool, "def f(): pass"));
    }
    require(ninfer::serve::count_trailing_identical_tool_turns(msgs) == 1U,
            "distinct file paths must have streak == 1");
    require(!ninfer::serve::apply_tool_loop_guard(msgs, 4U),
            "loop guard must NOT trigger on distinct tool arguments");
}

void test_preserves_whitespace_inside_json_string_literals() {
    std::vector<ChatTurn> msgs;
    msgs.push_back(make_text_turn(ChatRole::User, "Run commands with distinct spacing."));
    msgs.push_back(make_tool_call_turn("Bash", "{\"cmd\": \"echo a  b\"}"));
    msgs.push_back(make_text_turn(ChatRole::Tool, "a  b"));
    msgs.push_back(make_tool_call_turn("Bash", "{\"cmd\": \"echo ab\"}"));
    msgs.push_back(make_text_turn(ChatRole::Tool, "ab"));
    require(ninfer::serve::count_trailing_identical_tool_turns(msgs) == 1U,
            "whitespace inside JSON string literals must NOT be stripped");
    require(!ninfer::serve::apply_tool_loop_guard(msgs, 2U),
            "distinct string literals differing only by internal spaces must not collide");
}

void test_json_key_permutation_canonicalizes_identically() {
    std::vector<ChatTurn> msgs;
    msgs.push_back(make_text_turn(ChatRole::User, "Poll status."));
    msgs.push_back(make_tool_call_turn("Bash", "{\"cmd\": \"ps  aux\", \"timeout\": 5}"));
    msgs.push_back(make_text_turn(ChatRole::Tool, "running"));
    msgs.push_back(make_tool_call_turn("Bash", "{\"timeout\":5,\"cmd\":\"ps  aux\"}"));
    msgs.push_back(make_text_turn(ChatRole::Tool, "running"));
    require(ninfer::serve::count_trailing_identical_tool_turns(msgs) == 2U,
            "top-level JSON key permutations must canonicalize identically");

    // Different internal whitespace inside string value still stays distinct
    msgs.push_back(make_tool_call_turn("Bash", "{\"timeout\":5,\"cmd\":\"ps aux\"}"));
    msgs.push_back(make_text_turn(ChatRole::Tool, "running"));
    require(ninfer::serve::count_trailing_identical_tool_turns(msgs) == 1U,
            "string value internal space difference must break streak");
}

} // namespace

int main() {
    try {
        test_detects_four_identical_polling_calls();
        test_ignores_distinct_tool_calls();
        test_preserves_whitespace_inside_json_string_literals();
        test_json_key_permutation_canonicalizes_identically();
        require(ninfer::serve::validate_tool_loop_guard(0) == 0U, "0 disables guard");
        require(ninfer::serve::validate_tool_loop_guard(4) == 4U, "4 valid");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << "PASS: atlas_tool_loop_guard_test\n";
    return 0;
}
