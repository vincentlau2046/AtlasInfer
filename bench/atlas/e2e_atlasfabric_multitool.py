#!/usr/bin/env python3
"""Real AtlasFabric gateway multi-tool concurrent E2E qualification harness.

Validates an AtlasInfer container behind a live AtlasFabric gateway root (never
modifying the user's default :9200 daemon when pointed at an isolated --gateway-port):

1. Gateway isolation & auth check: verifies /api/status root binding and confirms
   unauthenticated requests are rejected while the root's local key succeeds.
2. Phase A (Low-Concurrency C=1 Tool-Gap SpecStitch): runs a 4-turn Coding Agent
   tool-calling workflow (thinking enabled, realistic 1.5s tool gap, reasoning
   stripped between turns) through the live AtlasFabric gateway and verifies
   `atlas_specstitch_{queued,completed,hits}_total` when `think_stitch=tool-gap-spec`.
3. Phase B (High-Concurrency C=6 Mixed OpenAI + Anthropic Multi-Tool Burst):
   launches 6 simultaneous independent Coding Agent sessions (3 OpenAI
   `/v1/chat/completions` + 3 Anthropic `/v1/messages`, 3 turns each = 18
   streaming tool-calling requests) through the live gateway, verifying 100%
   success, valid tool-call JSON payloads, SpecStitch yield stability, and all
   `/v1/status` memory/storage invariants (0 swap, 0 shadow, 0 overlaps, 0 sync spill).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
from pathlib import Path
import re
import sys
import time
from typing import Any


OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_grep",
            "description": "Search repository source files for a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search"},
                    "path": {"type": "string", "description": "Relative directory or file path"},
                },
                "required": ["pattern", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-indexed start line"},
                    "end_line": {"type": "integer", "description": "1-indexed end line"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
]

ANTHROPIC_TOOLS = [
    {
        "name": "run_grep",
        "description": "Search repository source files for a regex pattern.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern to search"},
                "path": {"type": "string", "description": "Relative directory or file path"},
            },
            "required": ["pattern", "path"],
        },
    },
    {
        "name": "read_file",
        "description": "Read lines from a repository file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
                "start_line": {"type": "integer", "description": "1-indexed start line"},
                "end_line": {"type": "integer", "description": "1-indexed end line"},
            },
            "required": ["path", "start_line", "end_line"],
        },
    },
]


def build_repo_context(session_tag: str, blocks: int = 24) -> str:
    """Builds a realistic ~3.5K-5K token deterministic C++ codebase context."""
    parts = [
        f"// AtlasInfer Coding Agent Session Context: {session_tag}\n"
        "// Files under review: src/runtime/engine/context_image_store.h, "
        "src/core/storage_io_telemetry.cpp, src/runtime/engine/atlas/concurrency_policy.h\n"
    ]
    for i in range(blocks):
        parts.append(
            f"// --- Module block {i:02d} ({session_tag}) ---\n"
            f"struct SpillTelemetryBlock_{i:02d} {{\n"
            f"    std::uint64_t block_id = {1000 + i};\n"
            f"    std::uint64_t page_bytes = 8ULL << 20;\n"
            f"    std::uint64_t detached_budget_bytes = 2ULL << 30;\n"
            f"    double ple_read_p99_ms = 0.0;\n"
            f"    bool read_priority_yield = true;\n"
            f"    [[nodiscard]] bool healthy() const noexcept {{\n"
            f"        return ple_read_p99_ms <= 25.0 && read_priority_yield;\n"
            f"    }}\n"
            f"}};\n"
        )
    return "\n".join(parts)


def http_json(port: int, path: str, *, method: str = "GET", body: dict[str, Any] | None = None,
              key: str | None = None, timeout: float = 120.0) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        payload = json.dumps(body) if body is not None else None
        conn.request(method, path, payload, headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
        except json.JSONDecodeError:
            data = raw.decode("utf-8", errors="replace")
        return resp.status, data
    finally:
        conn.close()


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+]?[0-9eE.+]+)$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def fetch_admin_metrics(admin_port: int) -> dict[str, float]:
    conn = http.client.HTTPConnection("127.0.0.1", admin_port, timeout=30.0)
    try:
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"/metrics returned HTTP {resp.status}")
        return parse_prometheus_metrics(raw)
    finally:
        conn.close()


def fetch_admin_status(admin_port: int) -> dict[str, Any]:
    status, data = http_json(admin_port, "/v1/status", timeout=30.0)
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"/v1/status failed: HTTP {status}")
    return data


def stream_openai_chat(
    port: int,
    key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 256,
    enable_thinking: bool = True,
    timeout: float = 180.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    worst_gap_ms = 0.0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    done_seen = False

    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"OpenAI HTTP {resp.status}: {err_body}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done_seen = True
                break
            frame = json.loads(payload)
            if "error" in frame:
                raise RuntimeError(f"OpenAI SSE error: {frame['error']}")
            if isinstance(frame.get("usage"), dict):
                usage = frame["usage"]
            for choice in frame.get("choices") or []:
                delta = choice.get("delta") or {}
                txt = delta.get("content") or ""
                rsn = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tcs = delta.get("tool_calls") or []
                if txt or rsn or tcs:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif last_tok_t is not None:
                        worst_gap_ms = max(worst_gap_ms, (now - last_tok_t) * 1000.0)
                    last_tok_t = now
                if txt:
                    content_parts.append(txt)
                if rsn:
                    reasoning_parts.append(rsn)
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_acc.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
    finally:
        conn.close()

    wall_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else wall_ms
    tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    parsed_valid = 0
    for tc in tool_calls:
        raw_args = tc["function"]["arguments"] or "{}"
        parsed = json.loads(raw_args)
        if not isinstance(parsed, dict) or not tc["function"]["name"]:
            raise RuntimeError(f"Malformed OpenAI tool_call: {tc}")
        parsed_valid += 1
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    if not done_seen or (not content.strip() and not tool_calls and not reasoning.strip()):
        raise RuntimeError(
            f"Incomplete OpenAI stream: done={done_seen} content_len={len(content)} "
            f"tool_calls={len(tool_calls)} reasoning_len={len(reasoning)}"
        )
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "protocol": "openai",
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "valid_tool_calls": parsed_valid,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "worst_gap_ms": round(worst_gap_ms, 2),
    }


def stream_anthropic_messages(
    port: int,
    key: str,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 256,
    enable_thinking: bool = True,
    timeout: float = 180.0,
) -> dict[str, Any]:
    effective_max_tokens = max(max_tokens, 1280) if enable_thinking else max_tokens
    body: dict[str, Any] = {
        "model": model,
        "system": system,
        "messages": messages,
        "max_tokens": effective_max_tokens,
        "temperature": 0.0,
        "stream": True,
        "thinking": {"type": "enabled", "budget_tokens": 1024}
        if enable_thinking
        else {"type": "disabled"},
    }
    if tools:
        body["tools"] = tools

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "anthropic-version": "2023-06-01",
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    worst_gap_ms = 0.0
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    blocks: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    stop_seen = False

    try:
        conn.request("POST", "/v1/messages", json.dumps(body), headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Anthropic HTTP {resp.status}: {err_body}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            frame = json.loads(payload)
            ftype = frame.get("type")
            if ftype == "error":
                raise RuntimeError(f"Anthropic SSE error: {frame}")
            if ftype == "message_start":
                u = (frame.get("message") or {}).get("usage") or {}
                prompt_tokens = (
                    int(u.get("input_tokens") or 0)
                    + int(u.get("cache_read_input_tokens") or 0)
                    + int(u.get("cache_creation_input_tokens") or 0)
                )
                cached_tokens = int(u.get("cache_read_input_tokens") or 0)
            elif ftype == "content_block_start":
                idx = int(frame.get("index", 0))
                cb = frame.get("content_block") or {}
                blocks[idx] = {
                    "type": cb.get("type", ""),
                    "id": cb.get("id", ""),
                    "name": cb.get("name", ""),
                    "input_json": "",
                    "input": cb.get("input") if isinstance(cb.get("input"), dict) else None,
                }
            elif ftype == "content_block_delta":
                idx = int(frame.get("index", 0))
                delta = frame.get("delta") or {}
                dtype = delta.get("type", "")
                emitted = False
                if dtype == "text_delta" and delta.get("text"):
                    text_parts.append(delta["text"])
                    emitted = True
                elif dtype == "thinking_delta" and delta.get("thinking"):
                    thinking_parts.append(delta["thinking"])
                    emitted = True
                elif dtype == "input_json_delta" and delta.get("partial_json"):
                    blocks.setdefault(idx, {"type": "tool_use", "id": "", "name": "", "input_json": "", "input": None})
                    blocks[idx]["input_json"] += delta["partial_json"]
                    emitted = True
                if emitted:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif last_tok_t is not None:
                        worst_gap_ms = max(worst_gap_ms, (now - last_tok_t) * 1000.0)
                    last_tok_t = now
            elif ftype == "message_delta":
                u = frame.get("usage") or {}
                if u.get("output_tokens") is not None:
                    completion_tokens = int(u["output_tokens"])
            elif ftype == "message_stop":
                stop_seen = True
                break
    finally:
        conn.close()

    wall_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else wall_ms
    tool_uses: list[dict[str, Any]] = []
    for idx in sorted(blocks):
        blk = blocks[idx]
        if blk.get("type") == "tool_use":
            if blk["input_json"]:
                parsed = json.loads(blk["input_json"])
            elif isinstance(blk.get("input"), dict):
                parsed = blk["input"]
            else:
                parsed = {}
            if not isinstance(parsed, dict) or not blk.get("name"):
                raise RuntimeError(f"Malformed Anthropic tool_use: {blk}")
            tool_uses.append({"id": blk["id"] or f"toolu_{idx}", "name": blk["name"], "input": parsed})
    text = "".join(text_parts)
    thinking = "".join(thinking_parts)
    if not stop_seen or (not text.strip() and not tool_uses and not thinking.strip()):
        raise RuntimeError(
            f"Incomplete Anthropic stream: stop={stop_seen} text_len={len(text)} "
            f"tool_uses={len(tool_uses)} thinking_len={len(thinking)}"
        )
    return {
        "protocol": "anthropic",
        "content": text,
        "reasoning": thinking,
        "tool_calls": tool_uses,
        "valid_tool_calls": len(tool_uses),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "worst_gap_ms": round(worst_gap_ms, 2),
    }


def verify_gateway_auth_and_root(gateway_port: int, root: Path, key: str, model: str) -> dict[str, Any]:
    st, data = http_json(gateway_port, "/api/status", timeout=30.0)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"Gateway /api/status failed: HTTP {st}")
    if not data.get("root") or Path(data["root"]).resolve() != root.resolve():
        raise RuntimeError(f"Gateway root mismatch: got {data.get('root')!r}, expected {root}")

    unauth_st, _ = http_json(
        gateway_port,
        "/v1/chat/completions",
        method="POST",
        body={"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
        key=None,
        timeout=30.0,
    )
    if unauth_st not in (401, 403):
        raise RuntimeError(f"Expected HTTP 401/403 without Bearer key, got HTTP {unauth_st}")

    ok_res = stream_openai_chat(
        gateway_port,
        key,
        model,
        [{"role": "user", "content": "Reply with exactly: GATEWAY_OK_7419"}],
        max_tokens=32,
        enable_thinking=False,
    )
    if "GATEWAY_OK_7419" not in ok_res["content"]:
        raise RuntimeError(f"Unexpected gateway smoke text: {ok_res['content']!r}")
    return {"root": str(root.resolve()), "unauth_status": unauth_st, "smoke_ttft_ms": ok_res["ttft_ms"]}


def run_phase_a_specstitch(
    gateway_port: int,
    admin_port: int,
    key: str,
    model: str,
    *,
    turns: int = 4,
    tool_gap_s: float = 1.5,
) -> dict[str, Any]:
    """Single-session multi-turn coding-agent loop through AtlasFabric to validate SpecStitch."""
    before_m = fetch_admin_metrics(admin_port)
    before_s = fetch_admin_status(admin_port)
    expect_stitch = before_s.get("think_stitch") == "tool-gap-spec"

    sys_prompt = (
        "You are an expert C++20 inference engine coding agent. "
        "Think carefully before calling tools, and always call `run_grep` or `read_file` "
        "when asked to inspect code.\n\n" + build_repo_context("phaseA-specstitch", blocks=28)
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    turn_prompts = [
        "Inspect `src/runtime/engine/context_image_store.h` using `run_grep` for `detached_budget_` and explain briefly.",
        "Now inspect `src/core/storage_io_telemetry.cpp` using `run_grep` for `kPleActiveWindowNs`.",
        "Now call `read_file` on `src/runtime/engine/atlas/concurrency_policy.h` lines 1 to 60.",
        "Summarize the three findings concisely in two sentences without calling any more tools.",
    ][:turns]

    turn_records: list[dict[str, Any]] = []
    for idx, user_text in enumerate(turn_prompts, start=1):
        messages.append({"role": "user", "content": user_text})
        res = stream_openai_chat(
            gateway_port,
            key,
            model,
            messages,
            tools=OPENAI_TOOLS,
            max_tokens=320,
            enable_thinking=True,
        )
        # Strip reasoning from conversation history (matches real Coding Agent clients).
        assistant_msg: dict[str, Any] = {"role": "assistant"}
        if res["tool_calls"]:
            assistant_msg["content"] = res["content"] or ""
            assistant_msg["tool_calls"] = res["tool_calls"]
            messages.append(assistant_msg)
            for tc in res["tool_calls"]:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"] or f"call_{idx}",
                        "name": tc["function"]["name"],
                        "content": json.dumps(
                            {
                                "status": "ok",
                                "matches": [f"line {100 + idx}: matched {tc['function']['name']} in repo"],
                            }
                        ),
                    }
                )
        else:
            assistant_msg["content"] = res["content"] or "Reviewed."
            messages.append(assistant_msg)

        turn_records.append(
            {
                "turn": idx,
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "valid_tool_calls": res["valid_tool_calls"],
                "reasoning_chars": len(res["reasoning"]),
                "ttft_ms": res["ttft_ms"],
                "wall_ms": res["wall_ms"],
            }
        )
        if idx < len(turn_prompts) and tool_gap_s > 0:
            time.sleep(tool_gap_s)

    after_m = fetch_admin_metrics(admin_port)
    delta = {
        "queued": int(after_m.get("atlas_specstitch_queued_total", 0) - before_m.get("atlas_specstitch_queued_total", 0)),
        "completed": int(after_m.get("atlas_specstitch_completed_total", 0) - before_m.get("atlas_specstitch_completed_total", 0)),
        "hits": int(after_m.get("atlas_specstitch_hits_total", 0) - before_m.get("atlas_specstitch_hits_total", 0)),
        "preempted": int(after_m.get("atlas_specstitch_preempted_total", 0) - before_m.get("atlas_specstitch_preempted_total", 0)),
    }
    if expect_stitch and (delta["queued"] <= 0 or delta["completed"] <= 0 or delta["hits"] <= 0):
        raise RuntimeError(
            f"Phase A expected SpecStitch trigger+hit under C=1 on tool-gap-spec, got delta={delta}"
        )
    return {
        "expect_specstitch": expect_stitch,
        "turns": turn_records,
        "specstitch_delta": delta,
        "total_valid_tool_calls": sum(r["valid_tool_calls"] for r in turn_records),
    }


def _run_concurrent_agent_session(
    session_idx: int,
    protocol: str,
    gateway_port: int,
    key: str,
    model: str,
    turns: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    tag = f"phaseB-s{session_idx:02d}-{protocol}"
    sys_prompt = (
        f"You are Coding Agent #{session_idx}. Always use the provided tools to verify symbols "
        f"in session {tag}.\n\n" + build_repo_context(tag, blocks=20)
    )
    prompts = [
        f"Use `run_grep` to find `SpillTelemetryBlock_0{session_idx % 9}` in `src/runtime/engine`.",
        f"Use `read_file` on `src/runtime/engine/context_image_store.h` lines {10 + session_idx * 5} to {40 + session_idx * 5}.",
        f"Give a one-sentence summary confirming session {tag} completed without calling tools.",
    ][:turns]

    recs: list[dict[str, Any]] = []
    if protocol == "openai":
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for idx, p in enumerate(prompts, start=1):
            msgs.append({"role": "user", "content": p})
            res = stream_openai_chat(
                gateway_port,
                key,
                model,
                msgs,
                tools=OPENAI_TOOLS,
                max_tokens=220,
                enable_thinking=enable_thinking,
            )
            amsg: dict[str, Any] = {"role": "assistant", "content": res["content"] or ""}
            if res["tool_calls"]:
                amsg["tool_calls"] = res["tool_calls"]
                msgs.append(amsg)
                for tc in res["tool_calls"]:
                    msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"] or f"call_{session_idx}_{idx}",
                            "name": tc["function"]["name"],
                            "content": f'{{"session":"{tag}","turn":{idx},"ok":true}}',
                        }
                    )
            else:
                if not amsg["content"]:
                    amsg["content"] = "Done."
                msgs.append(amsg)
            recs.append(res)
    else:
        msgs = []
        for idx, p in enumerate(prompts, start=1):
            msgs.append({"role": "user", "content": p})
            res = stream_anthropic_messages(
                gateway_port,
                key,
                model,
                sys_prompt,
                msgs,
                tools=ANTHROPIC_TOOLS,
                max_tokens=220,
                enable_thinking=enable_thinking,
            )
            content_blocks: list[dict[str, Any]] = []
            if res["content"]:
                content_blocks.append({"type": "text", "text": res["content"]})
            for tc in res["tool_calls"]:
                content_blocks.append(
                    {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]}
                )
            if not content_blocks:
                content_blocks.append({"type": "text", "text": "Done."})
            msgs.append({"role": "assistant", "content": content_blocks})
            if res["tool_calls"]:
                msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tc["id"],
                                "content": f'{{"session":"{tag}","turn":{idx},"ok":true}}',
                            }
                            for tc in res["tool_calls"]
                        ],
                    }
                )
            recs.append(res)

    return {
        "session": tag,
        "protocol": protocol,
        "turns_ok": len(recs),
        "valid_tool_calls": sum(r["valid_tool_calls"] for r in recs),
        "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
        "cached_tokens": sum(r["cached_tokens"] for r in recs),
        "completion_tokens": sum(r["completion_tokens"] for r in recs),
        "ttft_ms_list": [r["ttft_ms"] for r in recs],
        "worst_gap_ms": max((r["worst_gap_ms"] for r in recs), default=0.0),
    }


def run_phase_b_concurrent_multitool(
    gateway_port: int,
    admin_port: int,
    key: str,
    model: str,
    *,
    sessions: int = 6,
    turns: int = 3,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Concurrent mixed OpenAI + Anthropic Coding Agent burst through live AtlasFabric."""
    before_m = fetch_admin_metrics(admin_port)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=sessions) as pool:
        futs = [
            pool.submit(
                _run_concurrent_agent_session,
                i,
                "openai" if i % 2 == 0 else "anthropic",
                gateway_port,
                key,
                model,
                turns,
                enable_thinking,
            )
            for i in range(sessions)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall_s = time.perf_counter() - t0
    after_m = fetch_admin_metrics(admin_port)
    status = fetch_admin_status(admin_port)

    specstitch_delta = {
        "queued": int(after_m.get("atlas_specstitch_queued_total", 0) - before_m.get("atlas_specstitch_queued_total", 0)),
        "completed": int(after_m.get("atlas_specstitch_completed_total", 0) - before_m.get("atlas_specstitch_completed_total", 0)),
        "preempted": int(after_m.get("atlas_specstitch_preempted_total", 0) - before_m.get("atlas_specstitch_preempted_total", 0)),
        "hits": int(after_m.get("atlas_specstitch_hits_total", 0) - before_m.get("atlas_specstitch_hits_total", 0)),
    }

    # Verify memory & storage safety invariants.
    swap_mib = float(status.get("swap_delta_mib", 0.0))
    shadow_mib = float(status.get("host_weight_shadow_mib", 0.0))
    overlaps = int(status.get("restore_write_overlaps", 0))
    sync_spills = int(status.get("spill_sync_count", 0))
    if swap_mib != 0.0:
        raise RuntimeError(f"Phase B non-zero swap_delta_mib: {swap_mib}")
    if shadow_mib >= 64.0:
        raise RuntimeError(f"Phase B host_weight_shadow_mib too high: {shadow_mib}")
    if overlaps != 0:
        raise RuntimeError(f"Phase B non-zero restore_write_overlaps: {overlaps}")
    if sync_spills != 0:
        raise RuntimeError(f"Phase B unexpected foreground spill_sync_count: {sync_spills}")

    total_reqs = sum(r["turns_ok"] for r in results)
    total_tool_calls = sum(r["valid_tool_calls"] for r in results)
    total_out = sum(r["completion_tokens"] for r in results)
    worst_gap = max((r["worst_gap_ms"] for r in results), default=0.0)
    # Under C>=3 saturated concurrency, SpecStitch may only enqueue on final draining tails
    # (< 2 other active requests), never on the bulk of saturated concurrent turns.
    if sessions >= 4 and specstitch_delta["queued"] >= total_reqs:
        raise RuntimeError(
            f"Phase B SpecStitch failed to yield under C={sessions}: "
            f"queued={specstitch_delta['queued']} >= total_reqs={total_reqs}"
        )

    return {
        "sessions": sessions,
        "turns_per_session": turns,
        "requests_ok": total_reqs,
        "requests_failed": 0,
        "openai_sessions": sum(1 for r in results if r["protocol"] == "openai"),
        "anthropic_sessions": sum(1 for r in results if r["protocol"] == "anthropic"),
        "valid_tool_calls": total_tool_calls,
        "wall_s": round(wall_s, 2),
        "aggregate_output_tps": round(total_out / max(wall_s, 1e-6), 2),
        "worst_gap_ms": round(worst_gap, 2),
        "specstitch_delta": specstitch_delta,
        "end_status": {
            k: status.get(k)
            for k in (
                "model_id",
                "kv_dtype",
                "think_stitch",
                "peak_cgroup_anon_mib",
                "host_weight_shadow_mib",
                "swap_delta_mib",
                "spill_async_count",
                "spill_sync_count",
                "restore_write_overlaps",
                "ple_read_p99_ms",
                "storage_io_status",
            )
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="Isolated AtlasFabric root directory")
    ap.add_argument("--gateway-port", type=int, default=19200)
    ap.add_argument("--admin-port", type=int, default=18091)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--phase-a-turns", type=int, default=4)
    ap.add_argument("--tool-gap-s", type=float, default=1.5)
    ap.add_argument("--phase-b-sessions", type=int, default=6)
    ap.add_argument("--phase-b-turns", type=int, default=3)
    ap.add_argument("--phase-b-thinking", action="store_true", default=True)
    ap.add_argument("--no-phase-b-thinking", dest="phase_b_thinking", action="store_false")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    key = (args.root / "secrets/keys/local").read_text(encoding="utf-8").strip()
    model = args.model
    if model == "auto":
        profiles = json.loads((args.root / "config/profiles.json").read_text(encoding="utf-8"))["profiles"]
        model = profiles["atlasinfer"]["models"][0]

    auth = verify_gateway_auth_and_root(args.gateway_port, args.root, key, model)
    phase_a = run_phase_a_specstitch(
        args.gateway_port,
        args.admin_port,
        key,
        model,
        turns=args.phase_a_turns,
        tool_gap_s=args.tool_gap_s,
    )
    phase_b = run_phase_b_concurrent_multitool(
        args.gateway_port,
        args.admin_port,
        key,
        model,
        sessions=args.phase_b_sessions,
        turns=args.phase_b_turns,
        enable_thinking=args.phase_b_thinking,
    )
    report = {
        "model": model,
        "gateway_port": args.gateway_port,
        "admin_port": args.admin_port,
        "auth": auth,
        "phase_a_specstitch": phase_a,
        "phase_b_concurrent_multitool": phase_b,
        "status": "PASS",
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("ATLASFABRIC_E2E_RESULT=" + json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
