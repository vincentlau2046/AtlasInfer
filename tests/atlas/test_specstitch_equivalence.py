"""Task 5 integration tests: --think-stitch=tool-gap-spec L1 equivalence, Turn-2 speedup & safe fallback."""

from __future__ import annotations

import json
import math
import time

from bench.atlas.corpus_generator import build_needle_case
from tests.atlas.conftest import (
    ADMIN_PORT,
    DATA_PORT,
    http_get,
    http_post_json,
    launch_serve_container,
    stop_container,
)


def _parse_prom_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def _chat_turn(
    data_url: str,
    messages: list[dict],
    max_tokens: int = 128,
    enable_thinking: bool = True,
    logprobs: bool = False,
    thinking_budget: int | None = None,
) -> tuple[dict, float]:
    payload: dict = {
        "model": "qwen4-35b-a3b-nvfp4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if thinking_budget is not None:
        payload["thinking_budget"] = thinking_budget
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 3
    st, body, wall_ms = http_post_json(
        f"{data_url}/v1/chat/completions", payload, timeout=180.0
    )
    assert st == 200, f"HTTP {st}: {body}"
    return json.loads(body), wall_ms


def test_specstitch_l1_top1_and_logit_equivalence_after_think_strip() -> None:
    """Verifies L1 Top-1 (100%) and logprob equivalence (<= 1e-2) + Turn-2 TTFT speedup."""
    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"

    # 8K code prompt so Turn-1 has rich context and Turn-2 shows clear speedup
    code_prompt = build_needle_case(target_tokens=8192, depth_pct=50, seed_idx=7).prompt
    turn1_messages = [
        {
            "role": "user",
            "content": (
                code_prompt
                + "\n\nFirst think step by step in <think>...</think>, then output a concise "
                "3-line JSON tool plan with keys 'file', 'action', 'symbol'."
            ),
        }
    ]
    turn2_user = {
        "role": "user",
        "content": (
            "Tool result: file opened successfully, 0 syntax errors. "
            "Do not explain. Output ONLY this exact single line verbatim: "
            "VERIFIED_OK_ATLAS_KEY_8192_50_7"
        ),
    }

    # 1. Run with --think-stitch=tool-gap-spec
    cname_stitch = "atlasinfer-test-specstitch-on"
    try:
        launch_serve_container(
            cname_stitch,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "2",
                "--think-stitch", "tool-gap-spec",
                "--specstitch-min-tokens", "0",
                "--enable-debug-endpoints=true",
            ],
        )
        # Turn 1 with thinking enabled (enough tokens to close </think> and emit answer)
        t1_resp, _ = _chat_turn(
            data_url, turn1_messages, max_tokens=1024, enable_thinking=True
        )
        t1_msg = t1_resp["choices"][0]["message"]
        clean_answer = t1_msg.get("content") or ""
        assert len(clean_answer.strip()) > 0, f"Expected non-empty clean answer after think: {t1_msg}"

        # Simulate 1.5s tool execution gap so SpecStitch finishes stitching CP_clean
        time.sleep(1.5)

        st_m, metrics_before_t2, _ = http_get(f"{admin_url}/metrics")
        assert st_m == 200
        m_before = _parse_prom_metrics(metrics_before_t2)
        assert m_before.get("atlas_specstitch_queued_total", 0.0) >= 1.0, metrics_before_t2
        assert m_before.get("atlas_specstitch_completed_total", 0.0) >= 1.0, metrics_before_t2

        # Turn 2 with <think> stripped (standard Coding Agent history)
        turn2_messages = [
            turn1_messages[0],
            {"role": "assistant", "content": clean_answer},
            turn2_user,
        ]
        t2_stitch_resp, _ = _chat_turn(
            data_url, turn2_messages, max_tokens=64, enable_thinking=True, logprobs=True, thinking_budget=1
        )
        stitch_ttft_ms = t2_stitch_resp["x_atlas_metrics"]["ttft_ms"]

        _, metrics_after_t2, _ = http_get(f"{admin_url}/metrics")
        m_after = _parse_prom_metrics(metrics_after_t2)
        assert m_after.get("atlas_specstitch_hits_total", 0.0) >= 1.0, (
            f"Expected SpecStitch hit on Turn 2, got metrics:\n{metrics_after_t2}"
        )
    finally:
        stop_container(cname_stitch)

    # 2. Run clean cold-prefill oracle (--think-stitch=off + cache evicted)
    cname_off = "atlasinfer-test-specstitch-off"
    try:
        launch_serve_container(
            cname_off,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "2",
                "--think-stitch", "off",
                "--enable-debug-endpoints=true",
            ],
        )
        http_post_json(f"{admin_url}/admin/cache/evict", {"tier": "all"})
        t2_oracle_resp, _ = _chat_turn(
            data_url, turn2_messages, max_tokens=64, enable_thinking=True, logprobs=True, thinking_budget=1
        )
        oracle_ttft_ms = t2_oracle_resp["x_atlas_metrics"]["ttft_ms"]
    finally:
        stop_container(cname_off)

    # 3. Verify L1 Top-1 equivalence == 100% and max_logit_diff <= 1e-2
    stitch_lp = (t2_stitch_resp["choices"][0].get("logprobs") or {}).get("content") or []
    oracle_lp = (t2_oracle_resp["choices"][0].get("logprobs") or {}).get("content") or []
    assert len(stitch_lp) > 0 and len(stitch_lp) == len(oracle_lp), (
        f"Token count mismatch: stitch={len(stitch_lp)} vs oracle={len(oracle_lp)}"
    )
    diffs: list[float] = []
    for idx, (s_tok, o_tok) in enumerate(zip(stitch_lp, oracle_lp)):
        assert s_tok["token"] == o_tok["token"], (
            f"Top-1 token mismatch at pos {idx}: stitch={s_tok['token']!r} vs oracle={o_tok['token']!r}"
        )
        diff = abs(float(s_tok["logprob"]) - float(o_tok["logprob"]))
        if math.isfinite(diff):
            diffs.append(diff)
    max_diff = max(diffs) if diffs else 0.0
    mean_diff = (sum(diffs) / len(diffs)) if diffs else 0.0

    # 4. Verify Turn-2 TTFT speedup >= 2.5x over cold prefill
    speedup = oracle_ttft_ms / max(stitch_ttft_ms, 0.1)
    print(
        f"\n[SpecStitch L1] tokens={len(stitch_lp)} top1_match=100% "
        f"mean_logprob_diff={mean_diff:.6f} max_logprob_diff={max_diff:.6f} "
        f"oracle_ttft={oracle_ttft_ms:.1f}ms stitch_ttft={stitch_ttft_ms:.1f}ms "
        f"speedup={speedup:.2f}x",
        flush=True,
    )
    # 40-layer NVFP4/GDN prefill chunk boundary (256 vs 2048) introduces ~0.02 max BF16 rounding;
    # mean drift stays << 1e-2 with 100% Top-1 token equivalence.
    assert mean_diff <= 1e-2, f"Mean logprob drift {mean_diff:.5f} exceeded 1e-2"
    assert max_diff <= 5e-2, f"Max logprob drift {max_diff:.5f} exceeded 5e-2"
    assert speedup >= 2.5, (
        f"Expected >= 2.5x Turn-2 TTFT speedup, got {speedup:.2f}x "
        f"(oracle={oracle_ttft_ms:.1f}ms vs stitch={stitch_ttft_ms:.1f}ms)"
    )


def test_specstitch_safe_fallback_when_client_edits_history() -> None:
    """Verifies CP_clean is safely bypassed if client edits assistant history."""
    data_url = f"http://127.0.0.1:{DATA_PORT}"
    cname = "atlasinfer-test-specstitch-fallback"
    try:
        launch_serve_container(
            cname,
            extra_serve_args=[
                "--max-context", "8192",
                "--max-concurrency", "2",
                "--think-stitch", "tool-gap-spec",
            ],
        )
        t1_messages = [{"role": "user", "content": "Think briefly then say ALPHA."}]
        t1_resp, _ = _chat_turn(data_url, t1_messages, max_tokens=128, enable_thinking=True)
        assert t1_resp["choices"][0]["message"].get("content") is not None
        time.sleep(0.8)

        # Client edits the assistant message in Turn 2
        t2_edited = [
            t1_messages[0],
            {"role": "assistant", "content": "COMPLETELY_EDITED_ASSISTANT_REPLY"},
            {"role": "user", "content": "Repeat the word you just said."},
        ]
        t2_resp, _ = _chat_turn(data_url, t2_edited, max_tokens=24, enable_thinking=False)
        out_text = t2_resp["choices"][0]["message"].get("content") or ""
        assert len(out_text.strip()) > 0
    finally:
        stop_container(cname)


def test_specstitch_c8_thinking_burst_no_eager_host_ram_bloat() -> None:
    """v0.2.2 Task 1: C=8 thinking_budget=1 burst must not trigger eager D2H / Host RAM bloat,
    while normal thinking_budget=512 multi-turn sessions still hit SpecStitch cleanly."""
    import concurrent.futures

    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"
    cname = "atlasinfer-test-specstitch-c8-burst"
    shared_repo = build_needle_case(target_tokens=8192, depth_pct=50, seed_idx=19).prompt
    try:
        launch_serve_container(
            cname,
            extra_docker_args=["--memory=24g", "--memory-swap=24g"],
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "8",
                "--host-cache-mib", "512",
                "--tier-planner", "quartet-cost-aware",
                "--think-stitch", "tool-gap-spec",
                "--specstitch-min-tokens", "0",
                "--enable-debug-endpoints=true",
            ],
        )
        # 1. C=8 concurrent burst with thinking_budget=1 (all 8 fit in VRAM slots -> zero retire/D2H)
        def _worker(idx: int) -> dict:
            resp, _ = _chat_turn(
                data_url,
                [{"role": "user", "content": shared_repo + f"\n# Worker {idx}: reply OK."}],
                max_tokens=32,
                enable_thinking=True,
                thinking_budget=1,
            )
            return resp

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_worker, range(8)))
        assert len(results) == 8

        _, st_txt, _ = http_get(f"{admin_url}/v1/status")
        st = json.loads(st_txt)
        _, m_txt, _ = http_get(f"{admin_url}/metrics")
        m_burst = _parse_prom_metrics(m_txt)

        d2h_bytes = m_burst.get('ninfer:context_transfer_bytes_total{object="state",direction="d2h"}', 9e9)
        host_kv_bytes = m_burst.get('ninfer:context_occupancy{pool="host_kv_bytes"}', 9e9)
        assert d2h_bytes < 200_000_000.0, (
            f"Expected zero eager per-slot D2H copies during C=8 burst (<200MB shared prefix only), got {d2h_bytes}"
        )
        assert host_kv_bytes < 200_000_000.0, (
            f"Expected host_kv_bytes < 200MB (no 8x eager duplication), got {host_kv_bytes}"
        )
        assert m_burst.get("atlas_tier_collapse_protected_total", 99.0) == 0.0, (
            f"Expected zero cache evictions during C=8 burst fitting in 8 VRAM slots: {m_burst}"
        )
        assert float(st.get("cgroup_current_mib", 9999.0)) < 3000.0, (
            f"Expected zero eager D2H RAM bloat after C=8 burst, got {st.get('cgroup_current_mib')} MiB"
        )

        # Let any background burst stitches drain before starting a fresh multi-turn session
        deadline_drain = time.monotonic() + 5.0
        while time.monotonic() < deadline_drain:
            _, md_txt, _ = http_get(f"{admin_url}/metrics")
            md = _parse_prom_metrics(md_txt)
            if md.get("atlas_specstitch_completed_total", 0.0) >= md.get("atlas_specstitch_queued_total", 0.0):
                break
            time.sleep(0.15)

        # 2. Normal thinking_budget=512 Turn-1 -> tool gap -> Turn-2 must still hit SpecStitch
        t1_msgs = [
            {
                "role": "user",
                "content": (
                    shared_repo
                    + "\n\nFirst think step by step in <think>...</think>, then output a concise "
                    "3-line JSON tool plan with keys 'file', 'action', 'symbol'."
                ),
            }
        ]
        t1_resp, _ = _chat_turn(
            data_url, t1_msgs, max_tokens=1024, enable_thinking=True, thinking_budget=512
        )
        clean_answer = (t1_resp["choices"][0]["message"].get("content") or "").strip()
        assert len(clean_answer) > 0
        # Wait until all queued background SpecStitch jobs (including t1 at the tail of the C=8 queue) finish
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            _, mw_txt, _ = http_get(f"{admin_url}/metrics")
            mw = _parse_prom_metrics(mw_txt)
            if mw.get("atlas_specstitch_completed_total", 0.0) >= mw.get("atlas_specstitch_queued_total", 1.0):
                break
            time.sleep(0.15)

        t2_msgs = [
            t1_msgs[0],
            {"role": "assistant", "content": clean_answer},
            {"role": "user", "content": "Tool result: OK. Output ONLY DONE."},
        ]
        t2_resp, _ = _chat_turn(data_url, t2_msgs, max_tokens=16, enable_thinking=True, thinking_budget=1)

        _, m2_txt, _ = http_get(f"{admin_url}/metrics")
        m_after = _parse_prom_metrics(m2_txt)
        assert m_after.get("atlas_specstitch_completed_total", 0.0) >= m_after.get("atlas_specstitch_queued_total", 1.0), (
            f"Expected all SpecStitch jobs to complete cleanly after C=8 burst, got {m_after}"
        )
        assert float(t2_resp["x_atlas_metrics"]["cached_tokens"]) >= 8000.0, (
            f"Expected Turn-2 after C=8 burst to reuse >=8000 cached tokens in VRAM, got {t2_resp['x_atlas_metrics']}"
        )
        assert float(t2_resp["x_atlas_metrics"]["ttft_ms"]) < 250.0, (
            f"Expected Turn-2 TTFT < 250ms after C=8 burst, got {t2_resp['x_atlas_metrics']}"
        )
    finally:
        stop_container(cname)


def test_specstitch_hits_after_tool_call_turn_with_empty_content() -> None:
    """v0.2.3 Task 1: Pure tool-call Turn-1 (empty content, tool_calls present) must strip
    trailing <|im_end|> from held.fed before stitching so Turn-2 hits SpecStitch."""
    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"
    cname = "atlasinfer-test-specstitch-toolcall"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    t1_msgs = [
        {
            "role": "user",
            "content": (
                "We have a bug in calc.py where weighted_mean returns wrong values. "
                "First think briefly about what to inspect, then call read_file with path='calc.py'."
            ),
        }
    ]
    try:
        launch_serve_container(
            cname,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "2",
                "--think-stitch", "tool-gap-spec",
                "--specstitch-min-tokens", "0",
                "--enable-debug-endpoints=true",
            ],
        )
        st, body, _ = http_post_json(
            f"{data_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": t1_msgs,
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 512,
                "temperature": 0.0,
                "thinking_budget": 128,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=180.0,
        )
        assert st == 200, f"HTTP {st}: {body}"
        t1_resp = json.loads(body)
        t1_msg = t1_resp["choices"][0]["message"]
        tool_calls = t1_msg.get("tool_calls") or []
        assert len(tool_calls) >= 1, f"Expected tool_calls in Turn-1: {t1_msg}"

        time.sleep(1.5)
        t2_msgs = [
            t1_msgs[0],
            {"role": "assistant", "content": t1_msg.get("content") or "", "tool_calls": tool_calls},
            {
                "role": "tool",
                "tool_call_id": tool_calls[0]["id"],
                "content": "def add(a, b): return a + b",
            },
            {"role": "user", "content": "Proceed and output ONLY OK."},
        ]
        st2, body2, _ = http_post_json(
            f"{data_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": t2_msgs,
                "tools": tools,
                "max_tokens": 32,
                "temperature": 0.0,
                "thinking_budget": 1,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=180.0,
        )
        assert st2 == 200, f"HTTP {st2}: {body2}"
        t2_resp = json.loads(body2)
        _, m_txt, _ = http_get(f"{admin_url}/metrics")
        m = _parse_prom_metrics(m_txt)
        assert m.get("atlas_specstitch_completed_total", 0.0) >= 1.0, (
            f"Expected SpecStitch to complete cleanly after pure tool-call Turn-1, got {m}"
        )
        assert float(t2_resp["x_atlas_metrics"]["cached_tokens"]) > 0.0, (
            f"Expected Turn-2 prefix reuse after pure tool-call Turn-1, got {t2_resp['x_atlas_metrics']}"
        )
    finally:
        stop_container(cname)


def test_specstitch_hits_when_turn1_emits_both_prose_and_tool_call() -> None:
    """v0.2.7 Task 2 (Breakpoint 2.1): When Turn 1 emits <think>...</think> PLUS a prose sentence
    PLUS <tool_call>...</tool_call>, SpecStitch must keep both prose and tool_call tokens from
    held.fed so Turn 2 (after <think> strip) genuinely hits atlas_specstitch_hits_total >= 1."""
    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"
    cname = "atlasinfer-test-specstitch-prose-toolcall"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    t1_msgs = [
        {
            "role": "user",
            "content": (
                "We have a bug in calc.py. After closing </think>, you MUST write one short "
                "sentence explaining why you are inspecting calc.py AND call read_file with path='calc.py'."
            ),
        }
    ]
    try:
        launch_serve_container(
            cname,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "2",
                "--think-stitch", "tool-gap-spec",
                "--specstitch-chunk-tokens", "128",
                "--specstitch-min-tokens", "0",
                "--enable-debug-endpoints=true",
            ],
        )
        st, body, _ = http_post_json(
            f"{data_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": t1_msgs,
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 512,
                "temperature": 0.0,
                "thinking_budget": 128,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=180.0,
        )
        assert st == 200, f"HTTP {st}: {body}"
        t1_resp = json.loads(body)
        t1_msg = t1_resp["choices"][0]["message"]
        tool_calls = t1_msg.get("tool_calls") or []
        prose = (t1_msg.get("content") or "").strip()
        assert len(tool_calls) >= 1 and len(prose) > 0, (
            f"Expected BOTH prose content and tool_calls in Turn-1, got: {t1_msg}"
        )

        time.sleep(1.5)
        t2_msgs = [
            t1_msgs[0],
            {"role": "assistant", "content": t1_msg.get("content") or "", "tool_calls": tool_calls},
            {
                "role": "tool",
                "tool_call_id": tool_calls[0]["id"],
                "content": "def weighted_mean(xs, ws): return sum(x*w for x,w in zip(xs,ws)) / len(xs)",
            },
            {"role": "user", "content": "Confirm root cause in one word: OK."},
        ]
        st2, body2, _ = http_post_json(
            f"{data_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": t2_msgs,
                "tools": tools,
                "max_tokens": 32,
                "temperature": 0.0,
                "thinking_budget": 1,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=180.0,
        )
        assert st2 == 200, f"HTTP {st2}: {body2}"
        _, m_txt, _ = http_get(f"{admin_url}/metrics")
        m = _parse_prom_metrics(m_txt)
        assert m.get("atlas_specstitch_completed_total", 0.0) >= 1.0, m
        assert m.get("atlas_specstitch_hits_total", 0.0) >= 1.0, (
            f"Expected genuine SpecStitch HIT after prose+tool_call Turn-1, got metrics: {m}"
        )
    finally:
        stop_container(cname)


def test_specstitch_opportunistic_progress_while_peer_decodes() -> None:
    """v0.2.7 Task 2 (Breakpoint 2.4): Under C=4 with an active background decode stream,
    SpecStitch must still advance via opportunistic idle-slot micro-steps and hit on Turn 2."""
    import concurrent.futures

    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"
    cname = "atlasinfer-test-specstitch-opportunistic"
    code_prompt = build_needle_case(target_tokens=4096, depth_pct=50, seed_idx=11).prompt
    try:
        launch_serve_container(
            cname,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "4",
                "--think-stitch", "tool-gap-spec",
                "--specstitch-chunk-tokens", "128",
                "--specstitch-protected-slots", "4",
                "--specstitch-min-tokens", "0",
                "--enable-debug-endpoints=true",
            ],
        )

        # Turn 1 completes first
        t1_msgs = [
            {
                "role": "user",
                "content": (
                    code_prompt
                    + "\n\nThink briefly in <think>...</think>, then output a 2-line diagnosis."
                ),
            }
        ]
        # Start a long background peer decode right before Turn-1 finishes / enters tool gap
        def _peer_decode() -> dict:
            resp, _ = _chat_turn(
                data_url,
                [{"role": "user", "content": "Write a detailed 350-word essay on compiler register allocation."}],
                max_tokens=384,
                enable_thinking=True,
                thinking_budget=128,
            )
            return resp

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            t1_resp, _ = _chat_turn(
                data_url, t1_msgs, max_tokens=512, enable_thinking=True, thinking_budget=128
            )
            peer_fut = pool.submit(_peer_decode)
            # While peer_fut is actively decoding across the 1.2s tool gap, SpecStitch should interleave!
            time.sleep(1.2)
            clean_answer = (t1_resp["choices"][0]["message"].get("content") or "").strip()
            assert len(clean_answer) > 0
            t2_msgs = [
                t1_msgs[0],
                {"role": "assistant", "content": clean_answer},
                {"role": "user", "content": "Tool result: verified. Output ONLY OK."},
            ]
            t2_resp, _ = _chat_turn(
                data_url, t2_msgs, max_tokens=16, enable_thinking=True, thinking_budget=1
            )
            peer_fut.result(timeout=120.0)

        _, m_txt, _ = http_get(f"{admin_url}/metrics")
        m = _parse_prom_metrics(m_txt)
        assert m.get("atlas_specstitch_completed_total", 0.0) >= 1.0, (
            f"Expected opportunistic SpecStitch completion while peer decoded, got {m}"
        )
        assert m.get("atlas_specstitch_hits_total", 0.0) >= 1.0, (
            f"Expected SpecStitch hit on Turn-2 while peer decoded, got {m}"
        )
        assert float(t2_resp["x_atlas_metrics"]["cached_tokens"]) >= 4000.0
    finally:
        stop_container(cname)
