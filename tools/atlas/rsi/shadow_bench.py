"""Workload-matched synthetic shadow benchmark & deterministic precision canary suite.

All probe requests carry `X-Atlas-Rsi-Probe: 1` (authenticated when admin_token is set)
so they NEVER pollute the user's real WorkloadFingerprint histograms or reset idle_seconds,
and every streaming chunk checks `PreemptionGuard` for sub-50ms foreground preemption.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .preempt import PreemptedError, PreemptionGuard, http_json, make_probe_headers

SHARED_REPO_PREFIX = (
    "You are an embedded code assistant operating inside a C++/Python systems repository.\n"
    "Repository invariants:\n"
    "1. All runtime knobs are lock-free atomics validated transactionally.\n"
    "2. Zero-prompt telemetry records only bounded histograms and never persists prompt text.\n"
    "3. Spill writes yield immediately to foreground restore reads with zero overlap.\n"
    "4. Always answer concisely and follow requested output schemas strictly.\n"
    + ("# module_index: core/runtime_knobs core/workload_fingerprint serve/atlas_admin_http\n" * 40)
)

PRECISION_CANARY_CASES: list[dict[str, Any]] = [
    {
        "id": "canary_json_extract",
        "kind": "json_schema",
        "messages": [
            {"role": "system", "content": "Return ONLY a single JSON object with keys status (string) and count (integer). No markdown."},
            {"role": "user", "content": "Service state is healthy and there are 7 active workers. Output the JSON."},
        ],
        "max_tokens": 48,
    },
    {
        "id": "canary_needle_copy",
        "kind": "needle_copy",
        "needle": "ATLAS-CANARY-9F4C-7721",
        "messages": [
            {"role": "system", "content": SHARED_REPO_PREFIX},
            {
                "role": "user",
                "content": (
                    "Read the release marker below and repeat ONLY the exact token string verbatim:\n"
                    "marker_id = ATLAS-CANARY-9F4C-7721\n"
                    "Reply with only that token."
                ),
            },
        ],
        "max_tokens": 32,
    },
    {
        "id": "canary_python_syntax",
        "kind": "code_syntax",
        "messages": [
            {"role": "system", "content": "Output ONLY valid Python code with no markdown fences or explanation."},
            {"role": "user", "content": "Write `def clamp_int(x: int, lo: int, hi: int) -> int:` returning x clamped to [lo, hi]."},
        ],
        "max_tokens": 64,
    },
    {
        "id": "canary_tool_call",
        "kind": "tool_call",
        "messages": [
            {"role": "system", "content": "You MUST invoke read_file to inspect the requested file. Do not guess its contents."},
            {"role": "user", "content": "Read include/ninfer/runtime_knobs.h using read_file."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file by repository relative path",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        "max_tokens": 96,
    },
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(s[idx], 2)


def _extract_code_block(text: str) -> str:
    stripped = text.strip()
    if "```" not in stripped:
        return stripped
    lines = stripped.splitlines()
    out: list[str] = []
    inside = False
    for line in lines:
        if line.strip().startswith("```"):
            inside = not inside
            continue
        if inside:
            out.append(line)
    return "\n".join(out).strip() or stripped


def _verify_canary_response(case: dict[str, Any], resp_body: Any) -> tuple[bool, str]:
    if not isinstance(resp_body, dict):
        return False, "non_json_response"
    choices = resp_body.get("choices") or []
    if not choices:
        return False, "empty_choices"
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []
    kind = case["kind"]

    if kind == "json_schema":
        try:
            raw = _extract_code_block(content)
            start = raw.find("{")
            end = raw.rfind("}")
            if start < 0 or end <= start:
                return False, "no_json_object"
            obj = json.loads(raw[start : end + 1])
            ok = isinstance(obj.get("status"), str) and obj.get("count") == 7
            return ok, "ok" if ok else f"schema_mismatch:{obj}"
        except Exception as exc:
            return False, f"json_parse_error:{exc}"

    if kind == "needle_copy":
        ok = case["needle"] in content
        return ok, "ok" if ok else "needle_missing"

    if kind == "code_syntax":
        code = _extract_code_block(content)
        try:
            tree = ast.parse(code)
            has_fn = any(isinstance(n, ast.FunctionDef) and n.name == "clamp_int" for n in ast.walk(tree))
            if not has_fn:
                return False, "missing_clamp_int"
            ns: dict[str, Any] = {}
            exec(compile(tree, "<canary>", "exec"), {"__builtins__": {"min": min, "max": max, "int": int}}, ns)
            fn = ns["clamp_int"]
            ok = (fn(5, 0, 10) == 5) and (fn(-3, 0, 10) == 0) and (fn(42, 0, 10) == 10)
            return ok, "ok" if ok else "wrong_return_values"
        except Exception as exc:
            return False, f"code_eval_error:{exc}"

    if kind == "tool_call":
        if not tool_calls:
            return False, "no_tool_call"
        fn = (tool_calls[0].get("function") or {})
        if fn.get("name") != "read_file":
            return False, f"wrong_tool:{fn.get('name')}"
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            return False, "invalid_tool_args_json"
        path_val = str(args.get("path") or "")
        ok = "runtime_knobs.h" in path_val
        return ok, "ok" if ok else f"wrong_path:{path_val}"

    return False, "unknown_canary_kind"


def run_precision_canary(
    data_url: str,
    model_id: str,
    admin_token: str = "",
    preempt_guard: PreemptionGuard | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Runs the fixed deterministic precision canary suite with X-Atlas-Rsi-Probe: 1."""
    results: list[dict[str, Any]] = []
    for case in PRECISION_CANARY_CASES:
        if preempt_guard:
            preempt_guard.check_or_raise()
        req_id = f"rsi-canary-{uuid.uuid4().hex[:10]}"
        if preempt_guard:
            preempt_guard.register_probe(req_id)
        try:
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": case["messages"],
                "max_tokens": case["max_tokens"],
                "temperature": 0.0,
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if case.get("tools"):
                payload["tools"] = case["tools"]
            headers = make_probe_headers(admin_token, request_id=req_id)
            t0 = time.monotonic()
            code, body = http_json(
                "POST",
                f"{data_url.rstrip('/')}/v1/chat/completions",
                payload=payload,
                headers=headers,
                timeout=timeout,
            )
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            if preempt_guard:
                preempt_guard.check_or_raise()
            ok, detail = _verify_canary_response(case, body) if code == 200 else (False, f"http_{code}")
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            results.append({
                "id": case["id"],
                "ok": ok,
                "http": code,
                "ms": ms,
                "detail": detail,
                "digest": digest,
            })
        finally:
            if preempt_guard:
                preempt_guard.unregister_probe(req_id)

    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "cases": results,
    }


def infer_workload_pattern(workload_profile: dict[str, Any] | None) -> dict[str, Any]:
    """Derives dominant synthetic replay pattern strictly from anonymized histograms."""
    if not isinstance(workload_profile, dict):
        return {
            "dominant_pattern": "balanced",
            "concurrency": 2,
            "turns_per_worker": 2,
            "with_tools": True,
            "prefix_repeats": 1,
            "tool_gap_pause_s": 0.0,
        }
    conc = (workload_profile.get("distributions") or {}).get("concurrency") or {}
    c1 = int(conc.get("c1", 0))
    c23 = int(conc.get("c2_3", 0))
    c46 = int(conc.get("c4_6", 0))
    c7p = int(conc.get("c7_plus", 0))
    total_c = c1 + c23 + c46 + c7p
    totals = workload_profile.get("totals") or {}
    req_ok = int(totals.get("requests_ok", 0))
    with_tools = int(totals.get("requests_with_tools", 0))
    tool_ratio = (with_tools / req_ok) if req_ok > 0 else 0.5
    signals = {str(s.get("code", "")) for s in (workload_profile.get("signals") or []) if isinstance(s, dict)}
    storage = workload_profile.get("storage_summary") or {}

    if (
        "shared_nvme_ple_contention" in signals
        or "disk_quota_thrashing" in signals
        or int(storage.get("spill_ple_backoffs", 0)) > 0
    ):
        return {
            "dominant_pattern": "nvme_ple_pressure",
            "concurrency": 2,
            "turns_per_worker": 2,
            "with_tools": tool_ratio >= 0.25,
            "prefix_repeats": 3,
            "tool_gap_pause_s": 0.0,
        }

    if total_c > 0 and (c1 / total_c) >= 0.65:
        is_tool_heavy = tool_ratio >= 0.30 or "single_agent_tool_heavy" in signals
        return {
            "dominant_pattern": "single_agent_tool_heavy" if is_tool_heavy else "single_agent_interactive",
            "concurrency": 1,
            "turns_per_worker": 3,
            "with_tools": is_tool_heavy,
            "prefix_repeats": 1,
            "tool_gap_pause_s": 0.25 if is_tool_heavy else 0.0,
            "c1_share": round(c1 / total_c, 3),
        }
    if total_c > 0 and ((c46 + c7p) / total_c) >= 0.35 or "high_concurrency_burst" in signals:
        return {
            "dominant_pattern": "concurrent_multi_agent",
            "concurrency": 4,
            "turns_per_worker": 2,
            "with_tools": tool_ratio >= 0.25,
            "prefix_repeats": 2,
            "tool_gap_pause_s": 0.0,
            "c4_plus_share": round((c46 + c7p) / total_c, 3) if total_c > 0 else 0.0,
        }
    return {
        "dominant_pattern": "balanced_mixed",
        "concurrency": 2,
        "turns_per_worker": 2,
        "with_tools": tool_ratio >= 0.25,
        "prefix_repeats": 1,
        "tool_gap_pause_s": 0.0,
        "c1_share": round(c1 / total_c, 3) if total_c > 0 else 0.0,
    }


def _stream_probe_turn(
    data_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    with_tools: bool,
    admin_token: str,
    preempt_guard: PreemptionGuard | None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    if preempt_guard:
        preempt_guard.check_or_raise()
    req_id = f"rsi-shadow-{uuid.uuid4().hex[:10]}"
    if preempt_guard:
        preempt_guard.register_probe(req_id)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if with_tools:
        body["tools"] = PRECISION_CANARY_CASES[3]["tools"]
    headers = make_probe_headers(admin_token, request_id=req_id)
    req = urllib.request.Request(
        f"{data_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t_start = time.monotonic()
    chunk_times: list[float] = []
    text_parts: list[str] = []
    output_tokens = 0
    done = False

    try:
        with opener.open(req, timeout=timeout) as resp:
            for raw_line in resp:
                if preempt_guard and preempt_guard.is_preempted():
                    raise PreemptedError(preempt_guard.preempt_reason or "preempted mid-stream")
                if not raw_line.startswith(b"data:"):
                    continue
                payload_b = raw_line[5:].strip()
                if payload_b == b"[DONE]":
                    done = True
                    break
                ev = json.loads(payload_b.decode("utf-8", errors="replace"))
                if ev.get("error"):
                    raise RuntimeError(f"SSE error: {ev['error']}")
                usage = ev.get("usage") or {}
                if usage.get("completion_tokens"):
                    output_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if not piece and delta.get("tool_calls"):
                        tc = delta["tool_calls"][0].get("function") or {}
                        piece = tc.get("arguments") or tc.get("name") or ""
                    if piece:
                        chunk_times.append(time.monotonic())
                        text_parts.append(str(piece))
    finally:
        if preempt_guard:
            preempt_guard.unregister_probe(req_id)

    elapsed_s = max(1e-6, time.monotonic() - t_start)
    ttft_ms = ((chunk_times[0] - t_start) * 1000.0) if chunk_times else (elapsed_s * 1000.0)
    gaps_ms = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]
    stalls_1s = sum(1 for g in gaps_ms if g >= 1000.0)
    if output_tokens <= 0:
        output_tokens = max(1, len(chunk_times))
    return {
        "ok": done or bool(chunk_times),
        "ttft_ms": round(ttft_ms, 2),
        "gaps_ms": gaps_ms,
        "worst_gap_ms": round(max(gaps_ms) if gaps_ms else 0.0, 2),
        "stalls_1s": stalls_1s,
        "output_tokens": output_tokens,
        "elapsed_s": round(elapsed_s, 3),
        "text": "".join(text_parts),
    }


def run_shadow_benchmark(
    data_url: str,
    admin_url: str,
    model_id: str,
    workload_profile: dict[str, Any] | None = None,
    admin_token: str = "",
    preempt_guard: PreemptionGuard | None = None,
    include_canary: bool = True,
    max_tokens: int = 48,
    override_concurrency: int | None = None,
    override_turns: int | None = None,
) -> dict[str, Any]:
    """Runs workload-matched streaming shadow replay + precision canary + invariant snapshot."""
    pattern = infer_workload_pattern(workload_profile)
    concurrency = max(1, min(4, int(override_concurrency or pattern["concurrency"])))
    turns = max(1, min(4, int(override_turns or pattern["turns_per_worker"])))
    with_tools = bool(pattern.get("with_tools", True))

    canary = (
        run_precision_canary(data_url, model_id, admin_token=admin_token, preempt_guard=preempt_guard)
        if include_canary
        else {"passed": 0, "total": 0, "pass_rate": 1.0, "cases": []}
    )

    # Unique per-trial prefix nonce prevents cross-trial KV prefix-cache leakage between
    # baseline and candidate (both see identical cold turn 1 + warm turns 2..N reuse).
    trial_nonce = uuid.uuid4().hex[:12]
    prefix_repeats = max(1, min(4, int(pattern.get("prefix_repeats", 1))))
    tool_gap_pause_s = max(0.0, min(1.0, float(pattern.get("tool_gap_pause_s", 0.0))))

    def _preemptible_sleep(seconds: float) -> None:
        if seconds <= 0.0:
            return
        end_t = time.monotonic() + seconds
        while time.monotonic() < end_t:
            if preempt_guard:
                preempt_guard.check_or_raise()
            time.sleep(min(0.02, max(0.0, end_t - time.monotonic())))

    def _worker(worker_id: int) -> list[dict[str, Any]]:
        # For concurrent bursts, give worker 0 an extended prefix to simulate interleaved
        # cold-long-prompt vs short-hot-continuation contention on the scheduler.
        reps = prefix_repeats + (1 if concurrency >= 4 and worker_id == 0 else 0)
        expanded_prefix = "\n".join(
            f"# segment_{idx}: {SHARED_REPO_PREFIX}" for idx in range(reps)
        )
        history: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": f"# rsi_trial_nonce={trial_nonce}\n{expanded_prefix}\n# worker_slot={worker_id}",
            },
        ]
        out: list[dict[str, Any]] = []
        prompts = [
            f"Worker {worker_id} turn 1: Summarize the 4 repository invariants in 3 bullet points.",
            f"Worker {worker_id} turn 2: Explain how lock-free runtime knob updates avoid blocking decode.",
            f"Worker {worker_id} turn 3: List two metrics confirming zero swap and zero restore-write overlap.",
            f"Worker {worker_id} turn 4: Describe the rollback trigger criteria for canary monitoring.",
        ]
        for t_idx in range(turns):
            if preempt_guard:
                preempt_guard.check_or_raise()
            if t_idx > 0 and tool_gap_pause_s > 0.0:
                _preemptible_sleep(tool_gap_pause_s)
            history.append({"role": "user", "content": prompts[t_idx % len(prompts)]})
            res = _stream_probe_turn(
                data_url=data_url,
                model_id=model_id,
                messages=list(history),
                max_tokens=max_tokens,
                with_tools=(with_tools and t_idx == 0),
                admin_token=admin_token,
                preempt_guard=preempt_guard,
            )
            history.append({"role": "assistant", "content": res["text"][:256] or "Acknowledged."})
            out.append(res)
        return out

    t_wall0 = time.monotonic()
    turn_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_worker, wid) for wid in range(concurrency)]
        for fut in as_completed(futs):
            turn_results.extend(fut.result())
    wall_s = max(1e-6, time.monotonic() - t_wall0)

    if preempt_guard:
        preempt_guard.check_or_raise()

    ttfts = [r["ttft_ms"] for r in turn_results]
    all_gaps = [g for r in turn_results for g in r["gaps_ms"]]
    total_tokens = sum(int(r["output_tokens"]) for r in turn_results)
    stalls_1s = sum(int(r["stalls_1s"]) for r in turn_results)
    all_ok = all(r["ok"] for r in turn_results) and bool(turn_results)

    _, status_after = http_json("GET", f"{admin_url.rstrip('/')}/v1/status", timeout=5.0)
    if not isinstance(status_after, dict):
        status_after = {}

    return {
        "schema_version": 2,
        "profile": "rsi-shadow-v2",
        "pass": all_ok and (canary["pass_rate"] >= 1.0 if include_canary else True),
        "workload_pattern": pattern,
        "concurrency_used": concurrency,
        "turns_completed": len(turn_results),
        "wall_seconds": round(wall_s, 3),
        "metrics": {
            "ttft_p50_ms": _percentile(ttfts, 50.0),
            "ttft_p95_ms": _percentile(ttfts, 95.0),
            "gap_p99_ms": _percentile(all_gaps, 99.0),
            "worst_gap_ms": round(max(all_gaps) if all_gaps else 0.0, 2),
            "stalls_1s": stalls_1s,
            "aggregate_tok_s": round(total_tokens / wall_s, 2),
            "total_output_tokens": total_tokens,
        },
        "canary": canary,
        "status_after": {
            "swap_delta_mib": float(status_after.get("swap_delta_mib", 0.0)),
            "host_weight_shadow_mib": float(status_after.get("host_weight_shadow_mib", 0.0)),
            "restore_write_overlaps": int(status_after.get("restore_write_overlaps", 0)),
            "disk_spill_errors": int(status_after.get("disk_spill_errors", 0)),
            "ple_read_p99_ms": float(status_after.get("ple_read_p99_ms", 0.0)),
            "storage_io_status": str(status_after.get("storage_io_status", "ok")),
            "runtime_knobs_generation": int(status_after.get("runtime_knobs_generation", 0)),
        },
    }
