#!/usr/bin/env python3
"""C1 / C2 / C4 / C6 / C8 512K Aggregate-Context Multi-Agent Concurrency Stress Benchmark.

Models realistic local Coding Agent parallel multitasking where 1..8 independent agent sessions
each maintain distinct large repository contexts (~56K-60K tokens per session on Muse 1.5's
8x64K = 512K VRAM KV pool, or configurable per-session token target), run multiple sequential
turns with simulated tool-execution gaps, and optionally oversubscribe GPU slots to exercise
Tier-2 pinned host cache and Tier-3 NVMe spill/restore under concurrent load.

Collects per-concurrency stability, throughput, cold vs warm TTFT, inter-token stall tails,
error/timeout breakdown, VRAM/Cgroup memory peaks, and storage I/O spill/yield/overlap counters.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get_json(url: str, timeout: float = 15.0) -> dict:
    with opener.open(url, timeout=timeout) as r:
        return json.loads(r.read())


def http_post_empty(url: str, timeout: float = 15.0) -> None:
    req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    try:
        with opener.open(req, timeout=timeout):
            pass
    except Exception:
        pass


def build_distinct_repo_context(session_id: int, approx_tokens: int) -> tuple[str, str]:
    """Build a deterministic, non-overlapping C++ repository snapshot of ~approx_tokens."""
    # Measured on Muse Glimmer 1.5 & Qwen4 BPE tokenizers: ~49 tokens per struct line.
    lines_needed = max(8, approx_tokens // 50)
    header = (
        f"// === Coding Agent Workspace Session #{session_id} ===\n"
        f"// Unique repo digest: atlas_repo_s{session_id:03d}_seed{(session_id * 2654435761) & 0xffffffff:08x}\n"
        f"namespace atlas::workspace_s{session_id:03d} {{\n"
    )
    chunks = [header]
    needle = f"ATLAS_S{session_id:03d}_CHECK_{(session_id * 9973 + 104729) % 100000:05d}"
    needle_pos = lines_needed // 2
    for i in range(lines_needed):
        h = ((session_id + 1) * 1000003 + i * 2654435761) & 0xFFFFFFFF
        if i == needle_pos:
            chunks.append(
                f"// CRITICAL_SESSION_TOKEN: session={session_id} secret_tag={needle}\n"
            )
        chunks.append(
            f"struct ModuleS{session_id:02d}Node{i:04d} {{ "
            f"uint64_t key = 0x{h:08x}ULL; int budget = {(i * 17 + session_id * 13) % 4096}; "
            f"int compute(int x) const {{ return (x ^ budget) + {i}; }} }};\n"
        )
    chunks.append("} // namespace\n")
    return "".join(chunks), needle


def stream_chat_turn(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout_s: float,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    token_times: list[float] = []
    content_parts: list[str] = []
    usage: dict = {}
    done = False
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            for raw in resp:
                if not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                ev = json.loads(payload)
                if ev.get("error"):
                    return {
                        "ok": False,
                        "error": f"sse_error:{ev['error']}",
                        "elapsed_ms": (time.monotonic() - t0) * 1000.0,
                    }
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    chunk = delta.get("content") or delta.get("reasoning_content") or ""
                    if chunk:
                        token_times.append(time.monotonic())
                        content_parts.append(chunk)
    except urllib.error.HTTPError as err:
        return {
            "ok": False,
            "error": f"http_{err.code}",
            "elapsed_ms": (time.monotonic() - t0) * 1000.0,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}:{str(exc)[:80]}",
            "elapsed_ms": (time.monotonic() - t0) * 1000.0,
        }
    t_end = time.monotonic()
    text = "".join(content_parts)
    out_toks = int(usage.get("completion_tokens", len(token_times)))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    if not done or out_toks <= 0:
        return {
            "ok": False,
            "error": f"incomplete_stream(done={done},out={out_toks})",
            "elapsed_ms": (t_end - t0) * 1000.0,
        }
    ttft_ms = (token_times[0] - t0) * 1000.0 if token_times else (t_end - t0) * 1000.0
    decode_s = max(1e-6, t_end - token_times[0]) if token_times else max(1e-6, t_end - t0)
    gaps_ms = [(b - a) * 1000.0 for a, b in zip(token_times, token_times[1:])]
    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "elapsed_ms": (t_end - t0) * 1000.0,
        "decode_tps": out_toks / decode_s,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "output_tokens": out_toks,
        "gaps_ms": gaps_ms,
        "content": text,
    }


def run_agent_session(
    base_url: str,
    model: str,
    session_id: int,
    approx_prompt_tokens: int,
    turns: int,
    max_tokens: int,
    tool_gap_s: float,
    timeout_s: float,
) -> list[dict]:
    code_ctx, needle = build_distinct_repo_context(session_id, approx_prompt_tokens)
    messages = [
        {
            "role": "system",
            "content": "You are a concise C++ coding assistant. Answer accurately using the provided workspace code.\n\n" + code_ctx,
        },
        {
            "role": "user",
            "content": (
                "Turn 1: Locate CRITICAL_SESSION_TOKEN in the workspace, return the exact secret_tag, "
                "and briefly summarize ModuleS Node 0's compute() behavior in 2 sentences."
            ),
        },
    ]
    followups = [
        "Turn 2 (after running unit tests): Now write a short 3-line C++ helper validating budget bounds for Node 1 and repeat the exact secret_tag.",
        "Turn 3 (final patch review): Confirm the patch is thread-safe, cite Node 2's key, and output the secret_tag one last time.",
        "Turn 4 (cleanup check): Summarize the 3 nodes inspected in 2 concise bullet points.",
    ]
    results = []
    for t in range(turns):
        if t > 0 and tool_gap_s > 0:
            time.sleep(tool_gap_s)
        res = stream_chat_turn(base_url, model, messages, max_tokens, timeout_s)
        res["session_id"] = session_id
        res["turn"] = t + 1
        res["needle_hit"] = res.get("ok", False) and (needle in res.get("content", ""))
        results.append(res)
        if not res.get("ok"):
            break
        messages.append({"role": "assistant", "content": res["content"]})
        if t + 1 < turns:
            messages.append({"role": "user", "content": followups[t % len(followups)]})
    return results


def pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(s[idx], 2)


def run_level(
    base_url: str,
    admin_url: str,
    model: str,
    concurrency: int,
    sessions: int,
    approx_prompt_tokens: int,
    turns: int,
    max_tokens: int,
    tool_gap_s: float,
    timeout_s: float,
    session_offset: int,
    interleave_waves: bool = False,
) -> dict:
    http_post_empty(f"{admin_url.rstrip('/')}/admin/metrics/reset")
    status_before = http_get_json(f"{admin_url.rstrip('/')}/v1/status")

    t0 = time.monotonic()
    all_turns: list[dict] = []
    if not interleave_waves:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(
                    run_agent_session,
                    base_url,
                    model,
                    session_offset + idx,
                    approx_prompt_tokens,
                    turns,
                    max_tokens,
                    tool_gap_s,
                    timeout_s,
                )
                for idx in range(sessions)
            ]
            for fut in as_completed(futs):
                all_turns.extend(fut.result())
    else:
        # Interleaved wave mode: all `sessions` finish Turn k before Turn k+1 begins, forcing
        # real multi-task context switching across VRAM slots, Tier-2 host cache, and Tier-3 NVMe.
        followups = [
            "Turn 2 (after running unit tests): Now write a short 3-line C++ helper validating budget bounds for Node 1 and repeat the exact secret_tag.",
            "Turn 3 (final patch review): Confirm the patch is thread-safe, cite Node 2's key, and output the secret_tag one last time.",
            "Turn 4 (cleanup check): Summarize the 3 nodes inspected in 2 concise bullet points.",
        ]
        state = []
        for idx in range(sessions):
            sid = session_offset + idx
            code_ctx, needle = build_distinct_repo_context(sid, approx_prompt_tokens)
            state.append({
                "sid": sid,
                "needle": needle,
                "alive": True,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a concise C++ coding assistant. Answer accurately using the provided workspace code.\n\n" + code_ctx,
                    },
                    {
                        "role": "user",
                        "content": (
                            "Turn 1: Locate CRITICAL_SESSION_TOKEN in the workspace, return the exact secret_tag, "
                            "and briefly summarize ModuleS Node 0's compute() behavior in 2 sentences."
                        ),
                    },
                ],
            })
        for t in range(turns):
            if t > 0 and tool_gap_s > 0:
                time.sleep(tool_gap_s)
            wave_items = [s for s in state if s["alive"]]
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                fut_map = {
                    pool.submit(
                        stream_chat_turn, base_url, model, list(s["messages"]), max_tokens, timeout_s
                    ): s
                    for s in wave_items
                }
                for fut in as_completed(fut_map):
                    s = fut_map[fut]
                    res = fut.result()
                    res["session_id"] = s["sid"]
                    res["turn"] = t + 1
                    res["needle_hit"] = res.get("ok", False) and (s["needle"] in res.get("content", ""))
                    all_turns.append(res)
                    if res.get("ok"):
                        s["messages"].append({"role": "assistant", "content": res["content"]})
                        if t + 1 < turns:
                            s["messages"].append({"role": "user", "content": followups[t % len(followups)]})
                    else:
                        s["alive"] = False
    wall_s = time.monotonic() - t0
    status_after = http_get_json(f"{admin_url.rstrip('/')}/v1/status")

    ok_turns = [r for r in all_turns if r.get("ok")]
    failed_turns = [r for r in all_turns if not r.get("ok")]
    cold_ttft = [r["ttft_ms"] for r in ok_turns if r["turn"] == 1]
    warm_ttft = [r["ttft_ms"] for r in ok_turns if r["turn"] > 1]
    all_ttft = [r["ttft_ms"] for r in ok_turns]
    decode_tps = [r["decode_tps"] for r in ok_turns]
    all_gaps = [g for r in ok_turns for g in r.get("gaps_ms", [])]

    total_prompt = sum(r["prompt_tokens"] for r in ok_turns)
    total_cached = sum(r["cached_tokens"] for r in ok_turns)
    warm_prompt = sum(r["prompt_tokens"] for r in ok_turns if r["turn"] > 1)
    warm_cached = sum(r["cached_tokens"] for r in ok_turns if r["turn"] > 1)
    total_out = sum(r["output_tokens"] for r in ok_turns)
    cold_prompt_sum = sum(r["prompt_tokens"] for r in ok_turns if r["turn"] == 1)

    err_counts: dict[str, int] = {}
    for f in failed_turns:
        k = f.get("error", "unknown")
        err_counts[k] = err_counts.get(k, 0) + 1

    needle_turns = [r for r in ok_turns if r["turn"] <= 3]
    needle_hits = sum(1 for r in needle_turns if r.get("needle_hit"))

    return {
        "concurrency": concurrency,
        "sessions": sessions,
        "turns_per_session": turns,
        "approx_prompt_tokens": approx_prompt_tokens,
        "active_context_tokens_sum": cold_prompt_sum,
        "requests_ok": len(ok_turns),
        "requests_failed": len(failed_turns),
        "error_breakdown": err_counts,
        "needle_recall": f"{needle_hits}/{len(needle_turns)}",
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "warm_prefix_hit_pct": round(100.0 * warm_cached / warm_prompt, 2) if warm_prompt else 0.0,
        "total_output_tokens": total_out,
        "aggregate_output_tps": round(total_out / wall_s, 2) if wall_s > 0 else 0.0,
        "aggregate_prefill_tps": round((total_prompt - total_cached) / wall_s, 2) if wall_s > 0 else 0.0,
        "per_session_decode_tps_p50": pct(decode_tps, 0.50),
        "cold_ttft_p50_ms": pct(cold_ttft, 0.50),
        "cold_ttft_max_ms": pct(cold_ttft, 1.00),
        "warm_ttft_p50_ms": pct(warm_ttft, 0.50),
        "warm_ttft_p95_ms": pct(warm_ttft, 0.95),
        "ttft_p95_ms": pct(all_ttft, 0.95),
        "gap_p99_ms": pct(all_gaps, 0.99),
        "gap_max_ms": pct(all_gaps, 1.00),
        "stalls_1s": sum(1 for g in all_gaps if g >= 1000.0),
        "stalls_2s": sum(1 for g in all_gaps if g >= 2000.0),
        "vram_used_mib": round(float(status_after.get("vram_used_mib", 0.0)), 1),
        "kv_pool_total_tokens": int(status_after.get("kv_pool_total_tokens", 0)),
        "peak_cgroup_anon_mib": round(float(status_after.get("peak_cgroup_anon_mib", 0.0)), 1),
        "cgroup_file_mib": round(float(status_after.get("cgroup_file_mib", 0.0)), 1),
        "host_weight_shadow_mib": round(float(status_after.get("host_weight_shadow_mib", 0.0)), 3),
        "swap_delta_mib": round(float(status_after.get("swap_delta_mib", 0.0)), 2),
        "spill_async_delta": int(status_after.get("spill_async_count", 0)) - int(status_before.get("spill_async_count", 0)),
        "spill_sync_delta": int(status_after.get("spill_sync_count", 0)) - int(status_before.get("spill_sync_count", 0)),
        "spill_sync_wait_ms_max": round(float(status_after.get("spill_sync_wait_ms_max", 0.0)), 2),
        "restore_read_delta": int(status_after.get("restore_read_count", 0)) - int(status_before.get("restore_read_count", 0)),
        "restore_read_ms_max": round(float(status_after.get("restore_read_ms_max", 0.0)), 2),
        "spill_read_yields_delta": int(status_after.get("spill_read_yields", 0)) - int(status_before.get("spill_read_yields", 0)),
        "restore_write_overlaps": int(status_after.get("restore_write_overlaps", 0)),
        "prefill_stall_events": int(status_after.get("prefill_stall_events", 0)),
        "storage_io_status": status_after.get("storage_io_status", "unknown"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:18990")
    ap.add_argument("--admin-url", default="http://127.0.0.1:18991")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b-nvfp4")
    ap.add_argument("--levels", default="1,2,4,6,8", help="Comma-separated concurrency levels")
    ap.add_argument("--prompt-tokens", type=int, default=56000, help="Approx tokens per session (8x58K ~ 464K-500K / 512K pool)")
    ap.add_argument("--sessions-mult", type=int, default=1, help="Sessions = concurrency * sessions_mult (>1 forces slot churn & disk spill)")
    ap.add_argument("--interleave-waves", action="store_true", help="Synchronize turn waves across sessions to force real multi-task context switching")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--tool-gap-s", type=float, default=0.8)
    ap.add_argument("--timeout-s", type=float, default=300.0)
    ap.add_argument("--output", type=Path, help="Optional JSON report path")
    args = ap.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    report = {
        "model": args.model,
        "prompt_tokens_target": args.prompt_tokens,
        "turns": args.turns,
        "max_tokens": args.max_tokens,
        "sessions_mult": args.sessions_mult,
        "results": [],
    }
    session_cursor = 100
    for c in levels:
        sessions = c * args.sessions_mult
        row = run_level(
            args.base_url,
            args.admin_url,
            args.model,
            concurrency=c,
            sessions=sessions,
            approx_prompt_tokens=args.prompt_tokens,
            turns=args.turns,
            max_tokens=args.max_tokens,
            tool_gap_s=args.tool_gap_s,
            timeout_s=args.timeout_s,
            session_offset=session_cursor,
            interleave_waves=args.interleave_waves,
        )
        session_cursor += sessions + 10
        report["results"].append(row)
        print(f"STRESS_ROW C={c} sessions={sessions}: {json.dumps(row)}", flush=True)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    total_fail = sum(r["requests_failed"] for r in report["results"])
    print(f"STRESS_SUMMARY total_failed={total_fail}", flush=True)
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
