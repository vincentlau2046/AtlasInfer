#!/usr/bin/env python3
"""Long-Context Coding Agent Benchmark (64K / 128K / 256K / 512K / 768K / 1M).

Measures realistic single- and multi-lane Coding Agent workloads across long repository
contexts for AtlasInfer (Muse Glimmer 1.5 NVFP4 & Qwen4-35B-A3B NVFP4):
  - Calibrates tokens-per-line dynamically against the live server's tokenizer
  - Runs Turn 1 (Cold Prefill + Decode) and Turn 2+ (Warm Prefix Cache Hit + Decode)
  - Embeds two deterministic needles (40% and 85% depth) to guard numerical/mask correctness
  - Records Cold/Warm TTFT, Prefill tok/s, steady-state Decode tok/s, ITL P50/P99/max,
    stalls >= 1s, needle recall, and /v1/status VRAM/RSS/Swap/KV-pool/PLE/storage telemetry.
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
from typing import Any

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get_json(url: str, timeout: float = 20.0) -> dict[str, Any]:
    with opener.open(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def http_post_empty(url: str, timeout: float = 20.0) -> None:
    req = urllib.request.Request(
        url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with opener.open(req, timeout=timeout):
            pass
    except Exception:
        pass


def build_repo_context(
    run_tag: str, session_id: int, lines_needed: int
) -> tuple[str, str, str]:
    """Build a deterministic, unique C++ repository context with 2 depth needles."""
    lines_needed = max(16, lines_needed)
    seed = ((session_id + 1) * 2654435761) & 0xFFFFFFFF
    needle_mid = f"ATLAS_MID_{session_id:03d}_{(seed ^ 0x5A3C91E7) % 100000:05d}"
    needle_tail = f"ATLAS_TAIL_{session_id:03d}_{(seed ^ 0x1F84B2D3) % 100000:05d}"
    mid_idx = int(lines_needed * 0.40)
    tail_idx = int(lines_needed * 0.85)

    parts = [
        f"// === AtlasInfer Long-Context Coding Agent Workspace ({run_tag} / S{session_id:03d}) ===\n",
        f"// Unique repo fingerprint: {run_tag}_s{session_id:03d}_{seed:08x}\n",
        f"namespace atlas::longctx_{run_tag}_s{session_id:03d} {{\n",
    ]
    for i in range(lines_needed):
        h = (seed + i * 2654435761) & 0xFFFFFFFF
        if i == mid_idx:
            parts.append(
                f"// CRITICAL_NEEDLE_MID: session={session_id} token={needle_mid}\n"
            )
        elif i == tail_idx:
            parts.append(
                f"// CRITICAL_NEEDLE_TAIL: session={session_id} token={needle_tail}\n"
            )
        parts.append(
            f"struct RepoS{session_id:02d}Unit{i:05d} {{ "
            f"uint64_t hash = 0x{h:08x}ULL; int limit = {(i * 31 + session_id * 17) % 8192}; "
            f"int eval(int v) const {{ return ((v ^ limit) + {i}) & 0xFFFF; }} }};\n"
        )
    parts.append("} // namespace\n")
    return "".join(parts), needle_mid, needle_tail


def stream_chat_turn(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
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
    chunk_times: list[float] = []
    content_parts: list[str] = []
    usage: dict[str, Any] = {}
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
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        chunk_times.append(time.monotonic())
                        content_parts.append(piece)
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            detail = err.read().decode("utf-8", errors="replace")[:160]
        except Exception:
            pass
        return {
            "ok": False,
            "error": f"http_{err.code}:{detail}",
            "elapsed_ms": (time.monotonic() - t0) * 1000.0,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}:{str(exc)[:120]}",
            "elapsed_ms": (time.monotonic() - t0) * 1000.0,
        }

    t_end = time.monotonic()
    text = "".join(content_parts)
    out_toks = int(usage.get("completion_tokens", len(chunk_times)))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    if not done or out_toks <= 0:
        return {
            "ok": False,
            "error": f"incomplete_stream(done={done},out={out_toks})",
            "elapsed_ms": (t_end - t0) * 1000.0,
        }

    ttft_ms = (chunk_times[0] - t0) * 1000.0 if chunk_times else (t_end - t0) * 1000.0
    # Steady-state decode excludes TTFT (first emitted token is accounted to prefill/TTFT).
    if chunk_times and out_toks > 1:
        decode_s = max(1e-6, t_end - chunk_times[0])
        decode_tps = (out_toks - 1) / decode_s
    else:
        decode_s = max(1e-6, t_end - t0)
        decode_tps = out_toks / decode_s
    gaps_ms = [(b - a) * 1000.0 for a, b in zip(chunk_times, chunk_times[1:])]
    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "elapsed_ms": (t_end - t0) * 1000.0,
        "decode_tps": decode_tps,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "output_tokens": out_toks,
        "gaps_ms": gaps_ms,
        "content": text,
    }


def calibrate_tokens_per_line(
    base_url: str, model: str, run_tag: str, timeout_s: float
) -> tuple[float, int]:
    """Measure exact prompt tokens for 100 struct lines against the live server."""
    probe_lines = 100
    ctx, _, _ = build_repo_context(f"cal_{run_tag}", 0, probe_lines)
    messages = [
        {"role": "system", "content": "You are a concise C++ coding assistant.\n\n" + ctx},
        {"role": "user", "content": "Reply with OK."},
    ]
    res = stream_chat_turn(base_url, model, messages, max_tokens=4, timeout_s=min(timeout_s, 120.0))
    if not res.get("ok") or res.get("prompt_tokens", 0) <= 0:
        raise RuntimeError(f"tokenizer calibration probe failed: {res}")
    # Also measure overhead with 0 lines? Approximate overhead as ~90 tokens.
    overhead = 90
    tpl = max(10.0, (res["prompt_tokens"] - overhead) / float(probe_lines))
    return tpl, overhead


def pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(s[idx], 2)


def run_session(
    base_url: str,
    model: str,
    run_tag: str,
    session_id: int,
    lines_needed: int,
    turns: int,
    max_tokens: int,
    tool_gap_s: float,
    timeout_s: float,
) -> list[dict[str, Any]]:
    ctx, needle_mid, needle_tail = build_repo_context(run_tag, session_id, lines_needed)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a concise systems C++ coding assistant. "
                "Answer accurately using the provided repository snapshot.\n\n" + ctx
            ),
        },
        {
            "role": "user",
            "content": (
                "Turn 1: Find CRITICAL_NEEDLE_MID and CRITICAL_NEEDLE_TAIL in the repository. "
                "Print both exact token strings on the first line, then write a concise 8-line "
                "C++ unit test function checking Repo Unit0::eval() and Unit1::eval() bounds."
            ),
        },
    ]
    followups = [
        (
            "Turn 2 (after compiler check): Repeat both exact needle tokens on line 1, then "
            "write a concise 8-line thread-safe C++ batch evaluator over Unit0..Unit3 with "
            "explicit overflow checks."
        ),
        (
            "Turn 3 (code review): Repeat both exact needle tokens on line 1, then list 4 "
            "concrete performance/memory invariants for this module."
        ),
    ]
    out: list[dict[str, Any]] = []
    for t in range(turns):
        if t > 0 and tool_gap_s > 0:
            time.sleep(tool_gap_s)
        res = stream_chat_turn(base_url, model, messages, max_tokens, timeout_s)
        text = res.get("content", "")
        res["session_id"] = session_id
        res["turn"] = t + 1
        res["mid_hit"] = bool(res.get("ok") and needle_mid in text)
        res["tail_hit"] = bool(res.get("ok") and needle_tail in text)
        res["needle_hit"] = res["mid_hit"] and res["tail_hit"]
        # Drop large response text from summary stats after needle check
        res.pop("content", None)
        out.append(res)
        if not res.get("ok"):
            break
        messages.append({"role": "assistant", "content": text})
        if t + 1 < turns:
            messages.append({"role": "user", "content": followups[t % len(followups)]})
    return out


def extract_status_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    def delta_int(key: str) -> int:
        return int(after.get(key, 0) or 0) - int(before.get(key, 0) or 0)

    out: dict[str, Any] = {
        "vram_used_mib": round(float(after.get("vram_used_mib", 0.0) or 0.0), 1),
        "kv_pool_total_tokens": int(after.get("kv_pool_total_tokens", 0) or 0),
        "peak_cgroup_anon_mib": round(float(after.get("peak_cgroup_anon_mib", 0.0) or 0.0), 1),
        "cgroup_file_mib": round(float(after.get("cgroup_file_mib", 0.0) or 0.0), 1),
        "swap_delta_mib": round(float(after.get("swap_delta_mib", 0.0) or 0.0), 2),
        "host_weight_shadow_mib": round(float(after.get("host_weight_shadow_mib", 0.0) or 0.0), 3),
        "spill_async_delta": delta_int("spill_async_count"),
        "spill_sync_delta": delta_int("spill_sync_count"),
        "restore_read_delta": delta_int("restore_read_count"),
        "restore_write_overlaps": int(after.get("restore_write_overlaps", 0) or 0),
        "prefill_stall_events": int(after.get("prefill_stall_events", 0) or 0),
        "storage_io_status": after.get("storage_io_status", "unknown"),
    }
    if "ple_read_p99_ms" in after:
        out["ple_read_p99_ms"] = round(float(after.get("ple_read_p99_ms", 0.0) or 0.0), 2)
    for k in (
        "spec_accepted_tokens",
        "spec_drafted_tokens",
        "spec_rounds",
        "kv_stream_h2d_ms",
        "kv_stream_bytes",
    ):
        if k in after:
            out[f"{k}_delta"] = delta_int(k)
    return out


def run_cell(
    *,
    base_url: str,
    admin_url: str,
    model: str,
    run_tag: str,
    context_k: int,
    concurrency: int,
    turns: int,
    max_tokens: int,
    tool_gap_s: float,
    timeout_s: float,
    tokens_per_line: float,
    overhead_tokens: int,
    session_offset: int,
) -> dict[str, Any]:
    target_tokens = context_k * 1024
    # Leave ~100 tokens for user prompt so Turn 1 stays right around target_tokens.
    lines_needed = max(16, int(round((target_tokens - overhead_tokens - 60) / tokens_per_line)))
    http_post_empty(f"{admin_url.rstrip('/')}/admin/metrics/reset")
    status_before = http_get_json(f"{admin_url.rstrip('/')}/v1/status")

    t0 = time.monotonic()
    all_turns: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                run_session,
                base_url,
                model,
                f"{run_tag}_c{context_k}k_b{concurrency}",
                session_offset + idx,
                lines_needed,
                turns,
                max_tokens,
                tool_gap_s,
                timeout_s,
            )
            for idx in range(concurrency)
        ]
        for fut in as_completed(futs):
            all_turns.extend(fut.result())
    wall_s = time.monotonic() - t0
    status_after = http_get_json(f"{admin_url.rstrip('/')}/v1/status")

    ok_turns = [r for r in all_turns if r.get("ok")]
    failed_turns = [r for r in all_turns if not r.get("ok")]
    cold_turns = [r for r in ok_turns if r["turn"] == 1]
    warm_turns = [r for r in ok_turns if r["turn"] > 1]

    cold_prompts = [float(r["prompt_tokens"]) for r in cold_turns]
    cold_ttfts = [float(r["ttft_ms"]) for r in cold_turns]
    warm_ttfts = [float(r["ttft_ms"]) for r in warm_turns]
    cold_prefill_rates = [
        (r["prompt_tokens"] - r["cached_tokens"]) / max(1e-6, r["ttft_ms"] / 1000.0)
        for r in cold_turns
    ]
    all_decode_tps = [float(r["decode_tps"]) for r in ok_turns]
    cold_decode_tps = [float(r["decode_tps"]) for r in cold_turns]
    warm_decode_tps = [float(r["decode_tps"]) for r in warm_turns]
    all_gaps = [g for r in ok_turns for g in r.get("gaps_ms", [])]

    warm_prompt_sum = sum(r["prompt_tokens"] for r in warm_turns)
    warm_cached_sum = sum(r["cached_tokens"] for r in warm_turns)
    total_out = sum(r["output_tokens"] for r in ok_turns)
    needle_hits = sum(1 for r in ok_turns if r.get("needle_hit"))
    mid_hits = sum(1 for r in ok_turns if r.get("mid_hit"))
    tail_hits = sum(1 for r in ok_turns if r.get("tail_hit"))

    err_counts: dict[str, int] = {}
    for f in failed_turns:
        k = f.get("error", "unknown")
        err_counts[k] = err_counts.get(k, 0) + 1

    cell = {
        "context_k": context_k,
        "concurrency": concurrency,
        "turns": turns,
        "requests_ok": len(ok_turns),
        "requests_failed": len(failed_turns),
        "error_breakdown": err_counts,
        "wall_s": round(wall_s, 2),
        "actual_prompt_tokens_p50": int(round(pct(cold_prompts, 0.50) or 0)),
        "cold_cached_tokens_max": max((r["cached_tokens"] for r in cold_turns), default=0),
        "cold_ttft_p50_ms": pct(cold_ttfts, 0.50),
        "cold_ttft_max_ms": pct(cold_ttfts, 1.00),
        "cold_prefill_tps_p50": pct(cold_prefill_rates, 0.50),
        "warm_ttft_p50_ms": pct(warm_ttfts, 0.50),
        "warm_ttft_max_ms": pct(warm_ttfts, 1.00),
        "warm_prefix_hit_pct": (
            round(100.0 * warm_cached_sum / warm_prompt_sum, 2) if warm_prompt_sum else 0.0
        ),
        "decode_tps_p50": pct(all_decode_tps, 0.50),
        "cold_decode_tps_p50": pct(cold_decode_tps, 0.50),
        "warm_decode_tps_p50": pct(warm_decode_tps, 0.50),
        "aggregate_output_tps": round(total_out / max(1e-6, wall_s), 2),
        "itl_p50_ms": pct(all_gaps, 0.50),
        "itl_p99_ms": pct(all_gaps, 0.99),
        "itl_max_ms": pct(all_gaps, 1.00),
        "stalls_1s": sum(1 for g in all_gaps if g >= 1000.0),
        "needle_recall": f"{needle_hits}/{len(ok_turns)}",
        "needle_mid_recall": f"{mid_hits}/{len(ok_turns)}",
        "needle_tail_recall": f"{tail_hits}/{len(ok_turns)}",
    }
    cell.update(extract_status_delta(status_before, status_after))
    return cell


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    header = (
        "| Ctx | BS | Prompt Toks | Cold TTFT (ms) | Prefill (tok/s) | Warm TTFT (ms) | "
        "Hit% | Decode (tok/s) | ITL P99 (ms) | Needle | VRAM (MiB) | Swap | OK |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for r in results:
        rows.append(
            f"| {r['context_k']}K | {r['concurrency']} | {r['actual_prompt_tokens_p50']} | "
            f"{r['cold_ttft_p50_ms']} | {r['cold_prefill_tps_p50']} | {r['warm_ttft_p50_ms']} | "
            f"{r['warm_prefix_hit_pct']}% | {r['decode_tps_p50']} | {r['itl_p99_ms']} | "
            f"{r['needle_recall']} | {r['vram_used_mib']} | {r['swap_delta_mib']} | "
            f"{r['requests_ok']}/{r['requests_ok'] + r['requests_failed']} |"
        )
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:18990")
    ap.add_argument("--admin-url", default="http://127.0.0.1:18991")
    ap.add_argument("--model", required=True)
    ap.add_argument("--preset-label", default="", help="Optional preset/build label stored in report")
    ap.add_argument("--contexts", default="64,128,256,480", help="Comma-separated context sizes in K tokens")
    ap.add_argument("--concurrency", default="1", help="Comma-separated concurrency levels (same length as --contexts or length 1)")
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--tool-gap-s", type=float, default=0.5)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--run-tag", default=None, help="Unique salt tag to guarantee cold Turn 1")
    ap.add_argument("--output", type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    if len(concurrencies) == 1:
        pairs = [(c, concurrencies[0]) for c in contexts]
    elif len(concurrencies) == len(contexts):
        pairs = list(zip(contexts, concurrencies))
    else:
        raise SystemExit("--concurrency must have 1 value or match --contexts length")

    run_tag = args.run_tag or f"r{int(time.time()) % 1000000}"
    tpl, overhead = calibrate_tokens_per_line(args.base_url, args.model, run_tag, args.timeout_s)
    status_init = http_get_json(f"{args.admin_url.rstrip('/')}/v1/status")
    print(
        f"[bench_longctx_agent] model={args.model} label={args.preset_label or '-'} "
        f"run_tag={run_tag} calibrated={tpl:.2f} tok/line (overhead={overhead}) "
        f"init_vram={status_init.get('vram_used_mib')} MiB",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    cursor = 10
    for ctx_k, bs in pairs:
        print(f"  -> running {ctx_k}K x BS={bs} ({args.turns} turns, max_tokens={args.max_tokens})...", flush=True)
        cell = run_cell(
            base_url=args.base_url,
            admin_url=args.admin_url,
            model=args.model,
            run_tag=run_tag,
            context_k=ctx_k,
            concurrency=bs,
            turns=args.turns,
            max_tokens=args.max_tokens,
            tool_gap_s=args.tool_gap_s,
            timeout_s=args.timeout_s,
            tokens_per_line=tpl,
            overhead_tokens=overhead,
            session_offset=cursor,
        )
        cursor += bs + 4
        results.append(cell)
        print(
            f"     done: prompt={cell['actual_prompt_tokens_p50']} "
            f"cold_ttft={cell['cold_ttft_p50_ms']}ms ({cell['cold_prefill_tps_p50']} tok/s) "
            f"warm_ttft={cell['warm_ttft_p50_ms']}ms ({cell['warm_prefix_hit_pct']}% hit) "
            f"decode={cell['decode_tps_p50']} tok/s itl_p99={cell['itl_p99_ms']}ms "
            f"needle={cell['needle_recall']} vram={cell['vram_used_mib']}MiB swap={cell['swap_delta_mib']}",
            flush=True,
        )

    print("\n" + format_markdown_table(results) + "\n", flush=True)
    report = {
        "model": args.model,
        "preset_label": args.preset_label,
        "run_tag": run_tag,
        "calibrated_tokens_per_line": round(tpl, 3),
        "init_status": {
            k: status_init.get(k)
            for k in (
                "vram_used_mib",
                "kv_pool_total_tokens",
                "peak_cgroup_anon_mib",
                "swap_delta_mib",
                "storage_io_status",
            )
            if k in status_init
        },
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.output}", flush=True)

    return 0 if all(r["requests_failed"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
