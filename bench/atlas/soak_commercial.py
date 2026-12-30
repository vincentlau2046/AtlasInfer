#!/usr/bin/env python3
"""AtlasInfer commercial multi-cycle soak, cancel, SSE abort & leak verification suite.

Exercises a live AtlasInfer server across repeated cycles of:
  1. Concurrent multi-turn OpenAI (/v1/chat/completions) & Anthropic (/v1/messages)
     streaming workloads with shared coding prefixes and varying lengths.
  2. Deliberate mid-stream SSE client socket aborts (TCP disconnect after 2 tokens)
     verifying server survives cleanly and reclaims slots promptly.
  3. Explicit active-request cancellation via `POST /v1/requests/{id}/cancel`
     measuring slot reclamation latency (`active_requests == 0` within budget).
  4. Periodic telemetry sampling (`/v1/status`, `/debug/memory`, `/debug/slots`,
     `/metrics`, and optional container FD count) to assert flat resource curves
     (zero VRAM leak, zero Cgroup anon leak, zero swap delta, zero FD leak, disk
     usage within quota, zero unexpected errors).

Outputs structured JSON summary (and optional --output file).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import http.client
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    hdrs = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except json.JSONDecodeError:
            return err.code, raw


def stream_openai_turn(
    data_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout: float = 120.0,
) -> dict[str, Any]:
    url = f"{data_url.rstrip('/')}/v1/chat/completions"
    body = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    times: list[float] = []
    text_parts: list[str] = []
    done = False
    out_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"OpenAI HTTP {resp.status}")
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            ev = json.loads(payload)
            usage = ev.get("usage") or {}
            if usage.get("completion_tokens"):
                out_tokens = int(usage["completion_tokens"])
            choices = ev.get("choices") or []
            if choices:
                chunk = (choices[0].get("delta") or {}).get("content") or ""
                if chunk:
                    times.append(time.monotonic())
                    text_parts.append(chunk)
    if not done or (out_tokens == 0 and not text_parts):
        raise RuntimeError(f"Incomplete OpenAI SSE stream: done={done} tokens={out_tokens}")
    gaps = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    return {
        "protocol": "openai",
        "ok": True,
        "ttft_ms": round((times[0] - t0) * 1000.0, 2) if times else 0.0,
        "total_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "max_gap_ms": round(max(gaps), 2) if gaps else 0.0,
        "stalls_1s": sum(1 for g in gaps if g >= 1000.0),
        "tokens": out_tokens or len(text_parts),
        "text": "".join(text_parts),
    }


def stream_anthropic_turn(
    data_url: str,
    model_id: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout: float = 120.0,
) -> dict[str, Any]:
    url = f"{data_url.rstrip('/')}/v1/messages"
    body = {
        "model": model_id,
        "system": system_prompt,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": "atlas-soak",
        },
        method="POST",
    )
    t0 = time.monotonic()
    times: list[float] = []
    text_parts: list[str] = []
    done = False
    out_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Anthropic HTTP {resp.status}")
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            ev = json.loads(raw[5:])
            if ev.get("type") == "message_stop":
                done = True
            usage = ev.get("usage") or {}
            if usage.get("output_tokens"):
                out_tokens = int(usage["output_tokens"])
            delta = ev.get("delta") or {}
            chunk = delta.get("text") or delta.get("thinking") or delta.get("partial_json") or ""
            if chunk:
                times.append(time.monotonic())
                text_parts.append(chunk)
    if not done or (out_tokens == 0 and not text_parts):
        raise RuntimeError(f"Incomplete Anthropic SSE stream: done={done} tokens={out_tokens}")
    gaps = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    return {
        "protocol": "anthropic",
        "ok": True,
        "ttft_ms": round((times[0] - t0) * 1000.0, 2) if times else 0.0,
        "total_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "max_gap_ms": round(max(gaps), 2) if gaps else 0.0,
        "stalls_1s": sum(1 for g in gaps if g >= 1000.0),
        "tokens": out_tokens or len(text_parts),
        "text": "".join(text_parts),
    }


def inject_mid_stream_sse_abort(
    data_url: str,
    model_id: str,
    prefix: str,
    abort_after_chunks: int = 3,
) -> dict[str, Any]:
    """Open an SSE stream, read N delta chunks, then abruptly close TCP socket."""
    parsed = urllib.parse.urlparse(data_url)
    conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 8080, timeout=60)
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": "Write a comprehensive 400-line Python HTTP router with detailed comments."},
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    t0 = time.monotonic()
    chunks_seen = 0
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"Abort test got HTTP {resp.status}")
        while chunks_seen < abort_after_chunks:
            line = resp.readline()
            if not line:
                break
            if line.startswith(b"data:") and b'"content"' in line:
                chunks_seen += 1
        # Hard drop underlying TCP socket mid-stream
        if conn.sock is not None:
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.sock.close()
    finally:
        conn.close()
    return {
        "ok": chunks_seen >= 1,
        "chunks_before_abort": chunks_seen,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def wait_slots_idle(admin_url: str, timeout_s: float = 5.0) -> tuple[bool, float]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        code, st = http_json("GET", f"{admin_url.rstrip('/')}/v1/status", timeout=5.0)
        if code == 200 and isinstance(st, dict) and int(st.get("active_requests", 0)) == 0:
            return True, round((time.monotonic() - t0) * 1000.0, 2)
        time.sleep(0.02)
    return False, round((time.monotonic() - t0) * 1000.0, 2)


def test_explicit_request_cancel(
    data_url: str,
    admin_url: str,
    model_id: str,
    prefix: str,
    cancel_id: str,
) -> dict[str, Any]:
    """Launch a long stream with X-Request-ID, issue POST /v1/requests/:id/cancel, measure reclaim."""
    parsed = urllib.parse.urlparse(data_url)
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": "Generate a very long 600-line Rust B-Tree implementation step by step."},
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")

    started_evt_ms: list[float] = []
    stream_done_ms: list[float] = []
    stream_err: list[str] = []

    def _reader() -> None:
        conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 8080, timeout=60)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", "X-Request-ID": cancel_id},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                stream_err.append(f"HTTP {resp.status}")
                return
            t_open = time.monotonic()
            for raw in resp:
                if raw.startswith(b"data:") and not started_evt_ms:
                    started_evt_ms.append((time.monotonic() - t_open) * 1000.0)
            stream_done_ms.append(time.monotonic())
        except Exception as exc:
            stream_err.append(str(exc))
            stream_done_ms.append(time.monotonic())
        finally:
            conn.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_reader)
        # Wait until first SSE chunk arrives (request is actively decoding)
        wait_t0 = time.monotonic()
        while not started_evt_ms and not fut.done() and (time.monotonic() - wait_t0) < 30.0:
            time.sleep(0.02)
        cancel_t0 = time.monotonic()
        cancel_code, cancel_body = http_json(
            "POST", f"{data_url.rstrip('/')}/v1/requests/{cancel_id}/cancel", timeout=10.0
        )
        fut.result(timeout=15.0)
        idle_ok, idle_ms = wait_slots_idle(admin_url, timeout_s=5.0)
        total_reclaim_ms = round((time.monotonic() - cancel_t0) * 1000.0, 2)
    return {
        "request_id": cancel_id,
        "cancel_http_status": cancel_code,
        "cancel_body": cancel_body,
        "slots_reclaimed": idle_ok,
        "reclaim_ms": total_reclaim_ms,
        "idle_wait_ms": idle_ms,
        "stream_error": stream_err[0] if stream_err else "",
        "ok": (cancel_code == 200 and idle_ok),
    }


def sample_resources(admin_url: str, container: str = "") -> dict[str, Any]:
    code_s, status = http_json("GET", f"{admin_url.rstrip('/')}/v1/status", timeout=10.0)
    code_m, mem = http_json("GET", f"{admin_url.rstrip('/')}/debug/memory", timeout=10.0)
    fd_count: int | None = None
    if container:
        try:
            pid_out = subprocess.check_output(
                ["docker", "inspect", "--format", "{{.State.Pid}}", container],
                text=True,
                timeout=5,
            ).strip()
            if pid_out.isdigit() and int(pid_out) > 0:
                fd_dir = Path(f"/proc/{pid_out}/fd")
                if fd_dir.is_dir():
                    fd_count = sum(1 for _ in fd_dir.iterdir())
        except Exception:
            fd_count = None
    st = status if code_s == 200 and isinstance(status, dict) else {}
    mm = mem if code_m == 200 and isinstance(mem, dict) else {}
    cg = mm.get("cgroup_v2") if isinstance(mm.get("cgroup_v2"), dict) else {}
    smaps = mm.get("smaps_rollup") if isinstance(mm.get("smaps_rollup"), dict) else {}
    return {
        "ts": round(time.time(), 2),
        "state": st.get("state"),
        "active_requests": st.get("active_requests"),
        "vram_used_mib": round(float(st.get("vram_used_mib", 0.0)), 2),
        "cgroup_current_mib": round(float(st.get("cgroup_current_mib", 0.0)), 2),
        "cgroup_anon_mib": round(float(cg.get("anon_bytes", 0)) / (1024**2), 2),
        "host_cache_budget_mib": round(float(st.get("host_cache_budget_mib", 0.0)), 2),
        "rss_mib": round(float(smaps.get("rss_bytes", 0)) / (1024**2), 2),
        "swap_delta_mib": round(float(st.get("swap_delta_mib", 0.0)), 4),
        "disk_cache_used_mib": round(float(st.get("disk_cache_used_mib", 0.0)), 2),
        "disk_cache_budget_mib": round(float(st.get("disk_cache_budget_mib", 0.0)), 2),
        "disk_cache_evictions": int(st.get("disk_cache_evictions", 0)),
        "spill_async_count": int(st.get("spill_async_count", 0)),
        "spill_sync_count": int(st.get("spill_sync_count", 0)),
        "ple_read_p99_ms": round(float(st.get("ple_read_p99_ms", 0.0)), 2),
        "restore_write_overlaps": int(st.get("restore_write_overlaps", 0)),
        "disk_spill_errors": int(st.get("disk_spill_errors", 0)),
        "corrupt_disk_images_removed": int(st.get("corrupt_disk_images_removed", 0)),
        "storage_io_status": st.get("storage_io_status"),
        "fd_count": fd_count,
    }


def build_coding_prefix(seed: int, lines: int = 260) -> str:
    header = f"# Shared Coding Agent Repository Context (repo_seed={seed})\n"
    body = "".join(
        f"def module_{seed}_fn_{i}(ctx: dict, x: int) -> int:\n    return (x * {i + 3} + {seed}) ^ ctx.get('k{i % 7}', 1)\n"
        for i in range(lines)
    )
    return header + body


def run_worker_session(
    data_url: str,
    model_id: str,
    cycle_idx: int,
    worker_idx: int,
    turns: int,
    max_tokens: int,
    prefix: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    use_anthropic = (worker_idx % 2 == 1)
    if use_anthropic:
        msgs: list[dict[str, Any]] = []
        for t in range(turns):
            msgs.append({
                "role": "user",
                "content": f"[cycle={cycle_idx} worker={worker_idx} turn={t}] Summarize module_{cycle_idx}_fn_{worker_idx * 5 + t} in 2 sentences.",
            })
            r = stream_anthropic_turn(data_url, model_id, prefix, msgs, max_tokens=max_tokens)
            results.append(r)
            msgs.append({"role": "assistant", "content": r["text"] or "Done."})
    else:
        msgs = [{"role": "system", "content": prefix}]
        for t in range(turns):
            msgs.append({
                "role": "user",
                "content": f"[cycle={cycle_idx} worker={worker_idx} turn={t}] Explain what module_{cycle_idx}_fn_{worker_idx * 5 + t} computes in 2 sentences.",
            })
            r = stream_openai_turn(data_url, model_id, msgs, max_tokens=max_tokens)
            results.append(r)
            msgs.append({"role": "assistant", "content": r["text"] or "Done."})
    return results


def evaluate_leak_assertions(
    samples: list[dict[str, Any]],
    max_vram_drift_mib: float = 128.0,
    max_anon_drift_mib: float = 512.0,
    max_fd_drift: int = 16,
) -> dict[str, Any]:
    """Compare second-half steady-state plateau against final sample, plus hard anon ceiling.

    Pinned host KV caches lazily pin pages up to `--host-cache-mib` over the first 1-2 cycles;
    measuring drift from the midpoint (`len(samples) // 2`) captures true steady-state leak
    slope while enforcing a hard upper bound of `host_cache_budget_mib + 3072 MiB` (process base
    + detached spill staging ring).
    """
    if len(samples) < 2:
        return {"ok": True, "note": "insufficient samples for drift slope"}
    ref_idx = len(samples) // 2 if len(samples) >= 4 else (1 if len(samples) >= 3 else 0)
    ref = samples[ref_idx]
    end = samples[-1]
    vram_drift = round(end["vram_used_mib"] - ref["vram_used_mib"], 2)
    anon_drift = round(end["cgroup_anon_mib"] - ref["cgroup_anon_mib"], 2)
    host_budget = float(end.get("host_cache_budget_mib", 0.0))
    anon_within_budget = (host_budget <= 0.0) or (end["cgroup_anon_mib"] <= host_budget + 3072.0)
    swap_max = max(s["swap_delta_mib"] for s in samples)
    fd_drift = (
        (end["fd_count"] - ref["fd_count"])
        if (end.get("fd_count") is not None and ref.get("fd_count") is not None)
        else None
    )
    disk_over_quota = any(
        s["disk_cache_budget_mib"] > 0 and s["disk_cache_used_mib"] > s["disk_cache_budget_mib"] * 1.05
        for s in samples
    )
    checks = {
        "steady_ref_index": ref_idx,
        "vram_drift_mib": vram_drift,
        "vram_flat": vram_drift <= max_vram_drift_mib,
        "cgroup_anon_drift_mib": anon_drift,
        "cgroup_anon_flat": anon_drift <= max_anon_drift_mib and anon_within_budget,
        "cgroup_anon_within_budget": anon_within_budget,
        "swap_delta_max_mib": swap_max,
        "swap_zero": swap_max <= 1.0,
        "fd_drift": fd_drift,
        "fd_flat": (fd_drift is None) or (fd_drift <= max_fd_drift),
        "disk_within_quota": not disk_over_quota,
        "zero_spill_errors": all(s["disk_spill_errors"] == 0 for s in samples),
        "zero_overlaps": all(int(s.get("restore_write_overlaps", 0)) == 0 for s in samples),
    }
    checks["ok"] = all(
        checks[k]
        for k in (
            "vram_flat",
            "cgroup_anon_flat",
            "swap_zero",
            "fd_flat",
            "disk_within_quota",
            "zero_spill_errors",
            "zero_overlaps",
        )
    )
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-url", default="http://127.0.0.1:18090")
    parser.add_argument("--admin-url", default="http://127.0.0.1:18091")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--container", default="", help="Optional container name for /proc/<pid>/fd sampling")
    parser.add_argument("--admin-token", default="", help="Optional admin token for periodic /admin/cache/evict")
    parser.add_argument("--evict-every", type=int, default=0, help="Trigger POST /admin/cache/evict every N cycles (0=off)")
    parser.add_argument("--cycles", type=int, default=4, help="Number of soak cycles (or until --duration-s expires)")
    parser.add_argument("--duration-s", type=float, default=0.0, help="Optional minimum soak duration in seconds")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--turns-per-session", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prefix-lines", type=int, default=260)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    t_start = time.monotonic()
    samples: list[dict[str, Any]] = [sample_resources(args.admin_url, args.container)]
    all_turns: list[dict[str, Any]] = []
    errors: list[str] = []
    abort_results: list[dict[str, Any]] = []
    cancel_results: list[dict[str, Any]] = []
    evict_results: list[dict[str, Any]] = []

    cycle = 0
    while True:
        if cycle >= args.cycles and (args.duration_s <= 0.0 or (time.monotonic() - t_start) >= args.duration_s):
            break
        prefix = build_coding_prefix(cycle, lines=args.prefix_lines)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [
                pool.submit(
                    run_worker_session,
                    args.data_url,
                    args.model_id,
                    cycle,
                    w,
                    args.turns_per_session,
                    args.max_tokens,
                    prefix,
                )
                for w in range(args.concurrency)
            ]
            for fut in futs:
                try:
                    all_turns.extend(fut.result())
                except Exception as exc:
                    errors.append(f"cycle={cycle}: {exc}")

        # Inject mid-stream SSE abort + explicit cancel check each cycle
        try:
            ab = inject_mid_stream_sse_abort(args.data_url, args.model_id, prefix)
            idle_ok, idle_ms = wait_slots_idle(args.admin_url, timeout_s=5.0)
            ab["slots_reclaimed"] = idle_ok
            ab["reclaim_ms"] = idle_ms
            ab["ok"] = bool(ab["ok"] and idle_ok)
            abort_results.append(ab)
            if not ab["ok"]:
                errors.append(f"cycle={cycle}: SSE abort reclaim failed ({ab})")
        except Exception as exc:
            errors.append(f"cycle={cycle}: SSE abort error: {exc}")

        try:
            cn = test_explicit_request_cancel(
                args.data_url, args.admin_url, args.model_id, prefix, f"soak-cancel-{cycle}-{int(time.time())}"
            )
            cancel_results.append(cn)
            if not cn["ok"]:
                errors.append(f"cycle={cycle}: explicit cancel failed ({cn})")
        except Exception as exc:
            errors.append(f"cycle={cycle}: cancel error: {exc}")

        if args.evict_every > 0 and (cycle + 1) % args.evict_every == 0:
            hdrs = {"Authorization": f"Bearer {args.admin_token}"} if args.admin_token else None
            ev_code, ev_body = http_json(
                "POST",
                f"{args.admin_url.rstrip('/')}/admin/cache/evict",
                payload={"tier": "all"},
                headers=hdrs,
                timeout=30.0,
            )
            ev_ok = (ev_code == 200)
            evict_results.append({"cycle": cycle, "http_status": ev_code, "ok": ev_ok})
            if not ev_ok:
                errors.append(f"cycle={cycle}: periodic /admin/cache/evict failed (http={ev_code} body={ev_body})")

        samples.append(sample_resources(args.admin_url, args.container))
        cycle += 1

    elapsed_s = round(time.monotonic() - t_start, 2)
    leaks = evaluate_leak_assertions(samples)
    total_tokens = sum(t["tokens"] for t in all_turns)
    stalls_1s = sum(t["stalls_1s"] for t in all_turns)
    max_gap_ms = max((t["max_gap_ms"] for t in all_turns), default=0.0)
    ttfts = sorted(t["ttft_ms"] for t in all_turns)
    ttft_p95 = ttfts[int(0.95 * (len(ttfts) - 1))] if ttfts else 0.0
    disk_evictions_delta = int(samples[-1].get("disk_cache_evictions", 0)) - int(samples[0].get("disk_cache_evictions", 0))
    peak_disk_used_mib = max((float(s.get("disk_cache_used_mib", 0.0)) for s in samples), default=0.0)
    max_ple_p99 = max((float(s.get("ple_read_p99_ms", 0.0)) for s in samples), default=0.0)
    max_overlaps = max((int(s.get("restore_write_overlaps", 0)) for s in samples), default=0)

    # Keep full samples for short runs, or stride down to <=40 representative points for long endurance soaks
    if len(samples) > 40:
        stride = max(1, (len(samples) - 1) // 38)
        emitted_samples = samples[::stride]
        if emitted_samples[-1] is not samples[-1]:
            emitted_samples.append(samples[-1])
    else:
        emitted_samples = samples

    report = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": args.model_id,
        "cycles_completed": cycle,
        "elapsed_seconds": elapsed_s,
        "concurrency": args.concurrency,
        "total_completed_turns": len(all_turns),
        "total_output_tokens": total_tokens,
        "stalls_1s": stalls_1s,
        "max_gap_ms": round(max_gap_ms, 2),
        "ttft_p95_ms": round(ttft_p95, 2),
        "peak_disk_cache_used_mib": round(peak_disk_used_mib, 2),
        "disk_cache_evictions_delta": disk_evictions_delta,
        "max_ple_read_p99_ms": round(max_ple_p99, 2),
        "max_restore_write_overlaps": max_overlaps,
        "sse_aborts": {
            "count": len(abort_results),
            "all_ok": all(a["ok"] for a in abort_results),
            "max_reclaim_ms": max((a["reclaim_ms"] for a in abort_results), default=0.0),
        },
        "explicit_cancels": {
            "count": len(cancel_results),
            "all_ok": all(c["ok"] for c in cancel_results),
            "max_reclaim_ms": max((c["reclaim_ms"] for c in cancel_results), default=0.0),
        },
        "periodic_evicts": {
            "count": len(evict_results),
            "all_ok": all(e["ok"] for e in evict_results),
        },
        "leak_assertions": leaks,
        "errors": errors,
        "sample_count_total": len(samples),
        "samples": emitted_samples,
        "pass": (len(errors) == 0 and leaks["ok"] and len(all_turns) > 0),
    }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
