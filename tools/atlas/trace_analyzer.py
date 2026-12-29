#!/usr/bin/env python3
"""Privacy-safe Coding Agent trace extractor & block-hash replay generator.

Consumes AtlasInfer `--request-log-jsonl` files (and optional synthetic session annotations),
strips 100% of raw text/code fields, and produces anonymized `trace_replay.jsonl` records with:
- session_id, turn_index, arrival_ms, tool_gap_ms
- prompt_tokens, think_tokens, answer_tokens
- 64-token block_hashes (preserving intra-session prefix growth and main/subagent prefix sharing)
- ttft_ms, decode_ms
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def _block_hash(lineage_key: str, block_idx: int) -> str:
    return hashlib.sha256(f"atlas-blk-v1:{lineage_key}:{block_idx}".encode("utf-8")).hexdigest()[:16]


def extract_anonymized_traces(request_log_path: Path, block_tokens: int = 64) -> list[dict]:
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")

    starts: dict[str, dict] = {}
    session_turns: dict[str, int] = {}
    session_last_done_ms: dict[str, float] = {}
    session_blocks: dict[str, list[str]] = {}
    default_session_id = "sess-default"

    traces: list[dict] = []

    for raw_line in request_log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ev = rec.get("event")
        req = rec.get("request") or {}
        req_id = str(req.get("request_id") or "")
        ts_ms = float(rec.get("timestamp_unix_ms") or 0.0)

        if ev == "request_start" and req_id:
            starts[req_id] = {
                "timestamp_unix_ms": ts_ms,
                "session_id": rec.get("session_id"),
                "parent_session_id": rec.get("parent_session_id"),
                "has_tool_history": bool(req.get("has_tool_history", False)),
                "message_count": int(req.get("message_count") or 1),
            }
            continue

        if ev != "request_done":
            continue

        st = starts.pop(req_id, None)
        res = rec.get("result") or {}
        tim = rec.get("timings_seconds") or {}
        total_s = float(tim.get("total") or 0.0)
        done_ms = ts_ms
        arrival_ms = float(st["timestamp_unix_ms"]) if st else max(0.0, done_ms - total_s * 1000.0)

        explicit_sess = rec.get("session_id") or (st.get("session_id") if st else None)
        parent_sess = rec.get("parent_session_id") or (st.get("parent_session_id") if st else None)
        msg_count = int(req.get("message_count") or (st["message_count"] if st else 1))
        hit_tokens = int(res.get("prefix_cache_hit_tokens") or 0)

        if explicit_sess:
            sess_id = hashlib.sha256(f"sess:{explicit_sess}".encode("utf-8")).hexdigest()[:12]
        else:
            # Infer multi-turn continuity when single client runs sequential turns on default port
            if msg_count <= 1 and hit_tokens == 0 and default_session_id in session_turns:
                default_session_id = f"sess-auto-{len(session_turns)}"
            sess_id = hashlib.sha256(f"sess:{default_session_id}".encode("utf-8")).hexdigest()[:12]

        parent_hash_id = (
            hashlib.sha256(f"sess:{parent_sess}".encode("utf-8")).hexdigest()[:12]
            if parent_sess
            else None
        )
        # If no explicit parent_session_id was tagged, check if a new session hits prefix cache of the earliest main session
        if parent_hash_id is None and sess_id not in session_blocks and hit_tokens >= block_tokens and session_blocks:
            first_sess = next(iter(session_blocks))
            parent_hash_id = first_sess

        turn_idx = session_turns.get(sess_id, 0)
        prev_done = session_last_done_ms.get(sess_id)
        tool_gap_ms: float | None = None
        if turn_idx > 0 and prev_done is not None:
            tool_gap_ms = round(max(0.0, arrival_ms - prev_done), 3)

        prompt_tokens = int(res.get("prompt_tokens") or 0)
        completion_tokens = int(res.get("completion_tokens") or 0)
        think_tokens = int(res.get("model_thinking_tokens") or 0)
        answer_tokens = max(0, completion_tokens - think_tokens)

        num_blocks = max(1, math.ceil(max(prompt_tokens, 1) / block_tokens))
        shared_blocks_count = min(num_blocks, hit_tokens // block_tokens)

        prev_blocks = session_blocks.get(sess_id)
        if prev_blocks is None and parent_hash_id and parent_hash_id in session_blocks:
            inherited = session_blocks[parent_hash_id][:shared_blocks_count]
        elif prev_blocks is not None:
            keep = shared_blocks_count if shared_blocks_count > 0 else len(prev_blocks)
            inherited = prev_blocks[: min(num_blocks, keep)]
        else:
            inherited = []

        blocks = list(inherited)
        for b_idx in range(len(blocks), num_blocks):
            blocks.append(_block_hash(f"{sess_id}:t{turn_idx}", b_idx))

        session_blocks[sess_id] = blocks
        session_turns[sess_id] = turn_idx + 1
        session_last_done_ms[sess_id] = done_ms

        traces.append(
            {
                "session_id": sess_id,
                "turn_index": turn_idx,
                "arrival_ms": round(arrival_ms, 3),
                "tool_gap_ms": tool_gap_ms,
                "prompt_tokens": prompt_tokens,
                "prefix_hit_tokens": hit_tokens,
                "think_tokens": think_tokens,
                "answer_tokens": answer_tokens,
                "block_hashes": blocks,
                "ttft_ms": round(float(tim.get("ttft") or 0.0) * 1000.0, 3),
                "decode_ms": round(float(tim.get("decode") or 0.0) * 1000.0, 3),
            }
        )

    return traces


def summarize_traces(traces: list[dict]) -> dict:
    if not traces:
        return {
            "total_turns": 0,
            "unique_sessions": 0,
            "mean_tool_gap_ms": None,
            "think_token_share": 0.0,
            "shared_block_ratio": 0.0,
        }
    gaps = [t["tool_gap_ms"] for t in traces if t["tool_gap_ms"] is not None]
    total_think = sum(t["think_tokens"] for t in traces)
    total_out = sum(t["think_tokens"] + t["answer_tokens"] for t in traces)
    all_blocks = [bh for t in traces for bh in t["block_hashes"]]
    unique_blocks = set(all_blocks)
    shared_ratio = 1.0 - (len(unique_blocks) / max(len(all_blocks), 1))
    return {
        "total_turns": len(traces),
        "unique_sessions": len({t["session_id"] for t in traces}),
        "mean_tool_gap_ms": round(sum(gaps) / len(gaps), 3) if gaps else None,
        "p50_tool_gap_ms": sorted(gaps)[len(gaps) // 2] if gaps else None,
        "think_token_share": round(total_think / max(total_out, 1), 4),
        "total_block_refs": len(all_blocks),
        "unique_blocks": len(unique_blocks),
        "shared_block_ratio": round(shared_ratio, 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="trace_analyzer")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--block-tokens", type=int, default=64)
    args = ap.parse_args(argv)

    traces = extract_anonymized_traces(args.input, block_tokens=args.block_tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in traces) + ("\n" if traces else ""),
        encoding="utf-8",
    )
    summary = summarize_traces(traces)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
