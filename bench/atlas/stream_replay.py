"""Local streaming qualification. Never replay captured headers or execute tools."""
import argparse
import copy
import hashlib
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import os

MODEL = os.environ.get("ATLASINFER_MODEL_ID", "qwen4-35b-a3b-nvfp4")
URL = os.environ.get("ATLASINFER_REPLAY_URL", "http://127.0.0.1:18990/v1/")
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stream(body, anthropic):
    headers = {"Content-Type": "application/json"}
    if anthropic:
        headers.update({"anthropic-version": "2023-06-01", "x-api-key": "atlas-replay"})
    path = "messages" if anthropic else "chat/completions"
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), headers)
    times, digest, done, count = [], hashlib.sha256(), False, 0
    start = time.monotonic()
    with client.open(request, timeout=150) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError("SSE error")
            usage = event.get("usage") or {}
            if anthropic:
                done |= event.get("type") == "message_stop"
                count = usage.get("output_tokens", count)
                delta = event.get("delta") or {}
                chunk = delta.get("text") or delta.get("thinking") or delta.get("partial_json")
                block = event.get("content_block") or {}
                chunk = chunk or block.get("text") or block.get("thinking") or block.get("name")
            else:
                count = usage.get("completion_tokens", count)
                choices = event.get("choices")
                chunk = choices and choices[0]["delta"].get("content")
            if chunk:
                times.append(time.monotonic())
                digest.update(chunk.encode())
    if not (done and count):
        raise RuntimeError(f"incomplete stream done={done} count={count} chunks={len(times)}")
    return dict(first=(times[0]-start)*1000 if times else None, gaps=[(b-a)*1000 for a,b in zip(times,times[1:])],
                tokens=count, digest=digest.hexdigest())


def coding(turns, worker, concurrency, direct, cap):
    rows = []
    for index, turn in enumerate(turns):
        if index:
            time.sleep(min(1.5, max(0, float(turn.get("tool_gap_ms", 0))/1000)))
        body = copy.deepcopy(turn["request"])
        body.update(model=MODEL, stream=True, max_tokens=min(int(body.get("max_tokens") or cap), cap))
        if direct:
            body["thinking"] = {"type": "disabled"}
            body["temperature"] = 0.0
        elif not body.get("thinking"):
            body["temperature"] = 0.0
        if concurrency > 1:
            last = body["messages"][-1]
            tag = f"\n[worker={worker}]"
            if isinstance(last["content"], list):
                last["content"].append(dict(type="text", text=tag))
            else:
                last["content"] += tag
        rows.append(stream(body, True))
    return rows


def shared(suffix, cap=160):
    prefix = "".join(f"def transform_{i}(value): return value + {i}\n" for i in range(640))
    return stream(dict(model=MODEL, stream=True, temperature=0, max_tokens=cap,
                       chat_template_kwargs=dict(enable_thinking=False),
                       stream_options=dict(include_usage=True),
                       messages=[dict(role="user", content=prefix+suffix)]), False)


def run(trace, concurrency, direct, parallelism=None, compare=None, cap=64):
    sessions = {}
    if trace:
        for line in trace.read_text().splitlines():
            rec = json.loads(line)
            if int((rec.get("response_summary") or {}).get("status", 200)) == 200:
                sessions.setdefault(rec["session_id"], []).append(rec)
        groups = [sorted(g, key=lambda t: int(t["turn_index"])) for g in sessions.values()]
    else:
        shared("Warmup.", 8)
    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(parallelism or concurrency) as pool:
        if trace:
            for group in pool.map(lambda i: coding(groups[i % len(groups)], i, concurrency, direct, cap), range(concurrency)):
                rows.extend(group)
        else:
            for wave in range(3):
                prompts = [f"Worker {wave}-{i}. Explain hash tables in 200 words." for i in range(concurrency)]
                rows.extend(pool.map(shared, prompts))
    seconds = time.monotonic() - start
    first = sorted(r["first"] for r in rows if r["first"] is not None)
    gaps = sorted(g for r in rows for g in r["gaps"])
    def pct(data, q):
        return round(data[math.ceil(q*len(data))-1], 2) if data else None
    result = dict(requests=len(rows), empty=len(rows)-len(first), seconds=round(seconds, 2),
                          tps=round(sum(r["tokens"] for r in rows)/seconds, 2),
                          first50=pct(first, .5), first95=pct(first, .95),
                          gap99=pct(gaps, .99), worst=pct(gaps, 1),
                          hashes=[r["digest"] for r in rows])
    result["stalls_1s"] = sum(g >= 1000 for g in gaps)
    if compare:
        result["mismatches"] = differences(json.loads(compare.read_text()), result)
    print(json.dumps(result), flush=True)
    if result["empty"] or result.get("mismatches"):
        raise SystemExit(1)


def differences(reference, result):
    """Compare every response in worker/turn order, including absent outputs."""
    if reference["empty"] or reference["requests"] != len(reference["hashes"]):
        raise ValueError("incomplete reference")
    from itertools import zip_longest
    return sum(a != b for a, b in zip_longest(reference["hashes"], result["hashes"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--concurrency", type=int, choices=range(1, 65), default=8)
    parser.add_argument("--direct", action="store_true", help="disable thinking on trace requests")
    parser.add_argument("--parallelism", type=int, choices=range(1, 65),
                        help="limit simultaneous sessions without changing inputs or worker tags")
    parser.add_argument("--compare", type=Path, help="fail on any visible output digest change")
    parser.add_argument("--trace-cap", type=int, default=64, help="positive trace output token cap")
    args = parser.parse_args()
    if args.trace_cap < 1:
        parser.error("--trace-cap must be positive")
    run(args.trace, args.concurrency, args.direct, args.parallelism, args.compare, args.trace_cap)
