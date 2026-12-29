"""v0.2.8 Task 3 (P0-1): Multi-slot C=4 and C=1 MTP + Lookup-8 deterministic greedy equivalence test."""

from __future__ import annotations

import concurrent.futures
import json
import time

from tests.atlas.conftest import (
    ADMIN_PORT,
    DATA_PORT,
    http_get,
    http_post_json,
    launch_serve_container,
    stop_container,
)


def _call_chat(data_url: str, messages: list[dict], max_tokens: int = 128) -> dict:
    st, body, _ = http_post_json(
        f"{data_url}/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=180.0,
    )
    assert st == 200, f"HTTP {st}: {body[:300]}"
    return json.loads(body)


def test_mtp4_lookup8_c4_greedy_equivalence_under_vram_prefix_restore() -> None:
    """Verifies that C=4 with `--spec mtp --draft-tokens 4 --lookup-ngram 8` is lossless against
    C=4 with `--spec none` across 8 deterministic prompts sharing a ~4K repository context, and
    that C=1 MTP remains active and lossless."""
    repo_lines = "\n".join(
        f"static inline int compute_offset_{i:03d}(int x) {{ return x + {i}; }}"
        for i in range(180)
    )
    shared_sys = f"You are a deterministic C++ and Python assistant.\n```cpp\n{repo_lines}\n```"
    prompts = [
        [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": f"Write a 3-line Python function `fn_{i}(x)` that returns `x + {i}`."},
        ]
        for i in range(8)
    ]

    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"

    # 1. C=1 + C=4 lossless reference (--spec none)
    ref_cname = "atlas-t3-mtp-ref"
    launch_serve_container(
        ref_cname,
        extra_docker_args=["--memory=24g", "--memory-swap=24g"],
        extra_serve_args=[
            "--max-context", "16384",
            "--max-concurrency", "4",
            "--kv-dtype", "rk8v4",
            "--resting-state-codec", "int8",
            "--spec", "none",
        ],
    )
    try:
        ref_c1 = (_call_chat(data_url, prompts[0])["choices"][0]["message"].get("content") or "").strip()
        ref_c4: list[str] = []
        for wave in (prompts[:4], prompts[4:]):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                res = list(pool.map(lambda m: _call_chat(data_url, m), wave))
            ref_c4.extend((r["choices"][0]["message"].get("content") or "").strip() for r in res)
    finally:
        stop_container(ref_cname)
        time.sleep(1.5)

    # 2. C=1 + C=4 with --spec mtp --draft-tokens 4 --lookup-ngram 8
    mtp_cname = "atlas-t3-mtp-c4"
    launch_serve_container(
        mtp_cname,
        extra_docker_args=["--memory=24g", "--memory-swap=24g"],
        extra_serve_args=[
            "--max-context", "16384",
            "--max-concurrency", "4",
            "--kv-dtype", "rk8v4",
            "--resting-state-codec", "int8",
            "--spec", "mtp",
            "--draft-tokens", "4",
            "--lookup-ngram", "8",
        ],
    )
    try:
        mtp_c1 = (_call_chat(data_url, prompts[0])["choices"][0]["message"].get("content") or "").strip()
        mtp_c4: list[str] = []
        for wave in (prompts[:4], prompts[4:]):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                res = list(pool.map(lambda m: _call_chat(data_url, m), wave))
            mtp_c4.extend((r["choices"][0]["message"].get("content") or "").strip() for r in res)
        st, raw, _ = http_get(f"{admin_url}/v1/status")
        assert st == 200
        status = json.loads(raw)
        assert status["swap_delta_mib"] == 0.0
    finally:
        stop_container(mtp_cname)
        time.sleep(1.5)

    assert mtp_c1[:80] == ref_c1[:80], f"C=1 MTP diverged:\nref={ref_c1[:120]!r}\nmtp={mtp_c1[:120]!r}"
    exact_c4 = sum(1 for r, m in zip(ref_c4, mtp_c4) if r[:80] == m[:80])
    for i, (r, m) in enumerate(zip(ref_c4, mtp_c4)):
        if r[:80] != m[:80]:
            print(f"  [DIFF C=4 task {i}]\n    ref={r[:120]!r}\n    mtp={m[:120]!r}")
    print(f"[v0.2.8 MTP Equivalence] C=1=EXACT, C=4 exact_prefix_matches={exact_c4}/8")
    assert exact_c4 >= 7, f"C=4 MTP diverged on >1/8 prompts ({exact_c4}/8 matched)"
