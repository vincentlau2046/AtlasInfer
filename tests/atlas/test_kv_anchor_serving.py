"""Task 3 integration tests: --kv-policy=nvfp4-anchor-qsa serving, :8081 metrics, and decode speed guard."""

from __future__ import annotations

import concurrent.futures
import json
import statistics
import time

from tests.atlas.conftest import (
    ADMIN_PORT,
    DATA_PORT,
    http_get,
    http_post_json,
    launch_serve_container,
    stop_container,
)


def _measure_c1_decode_tok_s(data_url: str) -> float:
    code_ctx = "\n".join(
        f"int route_slot_{i}(int x) {{ return (x * {i + 5}) ^ 0x{(i * 37) & 0xffff:04x}; }}"
        for i in range(180)
    )
    prompt = f"Review this C++ table and write a 12-line summary of the bitmasks:\n```cpp\n{code_ctx}\n```"
    # Warmup 1 request for CUDA Graph / route stability
    st_w, _, _ = http_post_json(
        f"{data_url}/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": [{"role": "user", "content": "Say ready."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=60.0,
    )
    assert st_w == 200

    st, body, _ = http_post_json(
        f"{data_url}/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=120.0,
    )
    assert st == 200, body
    resp = json.loads(body)
    comp = resp["usage"]["completion_tokens"]
    decode_ms = resp["x_atlas_metrics"]["decode_ms"]
    assert comp >= 32 and decode_ms > 0
    return comp / (decode_ms / 1000.0)


def test_serve_nvfp4_anchor_qsa_metrics_and_decode_regression_guard() -> None:
    cname_base = "atlasinfer-test-kv-vanilla"
    cname_anc = "atlasinfer-test-kv-anchor"
    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"

    try:
        launch_serve_container(
            cname_base,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "1",
                "--kv-policy", "nvfp4-vanilla",
            ],
        )
        vanilla_tok_s = _measure_c1_decode_tok_s(data_url)
    finally:
        stop_container(cname_base)

    try:
        launch_serve_container(
            cname_anc,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "1",
                "--kv-policy", "nvfp4-anchor-qsa",
                "--kv-anchor-budget-pct", "8",
                "--enable-debug-endpoints=true",
            ],
        )
        anchor_tok_s = _measure_c1_decode_tok_s(data_url)

        st_m, metrics_txt, _ = http_get(f"{admin_url}/metrics")
        assert st_m == 200
        assert "atlas_kv_anchor_pages_total " in metrics_txt
        assert "atlas_kv_anchor_pages_used " in metrics_txt
        assert "atlas_kv_anchor_promotions_total " in metrics_txt
        assert "atlas_kv_anchor_demotions_total " in metrics_txt

        # Parse gauge values
        gauges: dict[str, float] = {}
        for line in metrics_txt.splitlines():
            if line.startswith("atlas_kv_anchor_"):
                parts = line.split()
                if len(parts) == 2:
                    gauges[parts[0]] = float(parts[1])

        assert gauges.get("atlas_kv_anchor_pages_total", 0.0) > 0.0
        assert gauges.get("atlas_kv_anchor_pages_used", 0.0) > 0.0
        assert gauges.get("atlas_kv_anchor_promotions_total", 0.0) > 0.0

        st_s, status_raw, _ = http_get(f"{admin_url}/v1/status")
        assert st_s == 200
        status = json.loads(status_raw)
        assert status["kv_policy"] == "nvfp4-anchor-qsa"
        assert status["kv_anchor_budget_pct"] == 8
        assert status["host_weight_shadow_mib"] < 64.0
        assert status["swap_delta_mib"] == 0.0

        st_cfg, cfg_raw, _ = http_get(f"{admin_url}/debug/config")
        assert st_cfg == 200
        tunables = json.loads(cfg_raw)["tunables"]
        assert tunables["kv_policy"]["value"] == "nvfp4-anchor-qsa"
        assert tunables["kv_anchor_budget_pct"]["value"] == 8

        # Decode regression guard: within <= 5% of nvfp4-vanilla
        assert anchor_tok_s >= vanilla_tok_s * 0.95, (
            f"Anchor decode tok/s ({anchor_tok_s:.2f}) regressed >5% vs vanilla ({vanilla_tok_s:.2f})"
        )
    finally:
        stop_container(cname_anc)


def test_qwen4_c8_shared_prefix_zerocopy_ttft_and_equivalence() -> None:
    """v0.2.5 Task 3: verify 8-way shared 8K prefix zero-copy VRAM sharing, greedy equivalence, and TTFT/throughput."""
    cname = "atlasinfer-test-qwen4-c8-zerocopy"
    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"

    # Build an ~8K-token deterministic repository context shared across all 8 workers.
    repo_block = "\n".join(
        f"static inline uint64_t hash_block_{i:04d}(uint64_t a, uint64_t b) {{ "
        f"uint64_t x = (a ^ 0x{(i * 2654435761) & 0xffffffff:08x}ULL) + b * {(i % 97) + 3}; "
        f"return (x ^ (x >> 29)) * 0x94d049bb133111ebULL; }}"
        for i in range(105)
    )
    shared_sys = (
        "You are a deterministic code reviewer. Answer concisely in plain text.\n"
        f"```cpp\n{repo_block}\n```"
    )
    user_queries = [
        f"Worker {w}: summarize hash_block_{w * 10:04d} and its shift constant in 3 short sentences."
        for w in range(8)
    ]

    def _call_one(q: str, max_tokens: int = 64) -> dict:
        t0 = time.perf_counter()
        st, body, _ = http_post_json(
            f"{data_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": q},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": 1,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=180.0,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert st == 200, body
        resp = json.loads(body)
        resp["_wall_ms"] = wall_ms
        return resp

    try:
        launch_serve_container(
            cname,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "8",
                "--kv-dtype", "rk8v4",
                "--resting-state-codec", "fp32",
            ],
        )

        # 1. Capture C=1 cold reference (Worker 0) and C=1 zero-copy VRAM-prefix-restored
        #    output (Worker 0 again after Worker 1 runs so Worker 0 restores from vram_tree).
        ref_0 = _call_one(user_queries[0], max_tokens=48)
        ref_1 = _call_one(user_queries[1], max_tokens=48)
        zc_0 = _call_one(user_queries[0], max_tokens=48)
        ref_0_tokens = [t["token"] for t in ref_0["choices"][0]["logprobs"]["content"]]
        zc_0_tokens = [t["token"] for t in zc_0["choices"][0]["logprobs"]["content"]]
        ref_0_lp = [t["logprob"] for t in ref_0["choices"][0]["logprobs"]["content"]]
        zc_0_lp = [t["logprob"] for t in zc_0["choices"][0]["logprobs"]["content"]]
        assert zc_0_tokens == ref_0_tokens, (
            f"Zero-copy VRAM prefix restore diverged from cold prefill:\n"
            f"ref={ref_0_tokens[:16]}\ngot={zc_0_tokens[:16]}"
        )
        mean_zc_lp_diff = statistics.mean(abs(a - b) for a, b in zip(ref_0_lp, zc_0_lp))
        assert mean_zc_lp_diff <= 5e-2, f"Zero-copy VRAM restore mean logprob diff {mean_zc_lp_diff:.5f} > 5e-2"

        # 2. Warmup one C=8 wave (max_tokens=8) so batch=2..8 CUDA Graphs are captured once.
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda q: _call_one(q, max_tokens=8), user_queries))

        # 3. Fire 8 concurrent workers sharing the ~8K repository prefix simultaneously!
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda q: _call_one(q, max_tokens=128), user_queries))
        total_wall_s = time.perf_counter() - t_start

        # Verify C=8 concurrent outputs match cold prefill on leading tokens (no KV corruption)
        ref_1_tokens = [t["token"] for t in ref_1["choices"][0]["logprobs"]["content"]]
        for idx, ref_toks in ((0, ref_0_tokens), (1, ref_1_tokens)):
            got_toks = [t["token"] for t in results[idx]["choices"][0]["logprobs"]["content"][:8]]
            assert got_toks == ref_toks[:8], (
                f"Worker {idx} leading greedy tokens diverged under C=8 zero-copy sharing:\n"
                f"ref={ref_toks[:8]}\ngot={got_toks[:8]}"
            )

        # Verify 100% zero-copy VRAM prefix hits (0 RAM/NVMe reads across all 8 workers)
        for idx, r in enumerate(results):
            tiers = r["x_atlas_metrics"]["kv_tier_reads"]
            assert tiers["vram_tokens"] >= 8000, f"Worker {idx} missed VRAM prefix tree: {tiers}"
            assert tiers["ram_tokens"] == 0 and tiers["nvme_tokens"] == 0, (
                f"Worker {idx} fell back to Host RAM / NVMe instead of zero-copy VRAM: {tiers}"
            )

        ttfts = [r["x_atlas_metrics"]["ttft_ms"] for r in results]
        total_comp = sum(r["usage"]["completion_tokens"] for r in results)
        agg_tok_s = total_comp / total_wall_s
        ttft_p95 = sorted(ttfts)[int(0.95 * (len(ttfts) - 1))]

        st_s, status_raw, _ = http_get(f"{admin_url}/v1/status")
        assert st_s == 200
        status = json.loads(status_raw)
        assert status["swap_delta_mib"] == 0.0
        assert status["host_weight_shadow_mib"] < 64.0

        print(
            f"[v0.2.5 C=8 Zero-Copy] ttft_p95={ttft_p95:.2f}ms, "
            f"agg_tok_s={agg_tok_s:.2f}, total_comp={total_comp}, wall={total_wall_s:.3f}s"
        )
        assert ttft_p95 < 320.0, f"Expected C=8 shared-prefix TTFT p95 < 320ms, got {ttft_p95:.2f}ms"
        assert agg_tok_s > 600.0, f"Expected C=8 aggregate throughput > 600 tok/s, got {agg_tok_s:.2f}"
    finally:
        stop_container(cname)


def test_qwen4_resting_int8_default_zerocopy_and_fidelity() -> None:
    """v0.2.7 Task 1: verify default --resting-state-codec=int8 preserves zero-copy VRAM hits and logprob fidelity."""
    cname = "atlasinfer-test-qwen4-rest-int8"
    data_url = f"http://127.0.0.1:{DATA_PORT}"
    admin_url = f"http://127.0.0.1:{ADMIN_PORT}"

    repo_block = "\n".join(
        f"static inline uint64_t hash_block_{i:04d}(uint64_t a, uint64_t b) {{ "
        f"uint64_t x = (a ^ 0x{(i * 2654435761) & 0xffffffff:08x}ULL) + b * {(i % 97) + 3}; "
        f"return (x ^ (x >> 29)) * 0x94d049bb133111ebULL; }}"
        for i in range(105)
    )
    shared_sys = (
        "You are a deterministic code reviewer. Answer concisely in plain text.\n"
        f"```cpp\n{repo_block}\n```"
    )

    def _call(q: str, max_tokens: int = 32) -> dict:
        st, body, _ = http_post_json(
            f"{data_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": q},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": 1,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=180.0,
        )
        assert st == 200, body
        return json.loads(body)

    try:
        launch_serve_container(
            cname,
            extra_serve_args=[
                "--max-context", "16384",
                "--max-concurrency", "8",
                "--kv-dtype", "rk8v4",
                "--resting-state-codec", "int8",
            ],
        )
        ref_0 = _call("Summarize hash_block_0000 and its shift constant in 2 sentences.")
        _ = _call("Summarize hash_block_0010 and its shift constant in 2 sentences.")
        zc_0 = _call("Summarize hash_block_0000 and its shift constant in 2 sentences.")

        tiers = zc_0["x_atlas_metrics"]["kv_tier_reads"]
        assert tiers["vram_tokens"] >= 8000, f"Rest-INT8 missed VRAM prefix tree: {tiers}"
        assert tiers["ram_tokens"] == 0 and tiers["nvme_tokens"] == 0, f"Unexpected non-VRAM read: {tiers}"

        ref_toks = [t["token"] for t in ref_0["choices"][0]["logprobs"]["content"]]
        zc_toks = [t["token"] for t in zc_0["choices"][0]["logprobs"]["content"]]
        ref_lp = [t["logprob"] for t in ref_0["choices"][0]["logprobs"]["content"]]
        zc_lp = [t["logprob"] for t in zc_0["choices"][0]["logprobs"]["content"]]
        matched = 0
        for a, b in zip(ref_toks, zc_toks):
            if a == b:
                matched += 1
            else:
                break
        assert matched >= 4, f"Rest-INT8 diverged too early (matched={matched}): ref={ref_toks[:8]}, got={zc_toks[:8]}"
        mean_lp_diff = statistics.mean(abs(a - b) for a, b in zip(ref_lp[:matched], zc_lp[:matched]))
        assert mean_lp_diff <= 0.15, f"Rest-INT8 matched-prefix mean logprob diff {mean_lp_diff:.5f} > 0.15"

        st_s, status_raw, _ = http_get(f"{admin_url}/v1/status")
        assert st_s == 200
        status = json.loads(status_raw)
        assert status["swap_delta_mib"] == 0.0
        assert status["host_weight_shadow_mib"] < 64.0
        print(f"[v0.2.7 Rest-INT8] matched_prefix={matched}/{len(ref_toks)}, mean_lp_diff={mean_lp_diff:.5f}")
    finally:
        stop_container(cname)
