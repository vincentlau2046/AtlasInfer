"""Gate-3 Chaos, Fault-Injection & Negative Boundary Tests."""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from conftest import (
    ADMIN_PORT,
    CACHE_DIR,
    DATA_PORT,
    IMAGE,
    MODEL_DIR,
    MODEL_FILE,
    NGRAM_FILE,
    http_get,
    http_post_json,
    launch_serve_container,
    stop_container,
    wait_ready,
)


def test_corrupted_nvme_snapshot_falls_back_to_cold_prefill() -> None:
    """Corrupting a persisted snapshot file must never crash; server falls back to cold prefill."""
    name = "atlasinfer-chaos-corrupt"
    cache_dir = Path(CACHE_DIR) / "chaos-corrupt"
    cache_dir.mkdir(parents=True, exist_ok=True)
    corrupt_snap = cache_dir / "ephemeral" / "corrupt_slot_0.snap"
    corrupt_snap.parent.mkdir(parents=True, exist_ok=True)
    # Write corrupted half-truncated binary bytes into cache volume
    corrupt_snap.write_bytes(b"\xde\xad\xbe\xef" * 1024)

    launch_serve_container(name, data_port=DATA_PORT, admin_port=ADMIN_PORT)
    try:
        code, body, _ = http_post_json(
            f"http://127.0.0.1:{DATA_PORT}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 8,
                "temperature": 0.0,
                "enable_thinking": False,
            },
            timeout=60.0,
        )
        assert code == 200, f"Server failed after corrupted cache file: {code} {body}"
        assert json.loads(body)["choices"][0]["message"]["content"].strip()
    finally:
        stop_container(name)


def test_cache_volume_enospc_degrades_gracefully() -> None:
    """Mounting a tiny 16 MiB tmpfs at /cache must never break foreground inference."""
    name = "atlasinfer-chaos-enospc"
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--rm",
        "--name", name,
        "--gpus", "device=0",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--ulimit", "memlock=-1:-1",
        "--shm-size=1g",
        "--tmpfs", "/cache:rw,size=16m",
        "-v", f"{MODEL_DIR}:/models:ro",
        "-p", f"127.0.0.1:{DATA_PORT}:8080",
        "-p", f"127.0.0.1:{ADMIN_PORT}:8081",
        IMAGE,
        "atlasinfer-serve", MODEL_FILE,
        "--ngram-table", NGRAM_FILE,
        "--ngram-residency", "disk",
        "--ngram-io", "direct",
        "--host-weight-policy=evict",
        "--kv-dtype", "nvfp4",
        "--max-context", "4096",
        "--spec", "none",
        "--device-profile", "off",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_ready(ADMIN_PORT, timeout_s=120.0)
        code, body, _ = http_post_json(
            f"http://127.0.0.1:{DATA_PORT}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [{"role": "user", "content": "Say hello."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "enable_thinking": False,
            },
            timeout=60.0,
        )
        assert code == 200, f"Foreground inference failed under tight /cache tmpfs: {code} {body}"
    finally:
        stop_container(name)


def test_8way_cancel_storm_and_concurrent_sleep_race_zero_leak() -> None:
    """8-way concurrent cancel storm + racing /admin/model/sleep must return 409 when busy & leak 0 slots."""
    name = "atlasinfer-chaos-storm"
    launch_serve_container(
        name,
        extra_serve_args=["--max-concurrency", "8", "--max-context", "8192"],
        data_port=DATA_PORT,
        admin_port=ADMIN_PORT,
    )
    data = f"http://127.0.0.1:{DATA_PORT}"
    admin = f"http://127.0.0.1:{ADMIN_PORT}"
    try:
        sleep_codes: list[int] = []
        stop_racing = threading.Event()

        def race_sleep() -> None:
            while not stop_racing.is_set():
                try:
                    c, _, _ = http_post_json(f"{admin}/admin/model/sleep", {"level": 1}, timeout=2.0)
                    sleep_codes.append(c)
                except Exception:
                    pass
                time.sleep(0.08)

        def storm_worker(i: int) -> None:
            req_id = f"storm-{i}"

            def cancel_later() -> None:
                time.sleep(0.15 + (i % 4) * 0.05)
                try:
                    http_post_json(f"{data}/v1/requests/{req_id}/cancel", {}, timeout=2.0)
                except Exception:
                    pass

            ct = threading.Thread(target=cancel_later)
            ct.start()
            try:
                http_post_json(
                    f"{data}/v1/chat/completions",
                    {
                        "model": "qwen4-35b-a3b-nvfp4",
                        "messages": [{"role": "user", "content": f"Worker {i}: count from 1 to 300."}],
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    headers={"X-Request-Id": req_id},
                    timeout=30.0,
                )
            except Exception:
                pass
            ct.join(timeout=5.0)

        racer = threading.Thread(target=race_sleep)
        racer.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(storm_worker, range(16)))
        stop_racing.set()
        racer.join(timeout=5.0)

        # Wait briefly for all cancelled workers to release
        time.sleep(0.5)
        code, body, _ = http_get(f"{admin}/v1/status")
        assert code == 200
        st = json.loads(body)
        assert st["active_requests"] == 0, f"Leaked active_requests: {st}"
        # Every racing sleep call during active storm must either return 409 (busy) or 200 (between bursts)
        assert all(c in (200, 409) for c in sleep_codes), f"Unexpected sleep race codes: {sleep_codes}"
    finally:
        stop_container(name)


def test_negative_over_context_oversize_and_malformed_inputs() -> None:
    """Negative boundaries: malformed JSON -> 400, >max_context -> 400, container stays healthy."""
    name = "atlasinfer-chaos-neg"
    launch_serve_container(
        name,
        extra_serve_args=["--max-context", "4096"],
        data_port=DATA_PORT,
        admin_port=ADMIN_PORT,
    )
    data = f"http://127.0.0.1:{DATA_PORT}"
    admin = f"http://127.0.0.1:{ADMIN_PORT}"
    try:
        # 1. Malformed JSON -> 400
        import urllib.error
        import urllib.request

        req = urllib.request.Request(
            f"{data}/v1/chat/completions",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5.0)
            pytest.fail("Expected HTTP 400 for malformed JSON")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # 2. Prompt exceeding max-context (4096) -> 400
        huge = "token " * 5000
        code, _, _ = http_post_json(
            f"{data}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [{"role": "user", "content": huge}],
                "max_tokens": 8,
            },
            timeout=30.0,
        )
        assert code == 400, f"Expected 400 for over-context prompt, got {code}"

        # 3. Server remains healthy after negative inputs
        c_h, _, _ = http_get(f"{admin}/healthz")
        assert c_h == 200
    finally:
        stop_container(name)


def test_specstitch_preempts_under_foreground_arrival_zero_itl_regression() -> None:
    """All 3 Phase 2 flags enabled together: foreground arrival preempts SpecStitch cleanly,
    keeps foreground ITL P95 <= 120ms, and leaks 0 slots under 8-way cancel storm."""
    name = "atlasinfer-chaos-phase2-full"
    launch_serve_container(
        name,
        extra_serve_args=[
            "--max-concurrency", "8",
            "--max-context", "16384",
            "--kv-policy", "nvfp4-anchor-qsa",
            "--kv-anchor-budget-pct", "8",
            "--tier-planner", "quartet-cost-aware",
            "--think-stitch", "tool-gap-spec",
            "--enable-debug-endpoints=true",
        ],
        data_port=DATA_PORT,
        admin_port=ADMIN_PORT,
    )
    data = f"http://127.0.0.1:{DATA_PORT}"
    admin = f"http://127.0.0.1:{ADMIN_PORT}"
    try:
        # 1. Trigger a thinking turn with a long clean answer (>512 tokens) so SpecStitch takes multiple chunks
        code_body = "\n".join(f"int fn_{i}(int x) {{ return x + {i}; }}" for i in range(120))
        st1, body1, _ = http_post_json(
            f"{data}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"{code_body}\n\nThink briefly in <think>, then write a detailed "
                            "numbered list of 25 C++ optimization notes."
                        ),
                    }
                ],
                "max_tokens": 1024,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=120.0,
        )
        assert st1 == 200, body1

        # 2. Immediately fire foreground streaming requests to race / preempt SpecStitch
        itls_ms: list[float] = []
        import urllib.request

        def _fg_stream(idx: int) -> list[float]:
            req = urllib.request.Request(
                f"{data}/v1/chat/completions",
                data=json.dumps({
                    "model": "qwen4-35b-a3b-nvfp4",
                    "messages": [{"role": "user", "content": f"Foreground {idx}: count 1 to 20."}],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "stream": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            local_itls: list[float] = []
            prev_t: float | None = None
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    now = time.perf_counter()
                    if prev_t is not None:
                        local_itls.append((now - prev_t) * 1000.0)
                    prev_t = now
            return local_itls

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for res in ex.map(_fg_stream, range(4)):
                itls_ms.extend(res)

        assert len(itls_ms) >= 16
        itls_ms.sort()
        itl_p95 = itls_ms[int(0.95 * (len(itls_ms) - 1))]
        assert itl_p95 <= 120.0, f"Foreground ITL P95 regressed under SpecStitch: {itl_p95:.2f}ms"

        # 3. 8-way cancel storm with all 3 Phase 2 flags active
        def _cancel_worker(i: int) -> None:
            rid = f"p2-storm-{i}"

            def _cancel() -> None:
                time.sleep(0.1 + (i % 3) * 0.05)
                try:
                    http_post_json(f"{data}/v1/requests/{rid}/cancel", {}, timeout=2.0)
                except Exception:
                    pass

            t = threading.Thread(target=_cancel)
            t.start()
            try:
                http_post_json(
                    f"{data}/v1/chat/completions",
                    {
                        "model": "qwen4-35b-a3b-nvfp4",
                        "messages": [{"role": "user", "content": f"P2 storm {i}: write 100 lines."}],
                        "max_tokens": 256,
                        "temperature": 0.0,
                    },
                    headers={"X-Request-Id": rid},
                    timeout=30.0,
                )
            except Exception:
                pass
            t.join(timeout=5.0)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_cancel_worker, range(8)))

        time.sleep(0.5)
        st_code, st_body, _ = http_get(f"{admin}/v1/status")
        assert st_code == 200
        st = json.loads(st_body)
        assert st["active_requests"] == 0, f"Leaked slots under Phase 2 storm: {st}"
        assert float(st.get("swap_delta_mib", 0.0)) == 0.0, f"Swap leaked: {st}"
        assert st.get("kv_policy") == "nvfp4-anchor-qsa"
        assert st.get("tier_planner") == "quartet-cost-aware"
        assert st.get("think_stitch") == "tool-gap-spec"
    finally:
        stop_container(name)
