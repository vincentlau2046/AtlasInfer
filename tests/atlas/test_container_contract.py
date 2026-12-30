"""Gate-1 container dual-port, admin/metrics/debug contract & redaction tests."""

from __future__ import annotations

import json
import subprocess
import threading
import time

from conftest import http_get, http_post_json


def test_container_bridge_ports_reachable_on_loopback_only(serve_container: dict) -> None:
    # 1. Verify Docker port bindings are strictly bound to host 127.0.0.1
    port_out = subprocess.check_output(
        ["docker", "port", serve_container["name"]], text=True
    )
    assert "127.0.0.1:18090" in port_out, f"Missing loopback data port in:\n{port_out}"
    assert "127.0.0.1:18091" in port_out, f"Missing loopback admin port in:\n{port_out}"
    assert "0.0.0.0:" not in port_out, f"Unsafe wildcard host publish detected:\n{port_out}"

    admin = serve_container["admin_url"]
    data = serve_container["data_url"]

    # 2. Verify /v1/status on both admin and data ports
    for base in (admin, data):
        code, body, _ = http_get(f"{base}/v1/status")
        assert code == 200, f"{base}/v1/status failed: {code} {body}"
        st = json.loads(body)
        assert st["state"] == "L0_ACTIVE"
        assert st["kv_dtype"] == "nvfp4"
        assert st["host_weight_policy"] == "evict"
        assert st["host_weight_shadow_mib"] < 64.0
        assert st["swap_delta_mib"] == 0.0
        assert "build_version" in st and "untagged" not in st["build_version"]
        assert "kv_pool_utilization_pct" in st
        assert "prefill_stall_events" in st
        assert "cache_thrash_evictions" in st
        assert "gpu_pstate_p0_ok" in st
        assert "specstitch" in st and "hits" in st["specstitch"] and "hit_rate" in st["specstitch"]
        assert "tier_restore" in st and "vram" in st["tier_restore"]
        assert "tool_loop_guarded" in st
        assert "disk_cache_budget_mib" in st and "disk_cache_used_mib" in st
        assert "spill_ple_backoffs" in st

    # 3. Verify Prometheus /metrics includes AtlasInfer series
    code, body, _ = http_get(f"{admin}/metrics")
    assert code == 200
    for series in (
        "atlas_model_state",
        "atlas_host_ram_bytes",
        "atlas_cgroup_memory_bytes",
        "atlas_host_swap_delta_bytes",
        "atlas_metrics_window_id",
        "atlas_disk_cache_budget_bytes",
        "atlas_disk_cache_used_bytes",
        "atlas_spill_ple_backoffs_total",
    ):
        assert series in body, f"Missing Prometheus series {series}"

    # 4. Verify POST /admin/metrics/reset increments monotonic window_id
    code1, b1, _ = http_post_json(f"{admin}/admin/metrics/reset", {})
    assert code1 == 200
    w1 = json.loads(b1)["window_id"]
    code2, b2, _ = http_post_json(f"{admin}/admin/metrics/reset", {})
    assert code2 == 200
    w2 = json.loads(b2)["window_id"]
    assert w2 == w1 + 1

    # 5. Verify /debug/{config,memory,slots,cache} and /debug/profile 403 gate
    code, body, _ = http_get(f"{admin}/debug/config")
    assert code == 200
    cfg = json.loads(body)
    assert "tunables" in cfg
    assert cfg.get("model_family") in ("qwen4_exp", "muse_glimmer", "generic")
    for key in (
        "kv_dtype",
        "max_concurrency",
        "host_weight_policy",
        "prefill_stall_budget_ms",
        "disk_kv_write_mib_s",
        "disk_kv_gib",
    ):
        assert key in cfg["tunables"], f"Missing RSI tunable {key}"

    for route in ("/debug/memory", "/debug/slots", "/debug/cache"):
        code, body, _ = http_get(f"{admin}{route}")
        assert code == 200, f"{route} returned {code}: {body}"
        json.loads(body)

    code, _, _ = http_post_json(f"{admin}/debug/profile", {})
    assert code == 403, f"Expected 403 when --enable-debug-endpoints is off, got {code}"


def test_admin_port_responds_under_429_and_redacts_canary(serve_container: dict) -> None:
    canary = "ATLAS_SECRET_CANARY_9941"
    data = serve_container["data_url"]
    admin = serve_container["admin_url"]

    # Saturate single-slot data plane with a 128-token generation carrying the secret canary
    first_result: dict = {}

    def run_holder() -> None:
        code, body, _ = http_post_json(
            f"{data}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Remember token {canary} and write a detailed 120-word essay about Linux page caches.",
                    }
                ],
                "max_tokens": 160,
                "temperature": 0.0,
            },
            timeout=60.0,
        )
        first_result["code"] = code
        first_result["body"] = body

    t = threading.Thread(target=run_holder)
    t.start()
    time.sleep(0.15)

    # Second concurrent request must hit 429 while data port is saturated (--max-concurrency 1 --max-pending-requests 0)
    got_429 = False
    for _ in range(5):
        code2, _, _ = http_post_json(
            f"{data}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 8,
            },
            timeout=10.0,
        )
        if code2 == 429:
            got_429 = True
            break
        time.sleep(0.05)

    # Out-of-band admin port must stay fast (< 50 ms) and redact canary everywhere
    for route in ("/metrics", "/v1/status", "/debug/slots", "/debug/cache", "/debug/config", "/debug/memory"):
        code, body, ms = http_get(f"{admin}{route}", timeout=2.0)
        assert code == 200, f"{route} failed under saturation: {code}"
        assert ms < 50.0, f"{route} took {ms:.1f} ms (>= 50 ms budget)"
        assert canary not in body, f"CANARY LEAKED on {route}!"

    t.join(timeout=60.0)
    assert first_result.get("code") == 200, f"Holder request failed: {first_result}"
    assert got_429, "Expected HTTP 429 when saturating --max-concurrency 1 --max-pending-requests 0"
