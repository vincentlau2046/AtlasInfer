"""Gate-1 Agent data-plane, JSON Schema constraints, L1/L2 sleep-unload, and SIGTERM tests."""

from __future__ import annotations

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
    http_get,
    http_post_json,
    launch_serve_container,
    stop_container,
)


def test_non_root_uid_and_sigterm_ephemeral_cleanup() -> None:
    name = "atlasinfer-test-sigterm"
    ephemeral_dir = Path(CACHE_DIR) / "ephemeral"
    ephemeral_dir.mkdir(parents=True, exist_ok=True)
    stale = ephemeral_dir / "stale_snapshot.tmp"
    stale.write_bytes(b"ephemeral-junk-12345")

    launch_serve_container(name, data_port=18092, admin_port=18093)
    t0 = time.perf_counter()
    res = subprocess.run(
        ["docker", "stop", "-t", "5", name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    assert res.returncode == 0, f"docker stop failed: {res.stderr}"
    assert elapsed < 5.5, f"SIGTERM graceful exit took {elapsed:.2f}s (> 5s)"
    assert not stale.exists(), "/cache/ephemeral/stale_snapshot.tmp was not scrubbed on SIGTERM!"

    # Verify zero root-owned files in CACHE_DIR
    for p in Path(CACHE_DIR).rglob("*"):
        assert p.stat().st_uid == os.getuid(), f"Found non-user-owned file in /cache: {p}"


@pytest.fixture(scope="module")
def agent_container():
    name = "atlasinfer-test-agent"
    launch_serve_container(
        name,
        extra_serve_args=[
            "--max-concurrency", "2",
            "--structured-output",
        ],
    )
    try:
        yield {
            "name": name,
            "data_url": f"http://127.0.0.1:{DATA_PORT}",
            "admin_url": f"http://127.0.0.1:{ADMIN_PORT}",
        }
    finally:
        stop_container(name)


def test_healthz_readyz_and_v1_tokenize_template_parity(agent_container: dict) -> None:
    data = agent_container["data_url"]

    code, body, _ = http_get(f"{data}/healthz")
    assert code == 200 and json.loads(body)["status"] == "ok"

    code, body, _ = http_get(f"{data}/readyz")
    assert code == 200 and json.loads(body)["state"] == "L0_ACTIVE"

    messages = [
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "Reply with the single word OK."},
    ]

    # Template-aware /v1/tokenize must match /v1/chat/completions usage.prompt_tokens exactly (delta == 0)
    code, body, _ = http_post_json(
        f"{data}/v1/tokenize",
        {"messages": messages, "render_chat_template": True},
    )
    assert code == 200, f"/v1/tokenize failed: {code} {body}"
    tok = json.loads(body)
    assert tok["rendered_template"] is True
    assert tok["token_count"] == len(tok["tokens"]) and tok["token_count"] > 5

    code, body, _ = http_post_json(
        f"{data}/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": messages,
            "max_tokens": 8,
            "temperature": 0.0,
        },
        headers={"X-Atlas-Trial-Id": "trial-parity-01"},
    )
    assert code == 200, f"chat completion failed: {code} {body}"
    chat = json.loads(body)
    assert chat["usage"]["prompt_tokens"] == tok["token_count"], (
        f"Tokenize drift: /v1/tokenize={tok['token_count']} vs chat={chat['usage']['prompt_tokens']}"
    )
    assert "x_atlas_metrics" in chat
    m = chat["x_atlas_metrics"]
    assert m["prompt_tokens"] == tok["token_count"]
    assert m["trial_id"] == "trial-parity-01"
    assert m["ttft_ms"] >= 0.0
    assert m["think_tokens"] >= 0 and m["answer_tokens"] >= 0


def test_thinking_budget_and_nested_json_schema_constraints(agent_container: dict) -> None:
    data = agent_container["data_url"]

    # Nested JSON Schema with enum + numeric minimum/maximum (exact RSI advisor schema shape)
    rsi_schema = {
        "type": "object",
        "properties": {
            "bottleneck": {
                "type": "string",
                "enum": ["kv_pressure", "prefill_stall", "cache_thrash", "balanced"],
            },
            "proposal": {
                "type": "object",
                "properties": {
                    "kv_dtype": {"type": "string", "enum": ["nvfp4", "rk4v4", "rk8v4", "fp8"]},
                    "prefill_stall_budget_ms": {"type": "integer", "minimum": 0, "maximum": 500},
                },
                "required": ["kv_dtype", "prefill_stall_budget_ms"],
                "additionalProperties": False,
            },
        },
        "required": ["bottleneck", "proposal"],
        "additionalProperties": False,
    }

    code, body, _ = http_post_json(
        f"{data}/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": [
                {
                    "role": "user",
                    "content": "KV utilization is 45%, prefill_stall_events is 12. Return a JSON diagnosis.",
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "rsi_proposal", "strict": True, "schema": rsi_schema},
            },
        },
        timeout=60.0,
    )
    assert code == 200, f"JSON Schema constrained decode failed: {code} {body}"
    parsed = json.loads(json.loads(body)["choices"][0]["message"]["content"])
    assert parsed["bottleneck"] in ("kv_pressure", "prefill_stall", "cache_thrash", "balanced")
    assert parsed["proposal"]["kv_dtype"] in ("nvfp4", "rk4v4", "rk8v4", "fp8")
    assert 0 <= parsed["proposal"]["prefill_stall_budget_ms"] <= 500


def test_cache_warmup_and_admin_cache_evict(agent_container: dict) -> None:
    data = agent_container["data_url"]
    admin = agent_container["admin_url"]

    long_prefix = " ".join(f"sym_{i}" for i in range(400))
    code, body, _ = http_post_json(
        f"{data}/v1/cache/warmup",
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": [{"role": "user", "content": long_prefix}],
        },
        timeout=60.0,
    )
    assert code == 200, f"/v1/cache/warmup failed: {code} {body}"
    w = json.loads(body)
    assert w["ok"] is True and w["prompt_tokens"] >= 400

    code, body, _ = http_post_json(f"{admin}/admin/cache/evict", {"tier": "all"})
    assert code == 200, f"/admin/cache/evict failed: {code} {body}"
    ev = json.loads(body)
    assert ev["ok"] is True and ev["tier"] == "all"


def test_cancel_mid_generation_releases_slot(agent_container: dict) -> None:
    data = agent_container["data_url"]
    admin = agent_container["admin_url"]
    req_id = "atlas-cancel-test-001"
    holder: dict = {}

    def run_long() -> None:
        code, body, _ = http_post_json(
            f"{data}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-nvfp4",
                "messages": [{"role": "user", "content": "Count slowly from 1 to 500 with explanations."}],
                "max_tokens": 512,
                "temperature": 0.0,
            },
            headers={"X-Request-Id": req_id},
            timeout=60.0,
        )
        holder["code"] = code
        holder["body"] = body

    t = threading.Thread(target=run_long)
    t.start()
    time.sleep(0.2)

    t0 = time.perf_counter()
    code, body, _ = http_post_json(f"{data}/v1/requests/{req_id}/cancel", {})
    assert code == 200, f"cancel failed: {code} {body}"
    t.join(timeout=10.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert not t.is_alive(), "Cancelled request did not terminate promptly"
    assert elapsed_ms < 2000.0

    _, st_body, _ = http_get(f"{admin}/v1/status")
    assert json.loads(st_body)["active_requests"] == 0


def test_in_container_sleep_unload_and_wake(agent_container: dict) -> None:
    data = agent_container["data_url"]
    admin = agent_container["admin_url"]

    # In-container sleep/unload (releases GPU VRAM while keeping container & :8081 alive)
    code, body, _ = http_post_json(f"{admin}/admin/model/sleep", {"level": 1}, timeout=30.0)
    assert code == 200, f"sleep failed: {code} {body}"
    res = json.loads(body)
    assert res["state"] in ("L1_SLEEP", "L2_UNLOADED")

    # /healthz stays 200, /readyz flips to 503
    c_h, _, _ = http_get(f"{data}/healthz")
    c_r, _, _ = http_get(f"{data}/readyz")
    assert c_h == 200 and c_r == 503

    # Wake back to L0_ACTIVE inside the same container
    code, body, _ = http_post_json(f"{admin}/admin/model/wake", {}, timeout=90.0)
    assert code == 200 and json.loads(body)["state"] == "L0_ACTIVE"
    c_r, _, _ = http_get(f"{data}/readyz")
    assert c_r == 200

    # Verify inference works cleanly after wake
    code, body, _ = http_post_json(
        f"{data}/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": [{"role": "user", "content": "Say OK"}],
            "max_tokens": 8,
            "temperature": 0.0,
        },
        timeout=60.0,
    )
    assert code == 200, f"Post-wake inference failed: {code} {body}"
