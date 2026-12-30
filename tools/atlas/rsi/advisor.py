"""Tier-1 whitelist validator and local/external self-diagnosis advisor for AtlasInfer RSI."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

# Hard Tier-1 whitelist & bounds matching /debug/config tunables across shipped model families.
TIER1_WHITELIST: dict[str, dict[str, Any]] = {
    "kv_dtype": {"type": "enum", "allowed": ("int8", "k8v4", "rk8v4", "nvfp4", "rk4v4", "fp8", "bf16")},
    "kv_policy": {"type": "enum", "allowed": ("nvfp4-vanilla", "nvfp4-anchor-qsa")},
    "kv_anchor_budget_pct": {"type": "int", "min": 0, "max": 25},
    "tier_planner": {"type": "enum", "allowed": ("lru-uniform", "rr-tail", "quartet-cost-aware")},
    "think_stitch": {"type": "enum", "allowed": ("off", "pre-anchor", "tool-gap-spec")},
    "max_concurrency": {"type": "int", "min": 1, "max": 8},
    "prefill_stall_budget_ms": {"type": "int", "min": 0, "max": 500},
    "host_cache_mib": {"type": "int", "min": 0, "max": 32768},
    "host_weight_policy": {"type": "enum", "allowed": ("evict", "pagecache", "keep")},
    "max_context": {"type": "int", "min": 4096, "max": 524288},
    "disk_kv_write_mib_s": {"type": "int", "min": 0, "max": 2048},
    "disk_kv_gib": {"type": "int", "min": 1, "max": 512},
}

RSI_DIAGNOSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bottleneck": {
            "type": "string",
            "enum": ["kv_pressure", "prefill_stall", "cache_thrash", "memory_pressure", "balanced"],
        },
        "hypothesis": {"type": "string"},
        "changes": {
            "type": "object",
            "properties": {
                "kv_dtype": {"type": "string", "enum": ["int8", "k8v4", "rk8v4", "nvfp4", "rk4v4", "fp8", "bf16"]},
                "kv_policy": {"type": "string", "enum": ["nvfp4-vanilla", "nvfp4-anchor-qsa"]},
                "kv_anchor_budget_pct": {"type": "integer", "minimum": 0, "maximum": 25},
                "tier_planner": {"type": "string", "enum": ["lru-uniform", "rr-tail", "quartet-cost-aware"]},
                "think_stitch": {"type": "string", "enum": ["off", "pre-anchor", "tool-gap-spec"]},
                "max_concurrency": {"type": "integer", "minimum": 1, "maximum": 8},
                "prefill_stall_budget_ms": {"type": "integer", "minimum": 0, "maximum": 500},
                "host_cache_mib": {"type": "integer", "minimum": 0, "maximum": 32768},
                "host_weight_policy": {"type": "string", "enum": ["evict", "pagecache", "keep"]},
                "max_context": {"type": "integer", "minimum": 4096, "maximum": 524288},
                "disk_kv_write_mib_s": {"type": "integer", "minimum": 0, "maximum": 2048},
                "disk_kv_gib": {"type": "integer", "minimum": 1, "maximum": 512},
            },
            "additionalProperties": False,
        },
        "expected_delta": {"type": "string"},
    },
    "required": ["bottleneck", "hypothesis", "changes", "expected_delta"],
    "additionalProperties": False,
}


def validate_candidate_patch(
    changes: dict[str, Any],
    tunables_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validates a candidate Tier-1 config patch against whitelist & optional runtime /debug/config bounds."""
    if not isinstance(changes, dict):
        raise ValueError("changes must be a JSON object")
    validated: dict[str, Any] = {}
    for key, val in changes.items():
        if key not in TIER1_WHITELIST:
            raise ValueError(f"Disallowed or unknown Tier-1 tunable: {key!r}")
        spec = TIER1_WHITELIST[key]
        runtime_spec = tunables_meta.get(key) if isinstance(tunables_meta, dict) else None
        if spec["type"] == "enum":
            allowed = spec["allowed"]
            if isinstance(runtime_spec, dict) and isinstance(runtime_spec.get("allowed"), list):
                narrowed = tuple(v for v in runtime_spec["allowed"] if v in allowed)
                if narrowed:
                    allowed = narrowed
            if not isinstance(val, str) or val not in allowed:
                raise ValueError(f"Invalid value for {key}: {val!r} (allowed: {allowed})")
            validated[key] = val
        elif spec["type"] == "int":
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Expected integer for {key}, got {type(val).__name__}")
            lo = spec["min"]
            hi = spec["max"]
            if isinstance(runtime_spec, dict):
                if isinstance(runtime_spec.get("min"), int) and not isinstance(runtime_spec["min"], bool):
                    lo = max(lo, runtime_spec["min"])
                if isinstance(runtime_spec.get("max"), int) and not isinstance(runtime_spec["max"], bool):
                    hi = min(hi, runtime_spec["max"])
            if val < lo or val > hi:
                raise ValueError(
                    f"Value out of range for {key}: {val} not in [{lo}, {hi}]"
                )
            validated[key] = val
    return validated


def _build_diagnosis_prompt(snapshot: dict, objective: str, recent_history: list[dict]) -> str:
    compact = {
        "objective": objective,
        "status": snapshot.get("status", {}),
        "tunables": snapshot.get("config", {}).get("tunables", {}),
        "slots": snapshot.get("slots", {}),
        "cache": snapshot.get("cache", {}),
        "recent_trials": recent_history[-5:],
    }
    return (
        "You are the AtlasInfer self-optimization advisor. Analyze the telemetry snapshot below "
        "and propose a single minimal Tier-1 parameter adjustment to improve the objective "
        "without regressing precision or memory safety. Avoid repeating rejected trials.\n\n"
        f"Snapshot:\n{json.dumps(compact, ensure_ascii=False)}"
    )


def diagnose_snapshot(
    snapshot: dict,
    objective: str = "itl_p95",
    advisor: str = "local",
    base_url: str = "http://127.0.0.1:18090",
    model: str = "qwen4-35b-a3b-nvfp4",
    provider: str = "openai",
    api_key_env: str | None = None,
    recent_history: list[dict] | None = None,
    timeout: float = 60.0,
) -> dict:
    """Queries local :8080 (JSON Schema constrained) or external advisor for a validated proposal."""
    prompt = _build_diagnosis_prompt(snapshot, objective, recent_history or [])
    headers = {"Content-Type": "application/json"}
    if api_key_env:
        key = os.environ.get(api_key_env, "")
        if key:
            if provider == "anthropic":
                headers["x-api-key"] = key
                headers["anthropic-version"] = "2023-06-01"
            else:
                headers["Authorization"] = f"Bearer {key}"

    if advisor == "external" and provider == "anthropic":
        url = f"{base_url.rstrip('/')}/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 256,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt + "\nReturn ONLY valid JSON."}],
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")
    else:
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "atlas_rsi_diagnosis",
                    "strict": True,
                    "schema": RSI_DIAGNOSIS_SCHEMA,
                },
            },
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = raw["choices"][0]["message"].get("content") or "{}"

    proposal = json.loads(text)
    tunables_meta = snapshot.get("config", {}).get("tunables")
    proposal["changes"] = validate_candidate_patch(
        proposal.get("changes", {}),
        tunables_meta=tunables_meta if isinstance(tunables_meta, dict) else None,
    )
    proposal["advisor"] = advisor
    return proposal
