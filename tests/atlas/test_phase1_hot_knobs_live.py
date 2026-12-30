#!/usr/bin/env python3
"""Live RTX 5090 D verification suite for AtlasInfer v0.2.25 Phase 1:
  - Lock-free Class A hot-reloadable runtime knobs (GET/PATCH /admin/runtime-knobs, POST /reset)
  - Transactional validation & --admin-token auth enforcement (401/400/200)
  - Zero-downtime live hot-reload behavioral A/B (draft_tokens_cap, think_stitch_enabled, scheduler knobs)
  - Anonymized zero-prompt Workload Fingerprint (GET/POST /v1/rsi/workload-profile) & Prometheus metrics
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from typing import Any


def http_req(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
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


def run_suite(
    data_url: str,
    admin_url: str,
    model_id: str,
    admin_token: str = "",
) -> dict[str, Any]:
    data_url = data_url.rstrip("/")
    admin_url = admin_url.rstrip("/")
    auth = {"Authorization": f"Bearer {admin_token}"} if admin_token else {}
    checks: list[dict[str, Any]] = []

    def rec(name: str, ok: bool, detail: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. Inspect initial runtime knobs
    c_get, knobs0 = http_req("GET", f"{admin_url}/admin/runtime-knobs")
    rec(
        "get_runtime_knobs_schema",
        c_get == 200
        and knobs0.get("knob_class") == "A_hot_reload"
        and knobs0.get("requires_restart") is False
        and knobs0.get("overridden_keys") == []
        and knobs0.get("current") == knobs0.get("baseline"),
        {"http": c_get, "gen": knobs0.get("generation"), "draft_max": knobs0.get("bounds", {}).get("draft_tokens_cap", {}).get("max")},
    )
    gen0 = int(knobs0.get("generation", 1))
    draft_max = int(knobs0.get("bounds", {}).get("draft_tokens_cap", {}).get("max", 0))

    # 2. Auth enforcement when admin_token is active
    if admin_token:
        c_noauth, _ = http_req("PATCH", f"{admin_url}/admin/runtime-knobs", {"decode_rounds_per_prefill": 16})
        c_badauth, _ = http_req(
            "PATCH",
            f"{admin_url}/admin/runtime-knobs",
            {"decode_rounds_per_prefill": 16},
            {"Authorization": "Bearer wrong-token"},
        )
        c_reset_noauth, _ = http_req("POST", f"{admin_url}/admin/runtime-knobs/reset", {})
        c_wp_noauth, _ = http_req("POST", f"{admin_url}/v1/rsi/workload-profile/reset", {})
        rec(
            "admin_token_enforced_on_phase1_writes",
            c_noauth == 401 and c_badauth == 401 and c_reset_noauth == 401 and c_wp_noauth == 401,
            {"patch_noauth": c_noauth, "patch_bad": c_badauth, "reset_noauth": c_reset_noauth, "wp_reset_noauth": c_wp_noauth},
        )

    # 3. Transactional validation: unknown key & out-of-bounds mixed with valid key must NOT mutate state
    c_unk, b_unk = http_req("PATCH", f"{admin_url}/admin/runtime-knobs", {"changes": {"decode_rounds_per_prefill": 10, "bogus_knob": 1}}, auth)
    c_oob, b_oob = http_req("PATCH", f"{admin_url}/admin/runtime-knobs", {"changes": {"decode_rounds_per_prefill": 10, "draft_tokens_cap": draft_max + 5}}, auth)
    _, knobs_after_bad = http_req("GET", f"{admin_url}/admin/runtime-knobs")
    rec(
        "transactional_reject_no_partial_mutation",
        c_unk == 400
        and c_oob == 400
        and knobs_after_bad.get("generation") == gen0
        and knobs_after_bad.get("overridden_keys") == [],
        {"unk_http": c_unk, "oob_http": c_oob, "gen_unchanged": knobs_after_bad.get("generation") == gen0},
    )

    # 4. Reset workload fingerprint cleanly, run canary prompt containing unique secret marker to verify ZERO prompt leakage
    c_wpr, _ = http_req("POST", f"{admin_url}/v1/rsi/workload-profile/reset", {}, auth)
    rec("workload_profile_reset", c_wpr == 200, {"http": c_wpr})

    secret_canary = "PROMPT_CANARY_NEVER_APPEAR_IN_FINGERPRINT_987654"
    prefix_code = "".join(f"def fn_{i}(x): return x + {i}\n" for i in range(180))

    def send_infer(user_msg: str, max_tokens: int = 48, with_tools: bool = False) -> tuple[int, dict[str, Any], float]:
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": prefix_code + f"# {secret_canary}"},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if with_tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from disk",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                    },
                }
            ]
        t0 = time.monotonic()
        code, resp = http_req("POST", f"{data_url}/v1/chat/completions", body)
        return code, resp if isinstance(resp, dict) else {}, round((time.monotonic() - t0) * 1000.0, 2)

    # 5. Live hot-reload behavioral A/B on draft_tokens_cap (when drafter loaded) + scheduler/storage knobs
    if draft_max > 0:
        # Disable speculation LIVE via PATCH /admin/runtime-knobs (zero restart)
        c_p0, b_p0 = http_req(
            "PATCH",
            f"{admin_url}/admin/runtime-knobs",
            {"changes": {"draft_tokens_cap": 0, "decode_rounds_per_prefill": 16, "short_lead_threshold": 768, "disk_kv_write_mib_s": 256, "ple_backoff_pause_ms": 18.0}},
            auth,
        )
        _, wp_before_cap0 = http_req("GET", f"{admin_url}/v1/rsi/workload-profile")
        prop_before = int(wp_before_cap0.get("speculation", {}).get("proposed_tokens_total", 0))
        c_inf0, _, ms_cap0 = send_infer("Write a Python binary search implementation with docstrings.", max_tokens=96)
        _, wp_after_cap0 = http_req("GET", f"{admin_url}/v1/rsi/workload-profile")
        prop_after_cap0 = int(wp_after_cap0.get("speculation", {}).get("proposed_tokens_total", 0))

        # Re-enable full speculation LIVE via PATCH (zero restart)
        c_pmax, _ = http_req(
            "PATCH",
            f"{admin_url}/admin/runtime-knobs",
            {"changes": {"draft_tokens_cap": draft_max}},
            auth,
        )
        c_inf1, _, ms_capmax = send_infer("Write a Python merge sort implementation with docstrings.", max_tokens=96)
        _, wp_after_capmax = http_req("GET", f"{admin_url}/v1/rsi/workload-profile")
        prop_after_capmax = int(wp_after_capmax.get("speculation", {}).get("proposed_tokens_total", 0))

        rec(
            "live_hot_reload_draft_tokens_cap_ab",
            c_p0 == 200
            and c_pmax == 200
            and c_inf0 == 200
            and c_inf1 == 200
            and (prop_after_cap0 == prop_before)
            and (prop_after_capmax > prop_after_cap0),
            {
                "cap0_ms": ms_cap0,
                "capmax_ms": ms_capmax,
                "proposed_delta_at_cap0": prop_after_cap0 - prop_before,
                "proposed_delta_at_capmax": prop_after_capmax - prop_after_cap0,
                "overridden_count": len(b_p0.get("overridden_keys", [])),
            },
        )
    else:
        c_p0, b_p0 = http_req(
            "PATCH",
            f"{admin_url}/admin/runtime-knobs",
            {"changes": {"decode_rounds_per_prefill": 16, "prefill_max_skip": 4, "disk_kv_write_mib_s": 256, "ple_backoff_pause_ms": 18.0, "disk_redundant_tail_gap": 512}},
            auth,
        )
        c_inf0, _, ms_patched = send_infer("Write a Python binary search implementation.", max_tokens=64, with_tools=True)
        rec(
            "live_hot_reload_scheduler_storage_knobs",
            c_p0 == 200 and c_inf0 == 200 and len(b_p0.get("overridden_keys", [])) >= 4,
            {"patch_http": c_p0, "infer_http": c_inf0, "ms": ms_patched, "overridden": b_p0.get("overridden_keys")},
        )

    # 5b. Live zero-restart hot-toggle of think_stitch_enabled (if prefix reuse available & baseline off)
    if (
        knobs0.get("bounds", {}).get("think_stitch_enabled", {}).get("available") is True
        and knobs0.get("baseline", {}).get("think_stitch_enabled") is False
    ):
        _, st_pre_stitch = http_req("GET", f"{admin_url}/v1/status")
        q_before = int(st_pre_stitch.get("specstitch", {}).get("queued", 0))
        c_on, _ = http_req(
            "PATCH",
            f"{admin_url}/admin/runtime-knobs",
            {"changes": {"think_stitch_enabled": True, "specstitch_min_tokens": 16}},
            auth,
        )
        # Send one thinking-enabled tool-call turn so SpecStitch queues CP_clean during the 1.2s gap
        stitch_body = {
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": prefix_code
                    + "You are a concise code reviewer. Think in 1-2 short sentences (under 30 words), then immediately call read_file.",
                },
                {"role": "user", "content": "Inspect src/core/runtime_knobs.cpp using read_file."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from disk",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                    },
                }
            ],
            "max_tokens": 384,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        c_st_inf, b_st_inf = http_req("POST", f"{data_url}/v1/chat/completions", stitch_body)
        time.sleep(1.2)
        _, st_post_stitch = http_req("GET", f"{admin_url}/v1/status")
        q_after = int(st_post_stitch.get("specstitch", {}).get("queued", 0))
        comp_after = int(st_post_stitch.get("specstitch", {}).get("completed", 0))
        st_choice = (b_st_inf.get("choices") or [{}])[0] if isinstance(b_st_inf, dict) else {}
        st_msg = st_choice.get("message", {}) if isinstance(st_choice, dict) else {}
        rec(
            "live_hot_reload_think_stitch_toggle",
            c_on == 200 and c_st_inf == 200 and q_after > q_before and comp_after > 0,
            {
                "patch_http": c_on,
                "infer_http": c_st_inf,
                "finish_reason": st_choice.get("finish_reason"),
                "has_reasoning": bool(st_msg.get("reasoning_content")),
                "has_tool_calls": bool(st_msg.get("tool_calls")),
                "queued_delta": q_after - q_before,
                "completed": comp_after,
            },
        )

    # 6. Trigger 1 context_length_exceeded + 1 tool request to verify fingerprint captures both
    _, st = http_req("GET", f"{admin_url}/v1/status")
    max_ctx = int(st.get("max_context", 32768))
    c_ovf, _ = http_req(
        "POST",
        f"{data_url}/v1/chat/completions",
        {"model": model_id, "messages": [{"role": "user", "content": " tok" * (max_ctx + 1024)}], "max_tokens": 8},
    )
    c_tool, _, _ = send_infer("Inspect README.md using read_file.", max_tokens=48, with_tools=True)
    time.sleep(0.25)

    # 7. Inspect /v1/rsi/workload-profile (verify zero prompt canary leak + accurate counters + idle_seconds + signal)
    c_wp, wp = http_req("GET", f"{admin_url}/v1/rsi/workload-profile")
    wp_raw = json.dumps(wp)
    sig_codes = [s.get("code") for s in wp.get("signals", [])]
    rec(
        "workload_profile_accuracy_and_zero_prompt_leak",
        c_wp == 200
        and secret_canary not in wp_raw
        and wp.get("privacy_policy") == "zero_prompt_histograms_only"
        and int(wp.get("totals", {}).get("requests_ok", 0)) >= 2
        and int(wp.get("totals", {}).get("requests_context_overflow", 0)) >= 1
        and int(wp.get("totals", {}).get("requests_with_tools", 0)) >= 1
        and float(wp.get("idle_seconds", 0.0)) > 0.0
        and "context_overflow_pressure" in sig_codes,
        {
            "http": c_wp,
            "requests_ok": wp.get("totals", {}).get("requests_ok"),
            "context_overflow": wp.get("totals", {}).get("requests_context_overflow"),
            "with_tools": wp.get("totals", {}).get("requests_with_tools"),
            "idle_seconds": round(float(wp.get("idle_seconds", 0.0)), 3),
            "signals": sig_codes,
            "zero_prompt_leak": secret_canary not in wp_raw,
        },
    )

    # 8. Reset hot knobs back to baseline & verify /metrics + /v1/status reflect new generation
    c_rst, b_rst = http_req("POST", f"{admin_url}/admin/runtime-knobs/reset", {}, auth)
    c_met, raw_met = http_req("GET", f"{admin_url}/metrics")
    _, st_end = http_req("GET", f"{admin_url}/v1/status")
    rec(
        "reset_knobs_and_prometheus_metrics",
        c_rst == 200
        and b_rst.get("overridden_keys") == []
        and b_rst.get("current") == b_rst.get("baseline")
        and int(b_rst.get("generation", 0)) > gen0
        and c_met == 200
        and "atlas_runtime_knobs_generation" in str(raw_met)
        and "atlas_idle_seconds" in str(raw_met)
        and "atlas_workload_requests_total" in str(raw_met)
        and st_end.get("runtime_knobs_generation") == b_rst.get("generation")
        and st_end.get("storage_io_status") == "ok",
        {
            "reset_http": c_rst,
            "final_gen": b_rst.get("generation"),
            "overridden_after_reset": b_rst.get("overridden_keys"),
            "status_io": st_end.get("storage_io_status"),
        },
    )

    return {"pass": all(c["ok"] for c in checks), "model_id": model_id, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-url", default="http://127.0.0.1:18090")
    ap.add_argument("--admin-url", default="http://127.0.0.1:18091")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--admin-token", default="")
    args = ap.parse_args()
    out = run_suite(args.data_url, args.admin_url, args.model_id, args.admin_token)
    print(json.dumps(out, indent=2))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
