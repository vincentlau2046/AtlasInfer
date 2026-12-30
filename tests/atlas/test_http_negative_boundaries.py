#!/usr/bin/env python3
"""Live HTTP negative-boundary, admin-auth, and Prometheus parity probe for AtlasInfer.

Verifies commercial robustness against malformed/adversarial inputs without crashing or
leaking slots:
  1. Malformed JSON -> clean HTTP 400 (OpenAI & Anthropic endpoints)
  2. Empty/missing messages -> clean HTTP 400
  3. Invalid parameters (negative max_tokens / bad types) -> clean HTTP 400
  4. Prompt strictly exceeding max_context -> clean HTTP 400 (never 500 or OOM crash)
  5. Admin write auth (when --admin-token configured): no-token & bad-token -> 401;
     Bearer & x-api-key -> 200
  6. Live /metrics Prometheus parity: every metric referenced in
     deploy/observability/{prometheus-alerts.yaml,grafana-dashboard.json} is emitted
  7. Post-probe recovery: valid inference succeeds (200) and active_requests returns to 0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
METRIC_RE = re.compile(r"\b(atlas_[a-z0-9_]+)\b")


def raw_request(
    method: str,
    url: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")


def extract_referenced_observability_metrics(repo_root: Path = REPO_ROOT) -> set[str]:
    metrics: set[str] = set()
    alerts = repo_root / "deploy" / "observability" / "prometheus-alerts.yaml"
    dash = repo_root / "deploy" / "observability" / "grafana-dashboard.json"
    if alerts.is_file():
        metrics.update(METRIC_RE.findall(alerts.read_text(encoding="utf-8")))
    if dash.is_file():
        metrics.update(METRIC_RE.findall(dash.read_text(encoding="utf-8")))
    return metrics


def run_negative_suite(
    data_url: str,
    admin_url: str,
    model_id: str,
    admin_token: str = "",
) -> dict[str, Any]:
    data_url = data_url.rstrip("/")
    admin_url = admin_url.rstrip("/")
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    # 0. Inspect status for max_context
    code, body = raw_request("GET", f"{admin_url}/v1/status")
    status = json.loads(body) if code == 200 else {}
    max_ctx = int(status.get("max_context", 32768))
    record("status_ready", code == 200 and status.get("state") == "L0_ACTIVE", f"http={code} state={status.get('state')} max_ctx={max_ctx}")

    # 1. Malformed JSON (OpenAI + Anthropic)
    c1, b1 = raw_request("POST", f"{data_url}/v1/chat/completions", b"{not-valid-json", {"Content-Type": "application/json"})
    record("openai_malformed_json_400", 400 <= c1 < 500, f"http={c1} body={b1[:120]}")

    c2, b2 = raw_request(
        "POST",
        f"{data_url}/v1/messages",
        b"{not-valid-json",
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "neg-test"},
    )
    record("anthropic_malformed_json_400", 400 <= c2 < 500, f"http={c2} body={b2[:120]}")

    # 2. Empty messages
    c3, b3 = raw_request(
        "POST",
        f"{data_url}/v1/chat/completions",
        json.dumps({"model": model_id, "messages": [], "max_tokens": 8}).encode(),
        {"Content-Type": "application/json"},
    )
    record("openai_empty_messages_400", 400 <= c3 < 500, f"http={c3} body={b3[:120]}")

    c4, b4 = raw_request(
        "POST",
        f"{data_url}/v1/messages",
        json.dumps({"model": model_id, "messages": [], "max_tokens": 8}).encode(),
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "neg-test"},
    )
    record("anthropic_empty_messages_400", 400 <= c4 < 500, f"http={c4} body={b4[:120]}")

    # 3. Negative max_tokens
    c5, b5 = raw_request(
        "POST",
        f"{data_url}/v1/chat/completions",
        json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": -5,
        }).encode(),
        {"Content-Type": "application/json"},
    )
    record("openai_negative_max_tokens_400", 400 <= c5 < 500, f"http={c5} body={b5[:120]}")

    # 4. Context overflow (> max_context tokens)
    # Each " word" is 1 token -> max_ctx + 2048 words safely exceeds max_context
    oversized = " alpha" * (max_ctx + 2048)
    c6, b6 = raw_request(
        "POST",
        f"{data_url}/v1/chat/completions",
        json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": oversized}],
            "max_tokens": 8,
            "temperature": 0.0,
        }).encode(),
        {"Content-Type": "application/json"},
        timeout=60.0,
    )
    record("openai_context_overflow_400", 400 <= c6 < 500, f"http={c6} body={b6[:140]}")

    # 5. Admin write auth boundary (when admin_token configured)
    if admin_token:
        c_unauth, _ = raw_request("POST", f"{admin_url}/admin/metrics/reset", b"{}", {"Content-Type": "application/json"})
        c_wrong, _ = raw_request(
            "POST",
            f"{admin_url}/admin/metrics/reset",
            b"{}",
            {"Content-Type": "application/json", "Authorization": "Bearer wrong-token"},
        )
        c_bearer, _ = raw_request(
            "POST",
            f"{admin_url}/admin/metrics/reset",
            b"{}",
            {"Content-Type": "application/json", "Authorization": f"Bearer {admin_token}"},
        )
        c_xkey, _ = raw_request(
            "POST",
            f"{admin_url}/admin/metrics/reset",
            b"{}",
            {"Content-Type": "application/json", "x-api-key": admin_token},
        )
        record(
            "admin_auth_enforcement",
            (c_unauth == 401 and c_wrong == 401 and c_bearer == 200 and c_xkey == 200),
            f"unauth={c_unauth} wrong={c_wrong} bearer={c_bearer} x-api-key={c_xkey}",
        )

    # 6. Live /metrics Prometheus parity with deploy/observability/*
    cm, bm = raw_request("GET", f"{admin_url}/metrics")
    emitted = set(METRIC_RE.findall(bm)) if cm == 200 else set()
    referenced = extract_referenced_observability_metrics()
    missing = sorted(referenced - emitted)
    record(
        "live_prometheus_observability_parity",
        cm == 200 and len(referenced) > 0 and len(missing) == 0,
        f"http={cm} referenced={len(referenced)} emitted={len(emitted)} missing={missing}",
    )

    # 7. Recovery probe: valid completion succeeds & slots clean
    c_ok, b_ok = raw_request(
        "POST",
        f"{data_url}/v1/chat/completions",
        json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with exactly: NEG_BOUNDARY_OK"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
        {"Content-Type": "application/json"},
        timeout=60.0,
    )
    c_st2, b_st2 = raw_request("GET", f"{admin_url}/v1/status")
    st2 = json.loads(b_st2) if c_st2 == 200 else {}
    record(
        "post_negative_recovery",
        c_ok == 200 and c_st2 == 200 and int(st2.get("active_requests", -1)) == 0,
        f"infer_http={c_ok} active={st2.get('active_requests')} io={st2.get('storage_io_status')}",
    )

    all_ok = all(c["ok"] for c in checks)
    return {"pass": all_ok, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-url", default="http://127.0.0.1:18090")
    parser.add_argument("--admin-url", default="http://127.0.0.1:18091")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--admin-token", default="")
    args = parser.parse_args(argv)

    result = run_negative_suite(args.data_url, args.admin_url, args.model_id, args.admin_token)
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
