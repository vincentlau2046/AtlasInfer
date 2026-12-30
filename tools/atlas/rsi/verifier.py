"""Hard regression gate and pluggable external OpenAI/Anthropic semantic-diff verifier."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from . import EXIT_IMPROVED, EXIT_NO_IMPROVEMENT, EXIT_REGRESSION_BLOCKED


def _objective_value(report: dict, objective: str) -> tuple[float, bool]:
    """Returns (metric_value, lower_is_better)."""
    conc = report.get("concurrency", {})
    c4 = conc.get("c4", conc.get("c1", {}))
    if objective == "itl_p95":
        return float(c4.get("itl_p95_ms", 1e9)), True
    if objective == "ttft":
        return float(c4.get("ttft_p50_ms", 1e9)), True
    if objective == "throughput":
        return float(c4.get("aggregate_tok_s", 0.0)), False
    raise ValueError(f"Unsupported RSI objective: {objective!r}")


def call_external_verifier(
    samples_path: Path,
    provider: str,
    base_url: str,
    model: str,
    api_key_env: str | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Calls a pluggable OpenAI- or Anthropic-compatible model to audit candidate samples."""
    samples: list[dict] = []
    if samples_path.is_file():
        for line in samples_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                samples.append(json.loads(line))
    prompt = (
        "You are an independent precision auditor for AtlasInfer. Review the candidate model "
        "outputs below for reasoning loops, truncation, or schema drift. "
        'Reply ONLY with JSON: {"approved": true|false, "reason": "..."}.\n\n'
        f"Samples:\n{json.dumps(samples[:10], ensure_ascii=False)}"
    )
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(api_key_env, "") if api_key_env else ""
    if provider == "anthropic":
        if key:
            headers["x-api-key"] = key
        headers["anthropic-version"] = "2023-06-01"
        url = f"{base_url.rstrip('/')}/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 128,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")
    elif provider == "openai":
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": model,
            "max_tokens": 128,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = raw["choices"][0]["message"].get("content") or "{}"
    else:
        raise ValueError(f"Unsupported verifier provider: {provider!r}")

    verdict = json.loads(text)
    return {
        "provider": provider,
        "model": model,
        "approved": bool(verdict.get("approved", False)),
        "reason": str(verdict.get("reason", "")),
    }


def evaluate_candidate(
    baseline_report: dict,
    candidate_report: dict,
    objective: str = "itl_p95",
    samples_path: Path | None = None,
    verifier_provider: str | None = None,
    verifier_base_url: str | None = None,
    verifier_model: str | None = None,
    verifier_api_key_env: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Applies deterministic hard regression gates + optional external semantic verifier."""
    reasons: list[str] = []

    if not candidate_report.get("pass", False):
        reasons.append("candidate failed base rsi-fast pass gate")

    b_needle = baseline_report.get("needle_copy_edit", {}).get("exact_copy_edit_rate", 1.0)
    c_needle = candidate_report.get("needle_copy_edit", {}).get("exact_copy_edit_rate", 0.0)
    if c_needle < b_needle - 0.02:
        reasons.append(f"needle exact_copy_edit_rate regressed: {c_needle:.3f} < {b_needle:.3f} - 0.02")

    b_code = baseline_report.get("coding_eval", {}).get("pass_at_1", 1.0)
    c_code = candidate_report.get("coding_eval", {}).get("pass_at_1", 0.0)
    if c_code < b_code - 0.02:
        reasons.append(f"coding pass@1 regressed: {c_code:.3f} < {b_code:.3f} - 0.02")

    st = candidate_report.get("status_after", {})
    if float(st.get("swap_delta_mib", 0.0)) > 0.0:
        reasons.append(f"non-zero swap delta: {st.get('swap_delta_mib')} MiB")
    if float(st.get("host_weight_shadow_mib", 0.0)) >= 64.0:
        reasons.append(f"host_weight_shadow_mib exceeded 64 MiB: {st.get('host_weight_shadow_mib')}")
    if int(st.get("restore_write_overlaps", 0)) > 0:
        reasons.append(f"non-zero restore_write_overlaps: {st.get('restore_write_overlaps')}")
    io_status = str(st.get("storage_io_status", "ok"))
    if io_status != "ok":
        reasons.append(f"storage_io_status degraded: {io_status}")

    ext_verdict: dict[str, Any] | None = None
    if not reasons and verifier_provider and verifier_base_url and verifier_model and samples_path:
        ext_verdict = call_external_verifier(
            samples_path=samples_path,
            provider=verifier_provider,
            base_url=verifier_base_url,
            model=verifier_model,
            api_key_env=verifier_api_key_env,
        )
        if not ext_verdict["approved"]:
            reasons.append(f"external verifier veto: {ext_verdict['reason']}")

    b_val, lower_is_better = _objective_value(baseline_report, objective)
    c_val, _ = _objective_value(candidate_report, objective)
    improved = (c_val < b_val * 0.99) if lower_is_better else (c_val > b_val * 1.01)

    if reasons:
        code = EXIT_REGRESSION_BLOCKED
        decision = "regression_blocked"
    elif improved:
        code = EXIT_IMPROVED
        decision = "improved"
    else:
        code = EXIT_NO_IMPROVEMENT
        decision = "no_improvement_rolled_back"

    return code, {
        "decision": decision,
        "exit_code": code,
        "objective": objective,
        "baseline_value": b_val,
        "candidate_value": c_val,
        "lower_is_better": lower_is_better,
        "regression_reasons": reasons,
        "external_verifier": ext_verdict,
    }
