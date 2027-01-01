"""Deterministic causal-rule & coordinate-search optimizer + Pareto gate for AtlasInfer RSI."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .storage import ALL_CLASS_A_KNOBS


def diff_signature(diff: dict[str, Any]) -> str:
    """Stable content hash of a parameter diff for reject-cooldown deduplication."""
    canon = json.dumps(diff, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def _clamp_to_bound(key: str, val: Any, bounds: dict[str, Any]) -> Any | None:
    spec = bounds.get(key)
    if not isinstance(spec, dict):
        return None
    if spec.get("type") == "bool":
        if spec.get("available") is False:
            return None
        return bool(val)
    if spec.get("type") == "int":
        lo = int(spec.get("min", 0))
        hi = int(spec.get("max", 0))
        if hi < lo:
            return None
        iv = max(lo, min(hi, int(val)))
        return iv
    if spec.get("type") == "number":
        lo_f = float(spec.get("min", 0.0))
        hi_f = float(spec.get("max", 0.0))
        if hi_f < lo_f:
            return None
        return round(max(lo_f, min(hi_f, float(val))), 2)
    return None


def _sanitize_candidate(
    raw_changes: dict[str, Any],
    current: dict[str, Any],
    bounds: dict[str, Any],
    allowed_knobs: set[str],
) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in raw_changes.items():
        if k not in allowed_knobs or k not in ALL_CLASS_A_KNOBS:
            continue
        clamped = _clamp_to_bound(k, v, bounds)
        if clamped is None:
            continue
        if current.get(k) == clamped:
            continue
        clean[k] = clamped
    return clean


def generate_class_a_candidates(
    workload_profile: dict[str, Any],
    knobs_snapshot: dict[str, Any],
    policy: dict[str, Any],
    nvme_calibration: dict[str, Any] | None = None,
    rejected_signatures: dict[str, float] | None = None,
    force_explore: bool = False,
) -> list[dict[str, Any]]:
    """Generates bounded, deduplicated Class A hot-reload candidates from real bottleneck signals."""
    current = knobs_snapshot.get("current") or {}
    bounds = knobs_snapshot.get("bounds") or {}
    allowed = set(policy.get("allowed_class_a_knobs") or ALL_CLASS_A_KNOBS)
    rejected = rejected_signatures or {}
    max_candidates = max(1, int(policy.get("max_candidates_per_cycle", 4)))

    signals = workload_profile.get("signals") or []
    sig_codes = {str(s.get("code", "")) for s in signals if isinstance(s, dict)}
    spec_info = workload_profile.get("speculation") or {}
    storage_info = workload_profile.get("storage_summary") or {}
    totals = workload_profile.get("totals") or {}
    conc = (workload_profile.get("distributions") or {}).get("concurrency") or {}
    c1 = int(conc.get("c1", 0))
    c_total = sum(int(conc.get(k, 0)) for k in ("c1", "c2_3", "c4_6", "c7_plus"))
    draft_max = int((bounds.get("draft_tokens_cap") or {}).get("max", 0))

    raw_proposals: list[tuple[str, str, dict[str, Any]]] = []

    # 1. Shared NVMe PLE contention -> calibrated write rate + backoff pause tuning
    if "shared_nvme_ple_contention" in sig_codes or int(storage_info.get("spill_ple_backoffs", 0)) > 0:
        if isinstance(nvme_calibration, dict) and isinstance(nvme_calibration.get("recommended_knobs"), dict):
            rec = nvme_calibration["recommended_knobs"]
            raw_proposals.append((
                "shared_nvme_ple_contention",
                "Apply NVMe pSLC calibrated write cap and PLE backoff threshold.",
                {
                    "disk_kv_write_mib_s": rec.get("disk_kv_write_mib_s", 128),
                    "ple_backoff_pause_ms": rec.get("ple_backoff_pause_ms", 18.0),
                },
            ))
        raw_proposals.append((
            "shared_nvme_ple_contention",
            "Cap background disk KV spill to 128 MiB/s with tighter 18 ms PLE pause.",
            {"disk_kv_write_mib_s": 128, "ple_backoff_pause_ms": 18.0},
        ))
        raw_proposals.append((
            "shared_nvme_ple_contention",
            "Cap background disk KV spill to 192 MiB/s and widen redundant tail gap.",
            {"disk_kv_write_mib_s": 192, "disk_redundant_tail_gap": 1536},
        ))

    # 2. Single-agent tool-heavy -> enable SpecStitch + tune draft_tokens_cap
    if "single_agent_tool_heavy" in sig_codes or (c_total > 0 and c1 / c_total >= 0.70 and int(totals.get("requests_with_tools", 0)) > 0):
        raw_proposals.append((
            "single_agent_tool_heavy",
            "Enable tool-gap SpecStitch background stitching for single-agent tool reuse.",
            {"think_stitch_enabled": True, "specstitch_min_tokens": 128},
        ))
        if draft_max >= 4:
            cur_d = int(current.get("draft_tokens_cap", draft_max))
            alt_d = draft_max if cur_d < draft_max else max(2, draft_max - 2)
            raw_proposals.append((
                "single_agent_tool_heavy",
                f"Tune speculation draft_tokens_cap to {alt_d} for single-agent tool cadence.",
                {"draft_tokens_cap": alt_d},
            ))

    # 3. Low speculation acceptance -> dial down draft_tokens_cap
    if "low_speculation_acceptance" in sig_codes and draft_max > 0:
        cur_d = int(current.get("draft_tokens_cap", draft_max))
        if cur_d > 2:
            raw_proposals.append((
                "low_speculation_acceptance",
                f"Reduce draft_tokens_cap ({cur_d} -> {max(1, cur_d // 2)}) to cut wasted draft verify work.",
                {"draft_tokens_cap": max(1, cur_d // 2)},
            ))
        raw_proposals.append((
            "low_speculation_acceptance",
            "Disable speculative drafting (draft_tokens_cap=0) under low acceptance workload.",
            {"draft_tokens_cap": 0},
        ))

    # 4. High concurrency burst / tail TTFT -> coordinate search over scheduler interleaving
    if "high_concurrency_burst" in sig_codes or "tail_ttft_pressure" in sig_codes:
        cur_drp = int(current.get("decode_rounds_per_prefill", 32))
        raw_proposals.append((
            "high_concurrency_burst",
            "Reduce decode_rounds_per_prefill and prefill_max_skip to lower burst TTFT tail.",
            {
                "decode_rounds_per_prefill": max(4, cur_drp // 2),
                "prefill_max_skip": 4,
            },
        ))
        raw_proposals.append((
            "high_concurrency_burst",
            "Tighten short_lead_threshold and pace admission_batch=2 during concurrent bursts.",
            {"short_lead_threshold": 256, "admission_batch": 2},
        ))

    # 5. Disk quota thrashing -> suppress redundant disk endpoints more aggressively
    if "disk_quota_thrashing" in sig_codes:
        raw_proposals.append((
            "disk_quota_thrashing",
            "Increase disk_redundant_tail_gap to 2048 to curb low-value endpoint disk writes.",
            {"disk_redundant_tail_gap": 2048},
        ))

    # 6. Manual force exploration when no bottleneck signal fired yet
    if force_explore and not raw_proposals:
        if draft_max >= 4:
            cur_d = int(current.get("draft_tokens_cap", draft_max))
            if cur_d < draft_max:
                raw_proposals.append((
                    "manual_exploration",
                    f"Restore draft_tokens_cap to full captured window ({draft_max}).",
                    {"draft_tokens_cap": draft_max},
                ))
            else:
                raw_proposals.append((
                    "manual_exploration",
                    f"Explore compact speculation window (draft_tokens_cap={max(2, draft_max - 2)}).",
                    {"draft_tokens_cap": max(2, draft_max - 2)},
                ))
        cur_drp = int(current.get("decode_rounds_per_prefill", 32))
        target_drp = 16 if cur_drp != 16 else 8
        raw_proposals.append((
            "manual_exploration",
            f"Explore scheduler decode_rounds_per_prefill={target_drp} and prefill_max_skip=6.",
            {"decode_rounds_per_prefill": target_drp, "prefill_max_skip": 6},
        ))
        if (bounds.get("think_stitch_enabled") or {}).get("available") and not current.get("think_stitch_enabled"):
            raw_proposals.append((
                "manual_exploration",
                "Evaluate enabling tool-gap SpecStitch hot toggle.",
                {"think_stitch_enabled": True, "specstitch_min_tokens": 128},
            ))

    candidates: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for reason_code, rationale, raw_diff in raw_proposals:
        clean = _sanitize_candidate(raw_diff, current, bounds, allowed)
        if not clean:
            continue
        sig = diff_signature(clean)
        if sig in seen_sigs or sig in rejected:
            continue
        seen_sigs.add(sig)
        candidates.append({
            "signal_code": reason_code,
            "rationale": rationale,
            "changes": clean,
            "signature": sig,
        })
        if len(candidates) >= max_candidates:
            break
    return candidates


_COORDINATE_STEPS: dict[str, float | int] = {
    "disk_kv_write_mib_s": 32,
    "ple_backoff_pause_ms": 4.0,
    "decode_rounds_per_prefill": 4,
    "short_lead_threshold": 128,
    "prefill_max_skip": 2,
    "draft_tokens_cap": 1,
    "specstitch_min_tokens": 64,
    "disk_redundant_tail_gap": 512,
    "admission_batch": 1,
}


def generate_coordinate_refinements(
    best_changes: dict[str, Any],
    baseline_knobs: dict[str, Any],
    knobs_snapshot: dict[str, Any],
    policy: dict[str, Any],
    rejected_signatures: dict[str, float] | None = None,
    tried_signatures: set[str] | None = None,
    max_refinements: int = 2,
) -> list[dict[str, Any]]:
    """Stage-2 local coordinate refinement around the best Stage-1 candidate's numeric axis."""
    bounds = knobs_snapshot.get("bounds") or {}
    allowed = set(policy.get("allowed_class_a_knobs") or ALL_CLASS_A_KNOBS)
    rejected = rejected_signatures or {}
    tried = set(tried_signatures or set())
    tried.add(diff_signature(best_changes))

    refinements: list[dict[str, Any]] = []
    for axis, val in best_changes.items():
        if axis not in _COORDINATE_STEPS or axis not in allowed:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        step = _COORDINATE_STEPS[axis]
        if axis == "decode_rounds_per_prefill" and int(val) <= 8:
            step = 2
        # Probe both directions along the improving axis (toward tighter/finer then wider)
        for delta in (-step, step):
            probe_val = round(val + delta, 2) if isinstance(step, float) else int(val + delta)
            cand_raw = dict(best_changes)
            cand_raw[axis] = probe_val
            clean = _sanitize_candidate(cand_raw, baseline_knobs, bounds, allowed)
            if not clean or clean.get(axis) == val:
                continue
            sig = diff_signature(clean)
            if sig in tried or sig in rejected:
                continue
            tried.add(sig)
            refinements.append({
                "signal_code": "coordinate_refinement",
                "rationale": f"Stage-2 local coordinate refinement around winning {axis}={val} -> {clean.get(axis)}.",
                "changes": clean,
                "signature": sig,
            })
            if len(refinements) >= max_refinements:
                return refinements
    return refinements


def generate_class_b_advisories(
    workload_profile: dict[str, Any],
    status_snapshot: dict[str, Any],
) -> list[dict[str, Any]]:
    """Detects Class B topology advisories (requires idle restart + explicit operator approval)."""
    advisories: list[dict[str, Any]] = []
    totals = workload_profile.get("totals") or {}
    overflows = int(totals.get("requests_context_overflow", 0))
    cur_ctx = int(status_snapshot.get("max_context", 32768))
    family = str(workload_profile.get("model_family", "generic"))
    if overflows >= 3:
        target_ctx = 131072 if family == "muse_glimmer" and cur_ctx < 131072 else min(131072, cur_ctx * 2)
        if target_ctx > cur_ctx:
            advisories.append({
                "signal_code": "context_overflow_pressure",
                "knob_class": "B_idle_restart",
                "requires_restart": True,
                "changes": {"max_context": target_ctx},
                "previous_values": {"max_context": cur_ctx},
                "rationale": (
                    f"Observed {overflows} context_length_exceeded rejections at max_context={cur_ctx}; "
                    f"recommend expanding to {target_ctx} (or switching to longctx profile) during an idle restart window."
                ),
            })
    return advisories


def evaluate_shadow_candidate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    objective: str = "balanced",
    min_improvement_pct: float = 5.0,
) -> dict[str, Any]:
    """Enforces hard safety/precision invariants + Pareto objective scoring on shadow bench reports."""
    reasons: list[str] = []

    if not candidate.get("pass", False):
        reasons.append("candidate shadow benchmark failed base pass check")

    b_canary = float((baseline.get("canary") or {}).get("pass_rate", 1.0))
    c_canary = float((candidate.get("canary") or {}).get("pass_rate", 0.0))
    if c_canary < b_canary:
        reasons.append(f"precision canary regressed: {c_canary:.3f} < {b_canary:.3f}")

    st = candidate.get("status_after") or {}
    if float(st.get("swap_delta_mib", 0.0)) > 0.0:
        reasons.append(f"non-zero swap_delta_mib: {st.get('swap_delta_mib')}")
    if int(st.get("restore_write_overlaps", 0)) > 0:
        reasons.append(f"non-zero restore_write_overlaps: {st.get('restore_write_overlaps')}")
    if int(st.get("disk_spill_errors", 0)) > 0:
        reasons.append(f"non-zero disk_spill_errors: {st.get('disk_spill_errors')}")
    if float(st.get("host_weight_shadow_mib", 0.0)) >= 64.0:
        reasons.append(f"host_weight_shadow_mib >= 64 MiB: {st.get('host_weight_shadow_mib')}")
    io_st = str(st.get("storage_io_status", "ok"))
    if io_st != "ok":
        reasons.append(f"storage_io_status degraded: {io_st}")

    bm = baseline.get("metrics") or {}
    cm = candidate.get("metrics") or {}
    b_stalls = int(bm.get("stalls_1s", 0))
    c_stalls = int(cm.get("stalls_1s", 0))
    if c_stalls > b_stalls:
        reasons.append(f"streaming stalls_1s regressed: {c_stalls} > {b_stalls}")

    b_tps = max(1e-6, float(bm.get("aggregate_tok_s", 0.0)))
    c_tps = max(1e-6, float(cm.get("aggregate_tok_s", 0.0)))
    b_ttft = max(1e-6, float(bm.get("ttft_p50_ms", 1.0)))
    c_ttft = max(1e-6, float(cm.get("ttft_p50_ms", 1.0)))
    b_gap = max(1e-6, float(bm.get("gap_p99_ms", 1.0)))
    c_gap = max(1e-6, float(cm.get("gap_p99_ms", 1.0)))

    tps_gain_pct = ((c_tps - b_tps) / b_tps) * 100.0
    ttft_gain_pct = ((b_ttft - c_ttft) / b_ttft) * 100.0
    gap_gain_pct = ((b_gap - c_gap) / b_gap) * 100.0

    # Secondary guardrail: do not allow severe degradation (>10%) on an unoptimized dimension
    if objective == "throughput":
        primary_gain = tps_gain_pct
        if ttft_gain_pct < -15.0:
            reasons.append(f"ttft_p50 regressed {abs(ttft_gain_pct):.1f}% while optimizing throughput")
    elif objective == "ttft":
        primary_gain = ttft_gain_pct
        if tps_gain_pct < -10.0:
            reasons.append(f"throughput regressed {abs(tps_gain_pct):.1f}% while optimizing ttft")
    elif objective == "itl_p95":
        primary_gain = gap_gain_pct
        if tps_gain_pct < -10.0:
            reasons.append(f"throughput regressed {abs(tps_gain_pct):.1f}% while optimizing gap_p99")
    else:
        # balanced: weighted composite of throughput, TTFT P50, and gap P99
        primary_gain = 0.45 * tps_gain_pct + 0.35 * ttft_gain_pct + 0.20 * gap_gain_pct
        if tps_gain_pct < -5.0:
            reasons.append(f"throughput regressed {abs(tps_gain_pct):.1f}% under balanced objective")
        if ttft_gain_pct < -10.0:
            reasons.append(f"ttft_p50 regressed {abs(ttft_gain_pct):.1f}% under balanced objective")

    improved = (not reasons) and (primary_gain >= min_improvement_pct)
    decision = "regression_blocked" if reasons else ("improved" if improved else "no_improvement")
    delta_summary = (
        f"TPS {tps_gain_pct:+.1f}% ({b_tps:.1f}->{c_tps:.1f}), "
        f"TTFT P50 {-ttft_gain_pct:+.1f}% ({b_ttft:.1f}->{c_ttft:.1f} ms), "
        f"Gap P99 {-gap_gain_pct:+.1f}% ({b_gap:.1f}->{c_gap:.1f} ms), "
        f"Canary {c_canary * 100:.0f}%, 0 Swap, 0 Overlaps"
    )
    return {
        "decision": decision,
        "improved": improved,
        "objective": objective,
        "primary_gain_pct": round(primary_gain, 2),
        "tps_gain_pct": round(tps_gain_pct, 2),
        "ttft_gain_pct": round(ttft_gain_pct, 2),
        "gap_gain_pct": round(gap_gain_pct, 2),
        "delta_summary": delta_summary,
        "regression_reasons": reasons,
    }
