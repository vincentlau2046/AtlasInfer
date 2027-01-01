"""Idle-window preemptible RSI state machine, approval workflow & 24h canary auto-rollback watchdog."""

from __future__ import annotations

import datetime as dt
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .credentials import DynamicEndpointCredentials, ResolvedEndpoint
from .nvme_calibrate import calibrate_nvme_knee
from .preempt import PreemptedError, PreemptionGuard, http_json, make_admin_headers
from .search import (
    diff_signature,
    evaluate_shadow_candidate,
    generate_class_a_candidates,
    generate_class_b_advisories,
    generate_coordinate_refinements,
)
from .shadow_bench import run_shadow_benchmark
from .storage import RsiStateStore, utc_now_iso, validate_policy_patch


def _in_idle_window(start_hhmm: str, end_hhmm: str, now: dt.datetime | None = None) -> bool:
    cur = now or dt.datetime.now()
    cur_min = cur.hour * 60 + cur.minute
    sh, sm = map(int, start_hhmm.split(":"))
    eh, em = map(int, end_hhmm.split(":"))
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if start_min == end_min:
        return True
    if start_min < end_min:
        return start_min <= cur_min < end_min
    return cur_min >= start_min or cur_min < end_min


class RsiOrchestrator:
    """Coordinates idle self-optimization trials, approval lifecycle, and 24h canary watchdog."""

    def __init__(
        self,
        data_url: str,
        admin_url: str,
        state_dir: Path,
        admin_token: str = "",
        cache_dir: Path | None = None,
        benchmark_fn: Callable[..., dict[str, Any]] | None = None,
        credentials: DynamicEndpointCredentials | None = None,
    ) -> None:
        self.credentials = credentials or DynamicEndpointCredentials(
            data_url=data_url,
            admin_url=admin_url,
            admin_token=admin_token,
        )
        ep = self.credentials.resolve()
        self.data_url = ep.data_url
        self.admin_url = ep.admin_url
        self.admin_token = ep.admin_token
        self.store = RsiStateStore(state_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(state_dir).parent
        self._benchmark_fn = benchmark_fn or run_shadow_benchmark

        self._op_lock = threading.RLock()
        self._cycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state = "IDLE_WAIT"
        self._last_cycle: dict[str, Any] = self.store.load_runtime_state().get("last_cycle", {})
        self._last_cycle_ts: float = float(self.store.load_runtime_state().get("last_cycle_ts", 0.0))
        self._last_reconcile: dict[str, Any] = {}

    def _refresh_endpoint(self) -> ResolvedEndpoint:
        ep = self.credentials.resolve()
        self.data_url = ep.data_url
        self.admin_url = ep.admin_url
        self.admin_token = ep.admin_token
        return ep

    def current_admin_token(self) -> str:
        return self._refresh_endpoint().admin_token

    def _set_state(self, new_state: str) -> None:
        with self._state_lock:
            self._state = new_state

    def _get_state(self) -> str:
        with self._state_lock:
            return self._state

    def _engine_get(self, path: str, timeout: float = 5.0) -> dict[str, Any]:
        ep = self._refresh_endpoint()
        code, body = http_json("GET", f"{ep.admin_url}{path}", timeout=timeout)
        if code != 200 or not isinstance(body, dict):
            raise RuntimeError(f"Engine GET {path} failed (HTTP {code}): {body}")
        return body

    def _engine_patch_knobs(self, changes: dict[str, Any]) -> dict[str, Any]:
        ep = self._refresh_endpoint()
        headers = make_admin_headers(ep.admin_token, include_json=True)
        code, body = http_json(
            "PATCH",
            f"{ep.admin_url}/admin/runtime-knobs",
            payload={"changes": changes},
            headers=headers,
            timeout=5.0,
        )
        if code != 200 or not isinstance(body, dict):
            raise RuntimeError(f"Engine PATCH /admin/runtime-knobs failed (HTTP {code}): {body}")
        return body

    def _engine_reset_knobs(self) -> dict[str, Any]:
        ep = self._refresh_endpoint()
        headers = make_admin_headers(ep.admin_token, include_json=True)
        code, body = http_json(
            "POST",
            f"{ep.admin_url}/admin/runtime-knobs/reset",
            payload={},
            headers=headers,
            timeout=5.0,
        )
        if code != 200 or not isinstance(body, dict):
            raise RuntimeError(f"Engine POST /admin/runtime-knobs/reset failed (HTTP {code}): {body}")
        return body

    def get_policy(self) -> dict[str, Any]:
        return self.store.load_policy()

    def update_policy(self, patch: dict[str, Any], actor: str = "operator") -> dict[str, Any]:
        cur = self.store.load_policy()
        updated = validate_policy_patch(cur, patch)
        saved = self.store.save_policy(updated)
        self.store.append_ledger({
            "event": "policy_updated",
            "actor": actor,
            "patch": patch,
            "autonomy_mode": saved["autonomy_mode"],
        })
        return saved

    def list_proposals(self, status_filter: str | None = None) -> list[dict[str, Any]]:
        self.store.expire_stale_proposals()
        items = self.store.load_proposals()
        if status_filter:
            items = [p for p in items if p.get("status") == status_filter]
        return list(reversed(items))

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        self.store.expire_stale_proposals()
        return self.store.get_proposal(proposal_id)

    def _active_canary_proposal(self) -> dict[str, Any] | None:
        for p in self.store.load_proposals():
            if p.get("status") == "applied_canary":
                return p
        return None

    def get_status(self) -> dict[str, Any]:
        self.store.expire_stale_proposals()
        policy = self.store.load_policy()
        proposals = self.store.load_proposals()
        pending_count = sum(1 for p in proposals if p.get("status") == "pending")
        canary_prop = self._active_canary_proposal()

        engine_status: dict[str, Any] = {}
        knobs: dict[str, Any] = {}
        try:
            engine_status = self._engine_get("/v1/status", timeout=3.0)
            knobs = self._engine_get("/admin/runtime-knobs", timeout=3.0)
        except Exception:
            pass

        cur_state = self._get_state()
        if cur_state == "IDLE_WAIT" and canary_prop is not None:
            display_state = "CANARY_WATCH"
        else:
            display_state = cur_state

        ep = self._refresh_endpoint()
        committed = self.store.load_committed_knobs()
        return {
            "schema_version": 1,
            "attached": True,
            "state": display_state,
            "autonomy_mode": policy["autonomy_mode"],
            "endpoint_source": ep.source,
            "managed_deployment_id": ep.deployment_id,
            "managed_generation": ep.generation,
            "model_id": engine_status.get("model_id", ""),
            "active_profile": engine_status.get("active_profile", ""),
            "engine_state": engine_status.get("state", "UNKNOWN"),
            "idle_seconds": engine_status.get("idle_seconds", 0.0),
            "foreground_active_requests": engine_status.get("foreground_active_requests", 0),
            "foreground_request_seq": engine_status.get("foreground_request_seq", 0),
            "runtime_knobs_generation": knobs.get("generation", engine_status.get("runtime_knobs_generation", 0)),
            "runtime_knobs_overridden": knobs.get("overridden_keys", []),
            "committed_knobs_count": len(committed.get("knobs") or {}),
            "committed_knobs_model_id": committed.get("model_id", ""),
            "last_reconcile": self._last_reconcile,
            "pending_proposals": pending_count,
            "active_canary_proposal_id": canary_prop["id"] if canary_prop else None,
            "idle_window": {
                "start": policy["idle_window_start"],
                "end": policy["idle_window_end"],
                "in_window_now": _in_idle_window(policy["idle_window_start"], policy["idle_window_end"]),
                "idle_grace_minutes": policy["idle_grace_minutes"],
            },
            "nvme_calibration": self.store.load_nvme_calibration(),
            "last_cycle": self._last_cycle,
        }

    def reconcile_committed_knobs(self) -> dict[str, Any]:
        """Re-applies persisted approved Class A knobs after an engine/container restart."""
        with self._op_lock:
            committed = self.store.load_committed_knobs()
            desired = dict(committed.get("knobs") or {})
            if not desired:
                res = {"ok": True, "action": "noop", "reason": "no_committed_knobs"}
                self._last_reconcile = res
                return res
            try:
                status = self._engine_get("/v1/status", timeout=3.0)
                knobs_snap = self._engine_get("/admin/runtime-knobs", timeout=3.0)
            except Exception as exc:
                res = {"ok": False, "action": "engine_unreachable", "error": str(exc)}
                self._last_reconcile = res
                return res

            live_model = str(status.get("model_id") or "")
            expected_model = str(committed.get("model_id") or "")
            if expected_model and live_model and live_model != expected_model:
                res = {
                    "ok": True,
                    "action": "skipped_model_mismatch",
                    "expected_model_id": expected_model,
                    "live_model_id": live_model,
                }
                self._last_reconcile = res
                return res

            live_current = knobs_snap.get("current") or {}
            live_bounds = knobs_snap.get("bounds") or {}
            drift: dict[str, Any] = {}
            skipped: dict[str, str] = {}
            for k, v in desired.items():
                spec = live_bounds.get(k)
                if not isinstance(spec, dict):
                    skipped[k] = "unknown_knob"
                    continue
                if spec.get("type") == "bool" and spec.get("available") is False:
                    skipped[k] = "unavailable"
                    continue
                if spec.get("type") == "int":
                    if int(v) < int(spec.get("min", 0)) or int(v) > int(spec.get("max", 0)):
                        skipped[k] = "out_of_bounds"
                        continue
                elif spec.get("type") == "number":
                    if float(v) < float(spec.get("min", 0.0)) or float(v) > float(spec.get("max", 0.0)):
                        skipped[k] = "out_of_bounds"
                        continue
                if live_current.get(k) != v:
                    drift[k] = v

            if not drift:
                res = {
                    "ok": True,
                    "action": "in_sync",
                    "model_id": live_model,
                    "skipped": skipped,
                }
                self._last_reconcile = res
                return res

            patched = self._engine_patch_knobs(drift)
            res = {
                "ok": True,
                "action": "reapplied",
                "model_id": live_model,
                "applied": drift,
                "skipped": skipped,
                "knobs_generation": patched.get("generation"),
                "reconciled_at_utc": utc_now_iso(),
            }
            self._last_reconcile = res
            self.store.append_ledger({
                "event": "committed_knobs_reconciled",
                "model_id": live_model,
                "applied": drift,
                "skipped": skipped,
                "knobs_generation": patched.get("generation"),
            })
            return res

    def _create_proposal(
        self,
        *,
        model_id: str,
        model_family: str,
        knob_class: str,
        requires_restart: bool,
        changes: dict[str, Any],
        previous_values: dict[str, Any],
        workload_profile: dict[str, Any],
        evidence: dict[str, Any],
        safety_invariants: dict[str, Any],
        rationale: str,
        ttl_hours: int,
    ) -> dict[str, Any]:
        now = dt.datetime.now(dt.timezone.utc)
        pid = f"rsi-prop-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        diff_map = {
            k: {"from": previous_values.get(k), "to": v}
            for k, v in changes.items()
        }
        totals = workload_profile.get("totals") or {}
        conc = (workload_profile.get("distributions") or {}).get("concurrency") or {}
        c_sum = sum(int(conc.get(k, 0)) for k in ("c1", "c2_3", "c4_6", "c7_plus"))
        proposal = {
            "id": pid,
            "status": "pending",
            "model_id": model_id,
            "model_family": model_family,
            "knob_class": knob_class,
            "requires_restart": requires_restart,
            "created_at_utc": now.isoformat(),
            "expires_at_utc": (now + dt.timedelta(hours=max(1, ttl_hours))).isoformat(),
            "signature": diff_signature(changes),
            "changes": dict(changes),
            "previous_values": dict(previous_values),
            "diff": diff_map,
            "workload_basis": {
                "requests_observed": int(totals.get("requests_total", 0)),
                "requests_ok": int(totals.get("requests_ok", 0)),
                "prefix_reuse_rate": round(float(totals.get("prefix_reuse_rate", 0.0)), 4),
                "c1_share": round(int(conc.get("c1", 0)) / c_sum, 3) if c_sum else 0.0,
                "signals": [s.get("code") for s in (workload_profile.get("signals") or [])],
            },
            "evidence": evidence,
            "safety_invariants": safety_invariants,
            "rationale": rationale,
            "approval": None,
            "canary": None,
        }
        self.store.upsert_proposal(proposal)
        self.store.append_ledger({
            "event": "proposal_created",
            "proposal_id": pid,
            "knob_class": knob_class,
            "changes": changes,
            "delta_summary": evidence.get("delta_summary", ""),
        })
        return proposal

    def approve_proposal(
        self,
        proposal_id: str,
        apply_timing: str = "immediate",
        approved_by: str = "operator",
        comment: str = "",
    ) -> dict[str, Any]:
        if apply_timing not in ("immediate", "next_idle_window"):
            raise ValueError("apply_timing must be 'immediate' or 'next_idle_window'")
        with self._op_lock:
            prop = self.store.get_proposal(proposal_id)
            if prop is None:
                raise KeyError(f"proposal not found: {proposal_id}")
            if prop.get("status") != "pending":
                raise ValueError(f"proposal {proposal_id} cannot be approved from status={prop.get('status')!r}")

            policy = self.store.load_policy()
            prop["approval"] = {
                "approved_by": approved_by,
                "approved_at_utc": utc_now_iso(),
                "apply_timing": apply_timing,
                "comment": comment,
            }

            if prop.get("knob_class") == "A_hot_reload" and apply_timing == "immediate":
                # Snapshot current values & live baseline counters for 24h canary rollback
                knobs_now = self._engine_get("/admin/runtime-knobs")
                cur_vals = knobs_now.get("current") or {}
                prev_vals = {k: cur_vals.get(k) for k in prop["changes"]}
                prop["previous_values"] = prev_vals
                status_before = self._engine_get("/v1/status")
                profile_before = self._engine_get("/v1/rsi/workload-profile")

                patched = self._engine_patch_knobs(prop["changes"])
                now_ts = time.time()
                watch_h = int(policy.get("canary_watch_hours", 24))
                prop["status"] = "applied_canary" if watch_h > 0 else "committed"
                prop["applied_at_utc"] = utc_now_iso()
                prop["applied_knobs_generation"] = patched.get("generation")
                prop["canary"] = {
                    "started_unix_s": now_ts,
                    "watch_hours": watch_h,
                    "expires_unix_s": now_ts + watch_h * 3600.0,
                    "baseline_status": {
                        "disk_spill_errors": int(status_before.get("disk_spill_errors", 0)),
                        "restore_write_overlaps": int(status_before.get("restore_write_overlaps", 0)),
                        "swap_delta_mib": float(status_before.get("swap_delta_mib", 0.0)),
                    },
                    "baseline_profile_totals": dict(profile_before.get("totals") or {}),
                    "baseline_ttft_hist": dict(
                        (profile_before.get("distributions") or {}).get("ttft_ms") or {}
                    ),
                    "checks_passed": 0,
                    "last_checked_utc": utc_now_iso(),
                    "rollback_reason": None,
                }
                self.store.upsert_proposal(prop)
                self.store.update_committed_knobs(
                    model_id=str(prop.get("model_id") or status_before.get("model_id") or ""),
                    changes=prop["changes"],
                    proposal_id=proposal_id,
                    build_version=str(status_before.get("build_version") or ""),
                )
                self.store.ledger.save_best_config({**self.store.ledger.load_best_config(), **prop["changes"]})
                self.store.append_ledger({
                    "event": "proposal_applied_canary",
                    "proposal_id": proposal_id,
                    "approved_by": approved_by,
                    "changes": prop["changes"],
                    "previous_values": prev_vals,
                    "knobs_generation": patched.get("generation"),
                })
                return prop

            # Scheduled for next idle window (or Class B restart advisory)
            prop["status"] = "approved_scheduled"
            self.store.upsert_proposal(prop)
            self.store.append_ledger({
                "event": "proposal_approved_scheduled",
                "proposal_id": proposal_id,
                "approved_by": approved_by,
                "knob_class": prop.get("knob_class"),
                "apply_timing": apply_timing,
            })
            return prop

    def reject_proposal(
        self,
        proposal_id: str,
        rejected_by: str = "operator",
        comment: str = "",
    ) -> dict[str, Any]:
        with self._op_lock:
            prop = self.store.get_proposal(proposal_id)
            if prop is None:
                raise KeyError(f"proposal not found: {proposal_id}")
            if prop.get("status") not in ("pending", "approved_scheduled"):
                raise ValueError(f"proposal {proposal_id} cannot be rejected from status={prop.get('status')!r}")
            policy = self.store.load_policy()
            prop["status"] = "rejected"
            prop["rejection"] = {
                "rejected_by": rejected_by,
                "rejected_at_utc": utc_now_iso(),
                "comment": comment,
            }
            self.store.upsert_proposal(prop)
            sig = prop.get("signature") or diff_signature(prop.get("changes") or {})
            self.store.record_rejected_signature(sig, int(policy.get("reject_cooldown_days", 14)))
            self.store.append_ledger({
                "event": "proposal_rejected",
                "proposal_id": proposal_id,
                "rejected_by": rejected_by,
                "signature": sig,
                "comment": comment,
            })
            return prop

    def rollback_proposal(
        self,
        proposal_id: str,
        reason: str = "manual_rollback",
        actor: str = "operator",
        auto: bool = False,
    ) -> dict[str, Any]:
        with self._op_lock:
            prop = self.store.get_proposal(proposal_id)
            if prop is None:
                raise KeyError(f"proposal not found: {proposal_id}")
            if prop.get("status") not in ("applied_canary", "committed", "approved_scheduled"):
                raise ValueError(f"proposal {proposal_id} cannot be rolled back from status={prop.get('status')!r}")

            restored_gen: int | None = None
            if prop.get("knob_class") == "A_hot_reload" and prop.get("status") in ("applied_canary", "committed"):
                prev_vals = prop.get("previous_values") or {}
                if prev_vals:
                    res = self._engine_patch_knobs(prev_vals)
                else:
                    res = self._engine_reset_knobs()
                restored_gen = res.get("generation")

            prop["status"] = "rolled_back"
            prop["rolled_back_at_utc"] = utc_now_iso()
            prop["rollback"] = {
                "actor": actor,
                "auto": auto,
                "reason": reason,
                "restored_values": prop.get("previous_values") or {},
                "restored_knobs_generation": restored_gen,
            }
            if isinstance(prop.get("canary"), dict):
                prop["canary"]["rollback_reason"] = reason
            self.store.upsert_proposal(prop)
            if prop.get("knob_class") == "A_hot_reload":
                self.store.revert_committed_knobs(
                    proposal_id=proposal_id,
                    keys=list((prop.get("changes") or {}).keys()),
                    previous_values=prop.get("previous_values") or {},
                )
            self.store.append_ledger({
                "event": "canary_auto_rollback" if auto else "proposal_rolled_back",
                "proposal_id": proposal_id,
                "actor": actor,
                "reason": reason,
                "restored_values": prop.get("previous_values") or {},
                "restored_knobs_generation": restored_gen,
            })
            return prop

    def check_canary_health(
        self,
        injected_status: dict[str, Any] | None = None,
        injected_profile: dict[str, Any] | None = None,
        now_unix: float | None = None,
    ) -> dict[str, Any]:
        """24h canary auto-rollback watchdog: inspects live telemetry and rolls back on degradation."""
        prop = self._active_canary_proposal()
        if prop is None:
            return {"active": False, "action": "none"}

        canary = prop.get("canary") or {}
        now_ts = time.time() if now_unix is None else now_unix
        status_now = injected_status if injected_status is not None else self._engine_get("/v1/status")
        profile_now = (
            injected_profile if injected_profile is not None else self._engine_get("/v1/rsi/workload-profile")
        )

        reasons: list[str] = []
        base_st = canary.get("baseline_status") or {}

        io_st = str(status_now.get("storage_io_status", "ok"))
        if io_st != "ok":
            reasons.append(f"storage_io_status degraded to {io_st}")
        if float(status_now.get("swap_delta_mib", 0.0)) > float(base_st.get("swap_delta_mib", 0.0)):
            reasons.append(f"swap_delta_mib increased to {status_now.get('swap_delta_mib')}")
        if int(status_now.get("restore_write_overlaps", 0)) > int(base_st.get("restore_write_overlaps", 0)):
            reasons.append(f"restore_write_overlaps increased to {status_now.get('restore_write_overlaps')}")
        if int(status_now.get("disk_spill_errors", 0)) > int(base_st.get("disk_spill_errors", 0)):
            reasons.append(f"disk_spill_errors increased to {status_now.get('disk_spill_errors')}")

        # Failure-rate spike check over new foreground requests since canary activation
        base_tot = canary.get("baseline_profile_totals") or {}
        cur_tot = profile_now.get("totals") or {}
        d_req = max(0, int(cur_tot.get("requests_total", 0)) - int(base_tot.get("requests_total", 0)))
        d_fail = max(0, int(cur_tot.get("requests_failed", 0)) - int(base_tot.get("requests_failed", 0)))
        if d_req >= 5 and (d_fail / d_req) > 0.05:
            reasons.append(f"foreground failure rate spiked: {d_fail}/{d_req} ({100.0 * d_fail / d_req:.1f}%)")

        # Severe TTFT tail degradation check (>3000ms bucket share jump >= 25 pp over >= 10 requests)
        base_ttft = canary.get("baseline_ttft_hist") or {}
        cur_ttft = (profile_now.get("distributions") or {}).get("ttft_ms") or {}
        d_ttft_total = sum(
            max(0, int(cur_ttft.get(k, 0)) - int(base_ttft.get(k, 0)))
            for k in ("le_100", "100_300", "300_1000", "1000_3000", "3000_10000", "gt_10000")
        )
        d_ttft_slow = sum(
            max(0, int(cur_ttft.get(k, 0)) - int(base_ttft.get(k, 0)))
            for k in ("3000_10000", "gt_10000")
        )
        base_ttft_total = sum(int(base_ttft.get(k, 0)) for k in ("le_100", "100_300", "300_1000", "1000_3000", "3000_10000", "gt_10000"))
        base_slow_share = (
            (int(base_ttft.get("3000_10000", 0)) + int(base_ttft.get("gt_10000", 0))) / base_ttft_total
            if base_ttft_total > 0
            else 0.0
        )
        if d_ttft_total >= 10:
            cur_slow_share = d_ttft_slow / d_ttft_total
            if cur_slow_share >= max(0.35, base_slow_share + 0.25):
                reasons.append(
                    f"TTFT >3s tail share surged to {cur_slow_share * 100:.1f}% (baseline {base_slow_share * 100:.1f}%)"
                )

        if reasons:
            reason_str = "; ".join(reasons)
            rolled = self.rollback_proposal(prop["id"], reason=reason_str, actor="canary_watchdog", auto=True)
            return {"active": True, "action": "rolled_back", "proposal_id": rolled["id"], "reasons": reasons}

        if now_ts >= float(canary.get("expires_unix_s", 0.0)):
            with self._op_lock:
                prop["status"] = "committed"
                prop["committed_at_utc"] = utc_now_iso()
                canary["last_checked_utc"] = utc_now_iso()
                canary["checks_passed"] = int(canary.get("checks_passed", 0)) + 1
                prop["canary"] = canary
                self.store.upsert_proposal(prop)
                self.store.append_ledger({
                    "event": "proposal_committed",
                    "proposal_id": prop["id"],
                    "checks_passed": canary["checks_passed"],
                })
            return {"active": False, "action": "committed", "proposal_id": prop["id"]}

        with self._op_lock:
            canary["last_checked_utc"] = utc_now_iso()
            canary["checks_passed"] = int(canary.get("checks_passed", 0)) + 1
            prop["canary"] = canary
            self.store.upsert_proposal(prop)
        return {"active": True, "action": "healthy", "proposal_id": prop["id"], "checks_passed": canary["checks_passed"]}

    def run_nvme_calibration(
        self,
        probe_mib_per_tier: int = 64,
        tiers_mib_s: tuple[int, ...] = (64, 128, 256, 512),
    ) -> dict[str, Any]:
        if not self._cycle_lock.acquire(blocking=False):
            raise RuntimeError("another RSI operation is already running")
        try:
            ep = self._refresh_endpoint()
            self._set_state("NVME_CALIBRATE")
            with PreemptionGuard(
                admin_url=ep.admin_url,
                data_url=ep.data_url,
                admin_token=ep.admin_token,
            ) as guard:
                report = calibrate_nvme_knee(
                    cache_dir=self.cache_dir,
                    tiers_mib_s=tiers_mib_s,
                    probe_mib_per_tier=probe_mib_per_tier,
                    preempt_guard=guard,
                )
            self.store.save_nvme_calibration(report)
            self.store.append_ledger({
                "event": "nvme_calibrated",
                "recommended_knobs": report["recommended_knobs"],
                "duration_s": report["duration_s"],
                "direct_io_used": report["direct_io_used"],
            })
            return report
        except PreemptedError as exc:
            self._set_state("PREEMPTED")
            self.store.append_ledger({"event": "nvme_calibration_preempted", "reason": exc.reason})
            return {"preempted": True, "reason": exc.reason}
        finally:
            self._set_state("IDLE_WAIT")
            self._cycle_lock.release()

    def run_cycle(
        self,
        *,
        manual: bool = False,
        dry_run: bool = False,
        force_candidates: list[dict[str, Any]] | None = None,
        override_concurrency: int | None = None,
        override_turns: int | None = None,
        include_canary: bool = True,
        min_improvement_pct: float | None = None,
    ) -> dict[str, Any]:
        """Executes one preemptible idle self-optimization cycle and optionally creates a Proposal."""
        if not self._cycle_lock.acquire(blocking=False):
            return {"ok": False, "outcome": "busy", "error": "an RSI cycle is already in progress"}

        t_cycle0 = time.monotonic()
        policy = self.store.load_policy()
        if not manual and policy["autonomy_mode"] == "off":
            self._cycle_lock.release()
            return {"ok": True, "outcome": "skipped_off"}

        try:
            self._set_state("PRECHECK")
            status = self._engine_get("/v1/status")
            profile = self._engine_get("/v1/rsi/workload-profile")
            knobs_snap = self._engine_get("/admin/runtime-knobs")

            if int(status.get("foreground_active_requests", 0)) > 0:
                self._set_state("PREEMPTED")
                res = {"ok": True, "outcome": "preempted_before_start", "foreground_active_requests": status.get("foreground_active_requests")}
                self._record_cycle(res)
                return res

            if not manual:
                idle_s = float(status.get("idle_seconds", 0.0))
                req_obs = int((profile.get("totals") or {}).get("requests_total", 0))
                if idle_s < float(policy["idle_grace_minutes"]) * 60.0:
                    return {"ok": True, "outcome": "skipped_not_idle_enough", "idle_seconds": idle_s}
                if req_obs < int(policy["min_requests_observed"]):
                    return {"ok": True, "outcome": "skipped_insufficient_samples", "requests_observed": req_obs}

            model_id = str(status.get("model_id") or profile.get("model_id") or "unknown")
            model_family = str(profile.get("model_family") or "generic")
            baseline_knobs = dict(knobs_snap.get("current") or {})
            nvme_cal = self.store.load_nvme_calibration()
            rejected_sigs = self.store.load_rejected_signatures()

            candidates = (
                [
                    {
                        "signal_code": c.get("signal_code", "manual_candidate"),
                        "rationale": c.get("rationale", "Explicit candidate evaluation"),
                        "changes": dict(c.get("changes") or {}),
                        "signature": diff_signature(c.get("changes") or {}),
                    }
                    for c in force_candidates
                    if c.get("changes")
                ]
                if force_candidates is not None
                else generate_class_a_candidates(
                    profile,
                    knobs_snap,
                    policy,
                    nvme_calibration=nvme_cal,
                    rejected_signatures=rejected_sigs,
                    force_explore=manual,
                )
            )
            class_b_advisories = generate_class_b_advisories(profile, status)

            if dry_run or policy["autonomy_mode"] == "observe_only":
                res = {
                    "ok": True,
                    "outcome": "dry_run_observed",
                    "model_id": model_id,
                    "model_family": model_family,
                    "signals": profile.get("signals", []),
                    "planned_class_a_candidates": candidates,
                    "planned_class_b_advisories": class_b_advisories,
                    "duration_s": round(time.monotonic() - t_cycle0, 2),
                }
                self._record_cycle(res)
                return res

            # Create Class B advisory proposals directly (never auto-restarted!)
            created_advisories: list[str] = []
            existing_pending_sigs = {
                p.get("signature") for p in self.store.load_proposals() if p.get("status") == "pending"
            }
            for adv in class_b_advisories:
                sig = diff_signature(adv["changes"])
                if sig in existing_pending_sigs or sig in rejected_sigs:
                    continue
                p_b = self._create_proposal(
                    model_id=model_id,
                    model_family=model_family,
                    knob_class="B_idle_restart",
                    requires_restart=True,
                    changes=adv["changes"],
                    previous_values=adv["previous_values"],
                    workload_profile=profile,
                    evidence={"objective": policy["objective"], "delta_summary": "Advisory from live workload signals (requires idle restart)"},
                    safety_invariants={"swap_delta_mib": float(status.get("swap_delta_mib", 0.0)), "storage_io_status": str(status.get("storage_io_status", "ok"))},
                    rationale=adv["rationale"],
                    ttl_hours=int(policy["proposal_ttl_hours"]),
                )
                created_advisories.append(p_b["id"])

            if not candidates:
                res = {
                    "ok": True,
                    "outcome": "no_candidates",
                    "created_advisories": created_advisories,
                    "duration_s": round(time.monotonic() - t_cycle0, 2),
                }
                self._record_cycle(res)
                return res

            self.store.append_ledger({
                "event": "cycle_started",
                "manual": manual,
                "model_id": model_id,
                "candidate_count": len(candidates),
            })

            trials: list[dict[str, Any]] = []
            best_trial: dict[str, Any] | None = None
            min_gain = float(policy["min_improvement_pct"] if min_improvement_pct is None else min_improvement_pct)
            deadline = t_cycle0 + float(policy["max_trial_seconds"])

            ep = self._refresh_endpoint()
            with PreemptionGuard(
                admin_url=ep.admin_url,
                data_url=ep.data_url,
                admin_token=ep.admin_token,
                baseline_knobs=baseline_knobs,
            ) as guard:
                guard.check_or_raise()

                self._set_state("BASELINE_MEASURE")
                baseline_rep = self._benchmark_fn(
                    data_url=ep.data_url,
                    admin_url=ep.admin_url,
                    model_id=model_id,
                    workload_profile=profile,
                    admin_token=ep.admin_token,
                    preempt_guard=guard,
                    include_canary=include_canary,
                    override_concurrency=override_concurrency,
                    override_turns=override_turns,
                )
                guard.check_or_raise()

                tried_sigs: set[str] = set()

                def _evaluate_candidate_list(cand_list: list[dict[str, Any]], stage: int) -> None:
                    nonlocal best_trial
                    for cand in cand_list:
                        if time.monotonic() >= deadline:
                            break
                        guard.check_or_raise()
                        self._set_state("CANDIDATE_TRIAL")
                        changes = cand["changes"]
                        sig = cand.get("signature") or diff_signature(changes)
                        tried_sigs.add(sig)
                        prev_subset = {k: baseline_knobs.get(k) for k in changes}
                        try:
                            self._engine_patch_knobs(changes)
                            guard.mark_knobs_dirty(True)
                            cand_rep = self._benchmark_fn(
                                data_url=ep.data_url,
                                admin_url=ep.admin_url,
                                model_id=model_id,
                                workload_profile=profile,
                                admin_token=ep.admin_token,
                                preempt_guard=guard,
                                include_canary=include_canary,
                                override_concurrency=override_concurrency,
                                override_turns=override_turns,
                            )
                        finally:
                            # Always restore baseline immediately after each candidate trial
                            if not guard.is_preempted():
                                try:
                                    self._engine_patch_knobs(prev_subset)
                                    guard.mark_knobs_dirty(False)
                                except Exception:
                                    pass

                        guard.check_or_raise()
                        self._set_state("VERIFY_GATE")
                        verdict = evaluate_shadow_candidate(
                            baseline_rep,
                            cand_rep,
                            objective=policy["objective"],
                            min_improvement_pct=min_gain,
                        )
                        trial_rec = {
                            "stage": stage,
                            "candidate": cand,
                            "previous_values": prev_subset,
                            "report": cand_rep,
                            "verdict": verdict,
                        }
                        trials.append(trial_rec)
                        if verdict["improved"]:
                            if best_trial is None or verdict["primary_gain_pct"] > best_trial["verdict"]["primary_gain_pct"]:
                                best_trial = trial_rec

                # Stage 1: causal-rule / explicit candidates
                _evaluate_candidate_list(candidates, stage=1)

                # Stage 2: local coordinate refinement around the winning numeric axis
                if (
                    best_trial is not None
                    and force_candidates is None
                    and bool(policy.get("enable_coordinate_refinement", True))
                    and time.monotonic() < deadline
                ):
                    refinements = generate_coordinate_refinements(
                        best_trial["candidate"]["changes"],
                        baseline_knobs,
                        knobs_snap,
                        policy,
                        rejected_signatures=rejected_sigs,
                        tried_signatures=tried_sigs,
                        max_refinements=2,
                    )
                    if refinements:
                        _evaluate_candidate_list(refinements, stage=2)

            if best_trial is not None:
                self._set_state("PROPOSAL_PENDING")
                cand_obj = best_trial["candidate"]
                verdict = best_trial["verdict"]
                cand_rep = best_trial["report"]
                prop = self._create_proposal(
                    model_id=model_id,
                    model_family=model_family,
                    knob_class="A_hot_reload",
                    requires_restart=False,
                    changes=cand_obj["changes"],
                    previous_values=best_trial["previous_values"],
                    workload_profile=profile,
                    evidence={
                        "objective": policy["objective"],
                        "baseline": {
                            **baseline_rep["metrics"],
                            "canary_pass_rate": baseline_rep["canary"]["pass_rate"],
                        },
                        "candidate": {
                            **cand_rep["metrics"],
                            "canary_pass_rate": cand_rep["canary"]["pass_rate"],
                        },
                        "primary_gain_pct": verdict["primary_gain_pct"],
                        "delta_summary": verdict["delta_summary"],
                    },
                    safety_invariants={
                        **cand_rep["status_after"],
                        "precision_canary_pass": cand_rep["canary"]["pass_rate"] >= baseline_rep["canary"]["pass_rate"],
                    },
                    rationale=cand_obj["rationale"],
                    ttl_hours=int(policy["proposal_ttl_hours"]),
                )
                res = {
                    "ok": True,
                    "outcome": "proposal_created",
                    "proposal_id": prop["id"],
                    "proposal": prop,
                    "trials_evaluated": len(trials),
                    "created_advisories": created_advisories,
                    "duration_s": round(time.monotonic() - t_cycle0, 2),
                }
                if policy["autonomy_mode"] == "auto_hot_only":
                    applied = self.approve_proposal(
                        prop["id"],
                        apply_timing="immediate",
                        approved_by="auto_hot_only",
                        comment="Auto-applied Class A hot knob under auto_hot_only policy",
                    )
                    res["outcome"] = "auto_applied_canary"
                    res["proposal"] = applied
                self._record_cycle(res)
                return res

            self.store.append_ledger({
                "event": "cycle_no_improvement",
                "model_id": model_id,
                "trials_evaluated": len(trials),
            })
            res = {
                "ok": True,
                "outcome": "no_improvement",
                "trials_evaluated": len(trials),
                "trial_summaries": [
                    {
                        "changes": t["candidate"]["changes"],
                        "decision": t["verdict"]["decision"],
                        "delta_summary": t["verdict"]["delta_summary"],
                        "regression_reasons": t["verdict"]["regression_reasons"],
                    }
                    for t in trials
                ],
                "created_advisories": created_advisories,
                "duration_s": round(time.monotonic() - t_cycle0, 2),
            }
            self._record_cycle(res)
            return res

        except PreemptedError as exc:
            self._set_state("PREEMPTED")
            self.store.append_ledger({
                "event": "cycle_preempted",
                "reason": exc.reason,
                "restore_ms": exc.restore_ms,
            })
            res = {
                "ok": True,
                "outcome": "preempted",
                "reason": exc.reason,
                "restore_ms": exc.restore_ms,
                "duration_s": round(time.monotonic() - t_cycle0, 2),
            }
            self._record_cycle(res)
            return res
        finally:
            self._set_state("IDLE_WAIT")
            self._cycle_lock.release()

    def _record_cycle(self, result: dict[str, Any]) -> None:
        compact = {
            "timestamp_utc": utc_now_iso(),
            "outcome": result.get("outcome"),
            "proposal_id": result.get("proposal_id"),
            "trials_evaluated": result.get("trials_evaluated", 0),
            "duration_s": result.get("duration_s", 0.0),
            "reason": result.get("reason"),
        }
        self._last_cycle = compact
        self._last_cycle_ts = time.time()
        self.store.save_runtime_state({
            "last_cycle": compact,
            "last_cycle_ts": self._last_cycle_ts,
        })

    def scheduler_tick(self, now: dt.datetime | None = None) -> dict[str, Any]:
        """Periodic daemon tick: reconcile persisted knobs, expire stale proposals, run canary watchdog."""
        expired = self.store.expire_stale_proposals()
        reconcile_res = self.reconcile_committed_knobs()
        canary_res = self.check_canary_health()
        policy = self.store.load_policy()

        if policy["autonomy_mode"] == "off":
            return {"expired": expired, "reconcile": reconcile_res, "canary": canary_res, "cycle": "off"}

        # Apply any scheduled Class A proposals when idle window arrives
        if _in_idle_window(policy["idle_window_start"], policy["idle_window_end"], now=now):
            for prop in self.store.load_proposals():
                if prop.get("status") == "approved_scheduled" and prop.get("knob_class") == "A_hot_reload":
                    try:
                        st = self._engine_get("/v1/status", timeout=3.0)
                        if int(st.get("foreground_active_requests", 0)) == 0:
                            # Promote scheduled proposal to immediate apply during idle window
                            with self._op_lock:
                                prop["status"] = "pending"
                                self.store.upsert_proposal(prop)
                            self.approve_proposal(
                                prop["id"],
                                apply_timing="immediate",
                                approved_by=(prop.get("approval") or {}).get("approved_by", "scheduler"),
                                comment="Applied scheduled Class A proposal inside idle window",
                            )
                    except Exception:
                        pass

        now_ts = time.time()
        cooldown_s = float(policy["cooldown_hours"]) * 3600.0
        if not _in_idle_window(policy["idle_window_start"], policy["idle_window_end"], now=now):
            return {"expired": expired, "canary": canary_res, "cycle": "outside_window"}
        if (now_ts - self._last_cycle_ts) < cooldown_s:
            return {"expired": expired, "canary": canary_res, "cycle": "cooldown"}

        try:
            st = self._engine_get("/v1/status", timeout=3.0)
            if float(st.get("idle_seconds", 0.0)) < float(policy["idle_grace_minutes"]) * 60.0:
                return {"expired": expired, "canary": canary_res, "cycle": "not_idle_enough"}
        except Exception:
            return {"expired": expired, "canary": canary_res, "cycle": "engine_unreachable"}

        cycle_res = self.run_cycle(manual=False)
        return {"expired": expired, "canary": canary_res, "cycle": cycle_res.get("outcome")}
