"""Durable atomic state store for AtlasInfer RSI Phase 2 (policy, proposals, ledger, calibration)."""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from .ledger import RsiLedger

VALID_AUTONOMY_MODES = ("off", "observe_only", "propose_and_approve", "auto_hot_only")
VALID_OBJECTIVES = ("balanced", "ttft", "itl_p95", "throughput")
ALL_CLASS_A_KNOBS = (
    "decode_rounds_per_prefill",
    "short_lead_threshold",
    "prefill_max_skip",
    "admission_batch",
    "think_stitch_enabled",
    "specstitch_min_tokens",
    "draft_tokens_cap",
    "tool_loop_guard",
    "disk_kv_write_mib_s",
    "ple_backoff_pause_ms",
    "disk_redundant_tail_gap",
)

DEFAULT_POLICY: dict[str, Any] = {
    "schema_version": 1,
    "autonomy_mode": "propose_and_approve",
    "idle_window_start": "02:00",
    "idle_window_end": "05:00",
    "idle_grace_minutes": 15,
    "cooldown_hours": 12,
    "min_requests_observed": 20,
    "objective": "balanced",
    "max_trial_seconds": 180,
    "max_candidates_per_cycle": 4,
    "min_improvement_pct": 5.0,
    "proposal_ttl_hours": 72,
    "canary_watch_hours": 24,
    "reject_cooldown_days": 14,
    "enable_coordinate_refinement": True,
    "allowed_class_a_knobs": list(ALL_CLASS_A_KNOBS),
}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _parse_hhmm(value: str, field: str) -> str:
    if not isinstance(value, str) or len(value) != 5 or value[2] != ":":
        raise ValueError(f"{field} must be HH:MM (24-hour clock)")
    hh_s, mm_s = value.split(":", 1)
    if not (hh_s.isdigit() and mm_s.isdigit()):
        raise ValueError(f"{field} must be HH:MM (24-hour clock)")
    hh, mm = int(hh_s), int(mm_s)
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"{field} out of range: {value}")
    return f"{hh:02d}:{mm:02d}"


def validate_policy_patch(current: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(patch, dict):
        raise ValueError("policy patch must be a JSON object")
    updated = dict(current)
    for k, v in patch.items():
        if k == "autonomy_mode":
            if v not in VALID_AUTONOMY_MODES:
                raise ValueError(f"autonomy_mode must be one of {VALID_AUTONOMY_MODES}")
            updated[k] = v
        elif k in ("idle_window_start", "idle_window_end"):
            updated[k] = _parse_hhmm(v, k)
        elif k == "objective":
            if v not in VALID_OBJECTIVES:
                raise ValueError(f"objective must be one of {VALID_OBJECTIVES}")
            updated[k] = v
        elif k in (
            "idle_grace_minutes",
            "cooldown_hours",
            "min_requests_observed",
            "max_trial_seconds",
            "max_candidates_per_cycle",
            "proposal_ttl_hours",
            "canary_watch_hours",
            "reject_cooldown_days",
        ):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{k} must be an integer")
            bounds = {
                "idle_grace_minutes": (0, 1440),
                "cooldown_hours": (0, 720),
                "min_requests_observed": (0, 100000),
                "max_trial_seconds": (10, 3600),
                "max_candidates_per_cycle": (1, 12),
                "proposal_ttl_hours": (1, 720),
                "canary_watch_hours": (0, 168),
                "reject_cooldown_days": (0, 365),
            }
            lo, hi = bounds[k]
            if not (lo <= v <= hi):
                raise ValueError(f"{k} must be in [{lo}, {hi}]")
            updated[k] = v
        elif k == "min_improvement_pct":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("min_improvement_pct must be a number")
            fv = float(v)
            if not (0.5 <= fv <= 50.0):
                raise ValueError("min_improvement_pct must be in [0.5, 50.0]")
            updated[k] = fv
        elif k == "enable_coordinate_refinement":
            if not isinstance(v, bool):
                raise ValueError("enable_coordinate_refinement must be a boolean")
            updated[k] = v
        elif k == "allowed_class_a_knobs":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError("allowed_class_a_knobs must be a list of strings")
            bad = [x for x in v if x not in ALL_CLASS_A_KNOBS]
            if bad:
                raise ValueError(f"disallowed or non-Class-A knobs: {bad}")
            updated[k] = list(dict.fromkeys(v))
        else:
            raise ValueError(f"unknown policy field: {k!r}")
    return updated


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class RsiStateStore:
    """Thread-safe durable store for RSI policy, proposals, audit ledger, and calibrations."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.policy_path = self.state_dir / "policy.json"
        self.proposals_path = self.state_dir / "proposals.json"
        self.rejected_path = self.state_dir / "rejected_signatures.json"
        self.nvme_cal_path = self.state_dir / "nvme_calibration.json"
        self.runtime_state_path = self.state_dir / "runtime_state.json"
        self.committed_knobs_path = self.state_dir / "committed_knobs.json"
        self.ledger = RsiLedger(
            self.state_dir / "ledger.jsonl",
            self.state_dir / "best_known_config.json",
        )
        self._lock = threading.RLock()

    def load_policy(self) -> dict[str, Any]:
        with self._lock:
            base = dict(DEFAULT_POLICY)
            if self.policy_path.is_file():
                try:
                    raw = json.loads(self.policy_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        base.update(raw)
                except Exception:
                    pass
            return base

    def save_policy(self, policy: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            _atomic_write_json(self.policy_path, policy)
            return dict(policy)

    def load_proposals(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.proposals_path.is_file():
                return []
            try:
                raw = json.loads(self.proposals_path.read_text(encoding="utf-8"))
                return raw if isinstance(raw, list) else []
            except Exception:
                return []

    def save_proposals(self, proposals: list[dict[str, Any]]) -> None:
        with self._lock:
            _atomic_write_json(self.proposals_path, proposals)

    def upsert_proposal(self, proposal: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            items = self.load_proposals()
            pid = proposal["id"]
            replaced = False
            for idx, item in enumerate(items):
                if item.get("id") == pid:
                    items[idx] = proposal
                    replaced = True
                    break
            if not replaced:
                items.append(proposal)
            self.save_proposals(items)
            return proposal

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self.load_proposals():
                if item.get("id") == proposal_id:
                    return item
            return None

    def expire_stale_proposals(self, now_unix: float | None = None) -> list[str]:
        now = time.time() if now_unix is None else now_unix
        expired_ids: list[str] = []
        with self._lock:
            items = self.load_proposals()
            changed = False
            for item in items:
                if item.get("status") != "pending":
                    continue
                exp_iso = item.get("expires_at_utc")
                if not exp_iso:
                    continue
                try:
                    exp_ts = dt.datetime.fromisoformat(exp_iso).timestamp()
                except Exception:
                    continue
                if now >= exp_ts:
                    item["status"] = "expired"
                    item["expired_at_utc"] = utc_now_iso()
                    expired_ids.append(str(item["id"]))
                    changed = True
            if changed:
                self.save_proposals(items)
                for pid in expired_ids:
                    self.append_ledger({"event": "proposal_expired", "proposal_id": pid})
        return expired_ids

    def load_rejected_signatures(self, now_unix: float | None = None) -> dict[str, float]:
        now = time.time() if now_unix is None else now_unix
        with self._lock:
            if not self.rejected_path.is_file():
                return {}
            try:
                raw = json.loads(self.rejected_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    return {}
                active = {str(k): float(v) for k, v in raw.items() if float(v) > now}
                if len(active) != len(raw):
                    _atomic_write_json(self.rejected_path, active)
                return active
            except Exception:
                return {}

    def record_rejected_signature(self, signature: str, cooldown_days: int) -> None:
        if cooldown_days <= 0:
            return
        with self._lock:
            active = self.load_rejected_signatures()
            active[signature] = time.time() + cooldown_days * 86400.0
            _atomic_write_json(self.rejected_path, active)

    def load_nvme_calibration(self) -> dict[str, Any] | None:
        with self._lock:
            if not self.nvme_cal_path.is_file():
                return None
            try:
                raw = json.loads(self.nvme_cal_path.read_text(encoding="utf-8"))
                return raw if isinstance(raw, dict) else None
            except Exception:
                return None

    def save_nvme_calibration(self, report: dict[str, Any]) -> None:
        with self._lock:
            _atomic_write_json(self.nvme_cal_path, report)

    def load_runtime_state(self) -> dict[str, Any]:
        with self._lock:
            if not self.runtime_state_path.is_file():
                return {}
            try:
                raw = json.loads(self.runtime_state_path.read_text(encoding="utf-8"))
                return raw if isinstance(raw, dict) else {}
            except Exception:
                return {}

    def save_runtime_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            _atomic_write_json(self.runtime_state_path, state)

    def load_committed_knobs(self) -> dict[str, Any]:
        with self._lock:
            if not self.committed_knobs_path.is_file():
                return {"schema_version": 1, "model_id": "", "build_version": "", "knobs": {}, "sources": {}}
            try:
                raw = json.loads(self.committed_knobs_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("knobs"), dict):
                    return raw
            except Exception:
                pass
            return {"schema_version": 1, "model_id": "", "build_version": "", "knobs": {}, "sources": {}}

    def update_committed_knobs(
        self,
        *,
        model_id: str,
        changes: dict[str, Any],
        proposal_id: str,
        build_version: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            cur = self.load_committed_knobs()
            if cur.get("model_id") and model_id and cur["model_id"] != model_id:
                knobs: dict[str, Any] = {}
                sources: dict[str, str] = {}
            else:
                knobs = dict(cur.get("knobs") or {})
                sources = dict(cur.get("sources") or {})
            for k, v in changes.items():
                if k in ALL_CLASS_A_KNOBS:
                    knobs[k] = v
                    sources[k] = proposal_id
            doc = {
                "schema_version": 1,
                "model_id": model_id or str(cur.get("model_id") or ""),
                "build_version": build_version or str(cur.get("build_version") or ""),
                "knobs": knobs,
                "sources": sources,
                "updated_at_utc": utc_now_iso(),
            }
            _atomic_write_json(self.committed_knobs_path, doc)
            return doc

    def revert_committed_knobs(
        self,
        *,
        proposal_id: str,
        keys: list[str] | set[str],
        previous_values: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            cur = self.load_committed_knobs()
            knobs = dict(cur.get("knobs") or {})
            sources = dict(cur.get("sources") or {})
            prev_map = previous_values or {}
            for k in keys:
                if sources.get(k) == proposal_id or k in knobs:
                    # Drop the rolled-back override; if another proposal owned an older value,
                    # engine baseline will govern on next restart unless explicitly overridden.
                    knobs.pop(k, None)
                    sources.pop(k, None)
            doc = {
                "schema_version": 1,
                "model_id": str(cur.get("model_id") or ""),
                "build_version": str(cur.get("build_version") or ""),
                "knobs": knobs,
                "sources": sources,
                "last_rollback_proposal_id": proposal_id,
                "last_rollback_previous": prev_map,
                "updated_at_utc": utc_now_iso(),
            }
            _atomic_write_json(self.committed_knobs_path, doc)
            return doc

    def append_ledger(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.ledger.append(record)

    def read_ledger(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            entries = self.ledger.read_history()
            if limit > 0 and len(entries) > limit:
                return entries[-limit:]
            return entries
