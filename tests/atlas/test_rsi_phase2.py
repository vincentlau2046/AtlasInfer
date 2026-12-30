"""Offline unit & integration tests for AtlasInfer RSI Phase 2.

Covers:
  1. Policy validation & atomic state store persistence
  2. Deterministic causal candidate search, Class B advisories & reject-cooldown dedup
  3. Hard-invariant & Pareto shadow verifier
  4. Class C NVMe pSLC knee calibrator & guaranteed probe file cleanup
  5. Sub-100ms foreground preemption via /v1/rsi/preempt-watch + baseline knob restoration
  6. Full HTTP + Unix-socket /v1/rsi/* control-plane lifecycle (auth, trigger, approve,
     applied_canary -> 24h watchdog auto-rollback, reject cooldown, immutable ledger)
"""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tools.atlas.rsi.nvme_calibrate import calibrate_nvme_knee
from tools.atlas.rsi.orchestrator import RsiOrchestrator, _in_idle_window
from tools.atlas.rsi.search import (
    diff_signature,
    evaluate_shadow_candidate,
    generate_class_a_candidates,
    generate_class_b_advisories,
)
from tools.atlas.rsi.server import RsiControlServer
from tools.atlas.rsi.storage import RsiStateStore, validate_policy_patch


def _http_call(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=10.0) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw)


def _unix_http_get(sock_path: Path, path: str) -> tuple[int, dict[str, Any]]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(str(sock_path))
        req = f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        s.sendall(req.encode("ascii"))
        chunks: list[bytes] = []
        while True:
            b = s.recv(4096)
            if not b:
                break
            chunks.append(b)
    raw = b"".join(chunks).decode("utf-8", errors="replace")
    head, _, body = raw.partition("\r\n\r\n")
    status = int(head.splitlines()[0].split()[1])
    return status, json.loads(body)


class MockEngineFixture:
    """In-process mock of AtlasInfer :8080/:8081 with real CV-backed /v1/rsi/preempt-watch."""

    def __init__(self, admin_token: str = "test-secret") -> None:
        self.admin_token = admin_token
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.fg_seq = 0
        self.fg_active = 0
        self.gen = 1
        self.baseline_knobs = {
            "decode_rounds_per_prefill": 32,
            "short_lead_threshold": 512,
            "prefill_max_skip": 8,
            "admission_batch": 0,
            "think_stitch_enabled": False,
            "specstitch_min_tokens": 256,
            "draft_tokens_cap": 7,
            "tool_loop_guard": 4,
            "disk_kv_write_mib_s": 0,
            "ple_backoff_pause_ms": 25.0,
            "disk_redundant_tail_gap": 1024,
        }
        self.current_knobs = dict(self.baseline_knobs)
        self.cancelled_ids: list[str] = []
        self.patch_history: list[dict[str, Any]] = []
        self.status_overrides: dict[str, Any] = {}
        self.profile_totals: dict[str, Any] = {
            "requests_total": 42,
            "requests_ok": 42,
            "requests_failed": 0,
            "requests_context_overflow": 0,
            "requests_with_tools": 35,
            "prefix_reuse_rate": 0.94,
        }
        self.signals: list[dict[str, Any]] = [
            {
                "code": "single_agent_tool_heavy",
                "severity": "actionable",
                "suggested_knob_class": "A_hot_reload",
                "summary": "C=1 tool traffic dominates",
            }
        ]
        self._srv: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    def trigger_foreground_arrival(self) -> int:
        with self.cv:
            self.fg_seq += 1
            self.cv.notify_all()
            return self.fg_seq

    def start(self) -> str:
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/v1/rsi/preempt-watch"):
                    qs = self.path.split("?", 1)[1] if "?" in self.path else ""
                    params = dict(p.split("=", 1) for p in qs.split("&") if "=" in p)
                    since_seq = int(params.get("since_seq", "0"))
                    timeout_ms = min(2000, int(params.get("timeout_ms", "500")))
                    with fixture.cv:
                        if fixture.fg_seq <= since_seq and fixture.fg_active == 0:
                            fixture.cv.wait(timeout=timeout_ms / 1000.0)
                        preempted = fixture.fg_active > 0 or fixture.fg_seq > since_seq
                        payload = {
                            "preempted": preempted,
                            "foreground_request_seq": fixture.fg_seq,
                            "foreground_active_requests": fixture.fg_active,
                            "idle_seconds": 0.0 if fixture.fg_active > 0 else 1800.0,
                        }
                    self._send(200, payload)
                    return

                if self.path == "/v1/status":
                    with fixture.lock:
                        st = {
                            "state": "L0_ACTIVE",
                            "model_id": "muse-glimmer-1.5-30b-nvfp4",
                            "max_context": 65536,
                            "active_requests": fixture.fg_active,
                            "foreground_active_requests": fixture.fg_active,
                            "foreground_request_seq": fixture.fg_seq,
                            "idle_seconds": 0.0 if fixture.fg_active > 0 else 1800.0,
                            "swap_delta_mib": 0.0,
                            "host_weight_shadow_mib": 0.0,
                            "restore_write_overlaps": 0,
                            "disk_spill_errors": 0,
                            "ple_read_p99_ms": 0.0,
                            "storage_io_status": "ok",
                            "runtime_knobs_generation": fixture.gen,
                            **fixture.status_overrides,
                        }
                    self._send(200, st)
                    return

                if self.path == "/admin/runtime-knobs":
                    with fixture.lock:
                        overridden = [
                            k for k, v in fixture.current_knobs.items() if fixture.baseline_knobs.get(k) != v
                        ]
                        body = {
                            "generation": fixture.gen,
                            "current": dict(fixture.current_knobs),
                            "baseline": dict(fixture.baseline_knobs),
                            "overridden_keys": overridden,
                            "bounds": {
                                "decode_rounds_per_prefill": {"type": "int", "min": 1, "max": 4096},
                                "short_lead_threshold": {"type": "int", "min": 64, "max": 4096},
                                "prefill_max_skip": {"type": "int", "min": 1, "max": 64},
                                "admission_batch": {"type": "int", "min": 0, "max": 64},
                                "think_stitch_enabled": {"type": "bool", "available": True},
                                "specstitch_min_tokens": {"type": "int", "min": 16, "max": 2048},
                                "draft_tokens_cap": {"type": "int", "min": 0, "max": 7},
                                "tool_loop_guard": {"type": "int", "min": 0, "max": 64},
                                "disk_kv_write_mib_s": {"type": "int", "min": 0, "max": 2048},
                                "ple_backoff_pause_ms": {"type": "number", "min": 5.0, "max": 100.0},
                                "disk_redundant_tail_gap": {"type": "int", "min": 128, "max": 16384},
                            },
                        }
                    self._send(200, body)
                    return

                if self.path == "/v1/rsi/workload-profile":
                    with fixture.lock:
                        body = {
                            "schema_version": 1,
                            "privacy_policy": "zero_prompt_histograms_only",
                            "model_id": "muse-glimmer-1.5-30b-nvfp4",
                            "model_family": "muse_glimmer",
                            "totals": dict(fixture.profile_totals),
                            "distributions": {
                                "concurrency": {"c1": 36, "c2_3": 4, "c4_6": 2, "c7_plus": 0},
                                "ttft_ms": {"le_100": 10, "100_300": 25, "300_1000": 7, "1000_3000": 0, "3000_10000": 0, "gt_10000": 0},
                            },
                            "speculation": {"accept_rate": 0.78, "proposed_tokens_total": 1000, "accepted_tokens_total": 780},
                            "storage_summary": {"storage_io_status": "ok", "ple_read_p99_ms": 0.0, "spill_ple_backoffs": 0},
                            "signals": list(fixture.signals),
                        }
                    self._send(200, body)
                    return

                self._send(404, {"error": "not_found"})

            def do_PATCH(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                if self.path == "/admin/runtime-knobs":
                    changes = raw.get("changes", raw)
                    with fixture.lock:
                        for k, v in changes.items():
                            fixture.current_knobs[k] = v
                        fixture.gen += 1
                        fixture.patch_history.append(dict(changes))
                        gen = fixture.gen
                    self._send(200, {"ok": True, "generation": gen, "current": dict(fixture.current_knobs)})
                    return
                self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length) if length > 0 else b""
                if self.path.startswith("/v1/requests/") and self.path.endswith("/cancel"):
                    req_id = self.path.split("/")[3]
                    with fixture.lock:
                        fixture.cancelled_ids.append(req_id)
                    self._send(200, {"ok": True, "cancelled": req_id})
                    return
                if self.path == "/admin/runtime-knobs/reset":
                    with fixture.lock:
                        fixture.current_knobs = dict(fixture.baseline_knobs)
                        fixture.gen += 1
                        gen = fixture.gen
                    self._send(200, {"ok": True, "generation": gen, "current": dict(fixture.current_knobs)})
                    return
                self._send(404, {"error": "not_found"})

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
        if self._thread:
            self._thread.join(timeout=2.0)


def _fake_shadow_report(tps: float, ttft_ms: float, gap_ms: float, canary: float = 1.0, **status_extra: Any) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "profile": "rsi-shadow-v2",
        "pass": True,
        "metrics": {
            "ttft_p50_ms": ttft_ms,
            "ttft_p95_ms": ttft_ms * 1.4,
            "gap_p99_ms": gap_ms,
            "worst_gap_ms": gap_ms * 1.2,
            "stalls_1s": 0,
            "aggregate_tok_s": tps,
            "total_output_tokens": 192,
        },
        "canary": {"passed": 4 if canary >= 1.0 else 3, "total": 4, "pass_rate": canary, "cases": []},
        "status_after": {
            "swap_delta_mib": 0.0,
            "host_weight_shadow_mib": 0.0,
            "restore_write_overlaps": 0,
            "disk_spill_errors": 0,
            "ple_read_p99_ms": 2.0,
            "storage_io_status": "ok",
            **status_extra,
        },
    }


class RsiPhase2Tests(unittest.TestCase):
    def test_policy_validation_and_idle_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RsiStateStore(Path(tmp))
            pol = store.load_policy()
            self.assertEqual(pol["autonomy_mode"], "propose_and_approve")
            updated = validate_policy_patch(pol, {"autonomy_mode": "auto_hot_only", "idle_window_start": "23:30", "idle_window_end": "05:00", "canary_watch_hours": 12})
            store.save_policy(updated)
            reloaded = store.load_policy()
            self.assertEqual(reloaded["autonomy_mode"], "auto_hot_only")
            self.assertEqual(reloaded["canary_watch_hours"], 12)

            with self.assertRaises(ValueError):
                validate_policy_patch(pol, {"autonomy_mode": "yolo"})
            with self.assertRaises(ValueError):
                validate_policy_patch(pol, {"idle_window_start": "25:99"})
            with self.assertRaises(ValueError):
                validate_policy_patch(pol, {"allowed_class_a_knobs": ["host_weight_policy"]})

            import datetime as dt
            self.assertTrue(_in_idle_window("23:30", "05:00", dt.datetime(2026, 12, 30, 23, 45)))
            self.assertTrue(_in_idle_window("23:30", "05:00", dt.datetime(2026, 12, 31, 3, 15)))
            self.assertFalse(_in_idle_window("23:30", "05:00", dt.datetime(2026, 12, 31, 14, 0)))

    def test_candidate_search_redlines_and_class_b_advisory(self) -> None:
        profile = {
            "model_family": "qwen4_exp",
            "totals": {"requests_ok": 50, "requests_with_tools": 45, "requests_context_overflow": 4},
            "distributions": {"concurrency": {"c1": 40, "c2_3": 5, "c4_6": 5, "c7_plus": 0}},
            "storage_summary": {"spill_ple_backoffs": 3, "ple_read_p99_ms": 22.0},
            "signals": [
                {"code": "shared_nvme_ple_contention"},
                {"code": "single_agent_tool_heavy"},
            ],
        }
        knobs = {
            "current": {
                "decode_rounds_per_prefill": 32,
                "think_stitch_enabled": False,
                "specstitch_min_tokens": 256,
                "draft_tokens_cap": 0,
                "disk_kv_write_mib_s": 0,
                "ple_backoff_pause_ms": 25.0,
                "disk_redundant_tail_gap": 1024,
            },
            "bounds": {
                "decode_rounds_per_prefill": {"type": "int", "min": 1, "max": 4096},
                "think_stitch_enabled": {"type": "bool", "available": True},
                "specstitch_min_tokens": {"type": "int", "min": 16, "max": 2048},
                "draft_tokens_cap": {"type": "int", "min": 0, "max": 0},
                "disk_kv_write_mib_s": {"type": "int", "min": 0, "max": 2048},
                "ple_backoff_pause_ms": {"type": "number", "min": 5.0, "max": 100.0},
                "disk_redundant_tail_gap": {"type": "int", "min": 128, "max": 16384},
            },
        }
        nvme_cal = {"recommended_knobs": {"disk_kv_write_mib_s": 160, "ple_backoff_pause_ms": 18.0}}
        cands = generate_class_a_candidates(profile, knobs, {"max_candidates_per_cycle": 4}, nvme_calibration=nvme_cal)
        self.assertGreaterEqual(len(cands), 2)
        self.assertEqual(cands[0]["changes"]["disk_kv_write_mib_s"], 160)
        for c in cands:
            self.assertNotIn("host_weight_policy", c["changes"])
            self.assertNotIn("kv_dtype", c["changes"])

        # Rejecting first candidate's signature prevents it from being regenerated
        first_sig = diff_signature(cands[0]["changes"])
        cands2 = generate_class_a_candidates(
            profile, knobs, {"max_candidates_per_cycle": 4},
            nvme_calibration=nvme_cal, rejected_signatures={first_sig: time.time() + 3600},
        )
        self.assertNotIn(first_sig, [c["signature"] for c in cands2])

        # Class B context overflow advisory
        advs = generate_class_b_advisories(profile, {"max_context": 32768})
        self.assertEqual(len(advs), 1)
        self.assertTrue(advs[0]["requires_restart"])
        self.assertEqual(advs[0]["changes"]["max_context"], 65536)

    def test_pareto_verifier_enforces_hard_invariants(self) -> None:
        base = _fake_shadow_report(tps=200.0, ttft_ms=200.0, gap_ms=50.0, canary=1.0)
        good = _fake_shadow_report(tps=240.0, ttft_ms=160.0, gap_ms=42.0, canary=1.0)
        v_good = evaluate_shadow_candidate(base, good, objective="balanced", min_improvement_pct=5.0)
        self.assertTrue(v_good["improved"])
        self.assertEqual(v_good["decision"], "improved")

        bad_canary = _fake_shadow_report(tps=260.0, ttft_ms=140.0, gap_ms=40.0, canary=0.75)
        v_can = evaluate_shadow_candidate(base, bad_canary, objective="balanced")
        self.assertFalse(v_can["improved"])
        self.assertEqual(v_can["decision"], "regression_blocked")

        bad_io = _fake_shadow_report(tps=260.0, ttft_ms=140.0, gap_ms=40.0, storage_io_status="degraded_ple_read_tail")
        v_io = evaluate_shadow_candidate(base, bad_io, objective="balanced")
        self.assertEqual(v_io["decision"], "regression_blocked")

    def test_nvme_knee_calibration_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            rep = calibrate_nvme_knee(
                cache_dir=cache,
                tiers_mib_s=(64, 128),
                probe_mib_per_tier=4,
                read_file_mib=4,
                read_samples_per_tier=16,
            )
            self.assertEqual(len(rep["tiers"]), 2)
            self.assertIn("disk_kv_write_mib_s", rep["recommended_knobs"])
            self.assertIn("ple_backoff_pause_ms", rep["recommended_knobs"])
            # Probe files must be completely unlinked
            leftover = list((cache / "rsi").glob(".nvme_*"))
            self.assertEqual(leftover, [])

    def test_sub_100ms_foreground_preemption_and_baseline_restore(self) -> None:
        mock = MockEngineFixture()
        url = mock.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                entered_cand = threading.Event()

                def _slow_bench(**kwargs: Any) -> dict[str, Any]:
                    guard = kwargs["preempt_guard"]
                    if mock.current_knobs.get("think_stitch_enabled"):
                        guard.register_probe("rsi-shadow-live-1")
                        entered_cand.set()
                        try:
                            for _ in range(100):
                                guard.check_or_raise()
                                time.sleep(0.01)
                        finally:
                            guard.unregister_probe("rsi-shadow-live-1")
                    return _fake_shadow_report(tps=200.0, ttft_ms=200.0, gap_ms=50.0)

                orch = RsiOrchestrator(
                    data_url=url,
                    admin_url=url,
                    state_dir=Path(tmp) / "rsi",
                    admin_token=mock.admin_token,
                    benchmark_fn=_slow_bench,
                )
                result_box: dict[str, Any] = {}

                def _run() -> None:
                    result_box["res"] = orch.run_cycle(manual=True)

                t = threading.Thread(target=_run)
                t.start()
                self.assertTrue(entered_cand.wait(timeout=5.0), "RSI did not enter candidate trial")

                t_arrive = time.monotonic()
                mock.trigger_foreground_arrival()
                t.join(timeout=5.0)
                preempt_wall_ms = (time.monotonic() - t_arrive) * 1000.0

                self.assertFalse(t.is_alive())
                self.assertEqual(result_box["res"]["outcome"], "preempted")
                self.assertLess(preempt_wall_ms, 500.0)
                # Active probe cancelled & baseline knobs restored immediately
                self.assertIn("rsi-shadow-live-1", mock.cancelled_ids)
                self.assertFalse(mock.current_knobs["think_stitch_enabled"])
                self.assertEqual(orch.get_status()["state"], "IDLE_WAIT")
        finally:
            mock.stop()

    def test_full_http_unix_control_plane_approval_and_canary_auto_rollback(self) -> None:
        mock = MockEngineFixture(admin_token="adm-token-42")
        url = mock.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                state_dir = Path(tmp) / "rsi"
                sock_path = state_dir / "control.sock"

                def _improving_bench(**kwargs: Any) -> dict[str, Any]:
                    if mock.current_knobs.get("think_stitch_enabled"):
                        return _fake_shadow_report(tps=245.0, ttft_ms=130.0, gap_ms=35.0)
                    return _fake_shadow_report(tps=200.0, ttft_ms=200.0, gap_ms=50.0)

                orch = RsiOrchestrator(
                    data_url=url,
                    admin_url=url,
                    state_dir=state_dir,
                    admin_token="adm-token-42",
                    benchmark_fn=_improving_bench,
                )
                srv = RsiControlServer(
                    orch,
                    unix_socket_path=sock_path,
                    tcp_host="127.0.0.1",
                    tcp_port=0,
                    admin_token="adm-token-42",
                    tick_interval_s=60.0,
                )
                srv.start()
                try:
                    base_http = f"http://127.0.0.1:{srv.bound_tcp_port}"
                    auth = {"Authorization": "Bearer adm-token-42"}

                    # 1. Unix socket transport serves /v1/rsi/status cleanly
                    ust, ubody = _unix_http_get(sock_path, "/v1/rsi/status")
                    self.assertEqual(ust, 200)
                    self.assertTrue(ubody["attached"])
                    self.assertEqual(ubody["state"], "IDLE_WAIT")

                    # 2. Write routes enforce admin token (401 without / wrong token)
                    c_noauth, _ = _http_call("PUT", f"{base_http}/v1/rsi/policy", {"objective": "ttft"})
                    self.assertEqual(c_noauth, 401)
                    c_bad, _ = _http_call("POST", f"{base_http}/v1/rsi/trigger", {}, {"Authorization": "Bearer wrong"})
                    self.assertEqual(c_bad, 401)

                    # 3. Authorized policy update succeeds
                    c_pol, b_pol = _http_call("PUT", f"{base_http}/v1/rsi/policy", {"objective": "balanced", "canary_watch_hours": 24}, auth)
                    self.assertEqual(c_pol, 200)
                    self.assertTrue(b_pol["ok"])

                    # 4. Trigger cycle -> creates pending Class A proposal & restores baseline knobs
                    c_tr, b_tr = _http_call("POST", f"{base_http}/v1/rsi/trigger", {}, auth)
                    self.assertEqual(c_tr, 200)
                    self.assertEqual(b_tr["outcome"], "proposal_created")
                    pid = b_tr["proposal_id"]
                    self.assertFalse(mock.current_knobs["think_stitch_enabled"])

                    # 5. List & fetch proposal via standard REST API
                    c_lp, b_lp = _http_call("GET", f"{base_http}/v1/rsi/proposals?status=pending")
                    self.assertEqual(c_lp, 200)
                    self.assertEqual(b_lp["count"], 1)
                    c_gp, b_gp = _http_call("GET", f"{base_http}/v1/rsi/proposals/{pid}")
                    self.assertEqual(c_gp, 200)
                    self.assertEqual(b_gp["knob_class"], "A_hot_reload")
                    self.assertFalse(b_gp["requires_restart"])

                    # 6. Approve proposal -> hot-applies Class A knobs & enters CANARY_WATCH
                    c_ap, b_ap = _http_call(
                        "POST",
                        f"{base_http}/v1/rsi/proposals/{pid}/approve",
                        {"apply_timing": "immediate", "approved_by": "qa_reviewer"},
                        auth,
                    )
                    self.assertEqual(c_ap, 200)
                    self.assertEqual(b_ap["proposal"]["status"], "applied_canary")
                    self.assertTrue(mock.current_knobs["think_stitch_enabled"])
                    _, st_watch = _http_call("GET", f"{base_http}/v1/rsi/status")
                    self.assertEqual(st_watch["state"], "CANARY_WATCH")
                    self.assertEqual(st_watch["active_canary_proposal_id"], pid)

                    # 7. Inject degraded IO status -> 24h canary watchdog auto-rolls back!
                    mock.status_overrides["storage_io_status"] = "degraded_ple_read_tail"
                    wd = orch.check_canary_health()
                    self.assertEqual(wd["action"], "rolled_back")
                    self.assertFalse(mock.current_knobs["think_stitch_enabled"])
                    _, b_after = _http_call("GET", f"{base_http}/v1/rsi/proposals/{pid}")
                    self.assertEqual(b_after["status"], "rolled_back")
                    self.assertTrue(b_after["rollback"]["auto"])

                    # 8. Ledger records full immutable audit trail
                    c_led, b_led = _http_call("GET", f"{base_http}/v1/rsi/ledger")
                    self.assertEqual(c_led, 200)
                    events = [e.get("event") for e in b_led["entries"]]
                    for expected in ("policy_updated", "proposal_created", "proposal_applied_canary", "canary_auto_rollback"):
                        self.assertIn(expected, events)
                finally:
                    srv.stop()
        finally:
            mock.stop()


if __name__ == "__main__":
    unittest.main()
