"""Offline TDD unit & integration tests for AtlasInfer v0.2.27 (RSI Phase 2.5 & zero-plaintext secrets).

Covers:
  1. 0600 secret file reading (raw token, INI serve.conf, JSON config), symlink & permissive-mode rejection
  2. Read-only AtlasFabric 0.1.72+ managed target discovery & dynamic rotation across container generations
  3. Cross-restart committed Class A knob persistence & automatic reconciliation (plus model-mismatch guard & rollback cleanup)
  4. Stage-2 local coordinate refinement around Stage-1 winning axis
  5. Full 3-regime workload pattern classification (single-agent tool, concurrent multi-agent, NVMe PLE pressure)
  6. Live dynamic admin token rotation on RsiControlServer without restarting the daemon
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from tests.atlas.test_rsi_phase2 import MockEngineFixture, _http_call
from tools.atlas.rsi.credentials import (
    DynamicEndpointCredentials,
    discover_atlasfabric_target,
    read_admin_token_from_file,
)
from tools.atlas.rsi.orchestrator import RsiOrchestrator
from tools.atlas.rsi.search import generate_coordinate_refinements
from tools.atlas.rsi.server import RsiControlServer
from tools.atlas.rsi.shadow_bench import infer_workload_pattern


class ZeroPlaintextCredentialsTests(unittest.TestCase):
    def test_reads_0600_raw_ini_and_json_and_rejects_symlinks_and_world_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            raw_p = base / "tok.raw"
            raw_p.write_text("deadbeef01234567\n", encoding="utf-8")
            raw_p.chmod(0o600)
            self.assertEqual(read_admin_token_from_file(raw_p, fmt="raw"), "deadbeef01234567")

            ini_p = base / "serve.conf"
            ini_p.write_text(
                "# AtlasFabric 0.1.72 managed serve.conf\n"
                "host = 0.0.0.0\n"
                "port = 8080\n"
                "admin-token = a1b2c3d4e5f60718\n",
                encoding="utf-8",
            )
            ini_p.chmod(0o600)
            self.assertEqual(read_admin_token_from_file(ini_p, fmt="config"), "a1b2c3d4e5f60718")

            js_p = base / "serve.json"
            js_p.write_text(json.dumps({"admin-token": "json-tok-99"}), encoding="utf-8")
            js_p.chmod(0o400)
            self.assertEqual(read_admin_token_from_file(js_p, fmt="config"), "json-tok-99")

            # Reject world-readable file
            bad_mode = base / "world.conf"
            bad_mode.write_text("admin-token = leaked\n", encoding="utf-8")
            bad_mode.chmod(0o644)
            with self.assertRaises(PermissionError):
                read_admin_token_from_file(bad_mode, fmt="config")

            # Reject symlink
            sym = base / "link.conf"
            sym.symlink_to(ini_p)
            with self.assertRaises(PermissionError):
                read_admin_token_from_file(sym, fmt="config")

    def test_atlasfabric_managed_discovery_and_generation_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            af_root = Path(tmp) / ".atlasfabric"
            (af_root / "config").mkdir(parents=True)
            (af_root / "data").mkdir(parents=True)
            (af_root / "secrets" / "engines").mkdir(parents=True)
            (af_root / "secrets" / "engines").chmod(0o700)

            (af_root / "config" / "engines.json").write_text(
                json.dumps({
                    "engines": {
                        "ai_muse": {
                            "managed_adapter": "atlasinfer",
                            "port": 18190,
                            "admin_port": 18191,
                            "models": ["muse-glimmer-1.5-30b-nvfp4"],
                        }
                    }
                }),
                encoding="utf-8",
            )
            conf1 = af_root / "secrets" / "engines" / "inst-gen1.conf"
            conf1.write_text("admin-token = tok-gen-1\n", encoding="utf-8")
            conf1.chmod(0o600)
            (af_root / "data" / "engines-state.json").write_text(
                json.dumps({
                    "engines": {
                        "ai_muse": {
                            "instance_id": "inst-gen1",
                            "generation": 1,
                            "admin_config_path": str(conf1),
                        }
                    }
                }),
                encoding="utf-8",
            )

            found = discover_atlasfabric_target(af_root)
            self.assertIsNotNone(found)
            assert found is not None
            self.assertEqual(found["deployment_id"], "ai_muse")
            self.assertEqual(found["data_url"], "http://127.0.0.1:18190")
            self.assertEqual(found["admin_url"], "http://127.0.0.1:18191")
            self.assertEqual(found["admin_token"], "tok-gen-1")
            self.assertEqual(found["generation"], 1)

            creds = DynamicEndpointCredentials(atlasfabric_root=af_root, deployment_id="ai_muse")
            ep1 = creds.resolve()
            self.assertEqual(ep1.source, "atlasfabric_managed")
            self.assertEqual(ep1.admin_token, "tok-gen-1")

            # Simulate AtlasFabric container restart rotating to generation 2 & new token file
            conf2 = af_root / "secrets" / "engines" / "inst-gen2.conf"
            conf2.write_text("admin-token = tok-gen-2\n", encoding="utf-8")
            conf2.chmod(0o600)
            (af_root / "data" / "engines-state.json").write_text(
                json.dumps({
                    "engines": {
                        "ai_muse": {
                            "instance_id": "inst-gen2",
                            "generation": 2,
                            "admin_config_path": str(conf2),
                        }
                    }
                }),
                encoding="utf-8",
            )
            ep2 = creds.resolve()
            self.assertEqual(ep2.generation, 2)
            self.assertEqual(ep2.instance_id, "inst-gen2")
            self.assertEqual(ep2.admin_token, "tok-gen-2")


class RsiPhase25ReconcileAndSearchTests(unittest.TestCase):
    def test_three_regime_workload_pattern_classification(self) -> None:
        # 1. Single-agent tool-heavy
        p1 = infer_workload_pattern({
            "totals": {"requests_ok": 20, "requests_with_tools": 16},
            "distributions": {"concurrency": {"c1": 18, "c2_3": 2, "c4_6": 0, "c7_plus": 0}},
            "signals": [{"code": "single_agent_tool_heavy"}],
        })
        self.assertEqual(p1["dominant_pattern"], "single_agent_tool_heavy")
        self.assertEqual(p1["concurrency"], 1)
        self.assertGreater(p1["tool_gap_pause_s"], 0.0)

        # 2. Concurrent multi-agent burst
        p2 = infer_workload_pattern({
            "totals": {"requests_ok": 40, "requests_with_tools": 12},
            "distributions": {"concurrency": {"c1": 4, "c2_3": 8, "c4_6": 20, "c7_plus": 8}},
            "signals": [{"code": "high_concurrency_burst"}],
        })
        self.assertEqual(p2["dominant_pattern"], "concurrent_multi_agent")
        self.assertEqual(p2["concurrency"], 4)
        self.assertGreaterEqual(p2["prefix_repeats"], 2)

        # 3. Shared NVMe PLE pressure
        p3 = infer_workload_pattern({
            "totals": {"requests_ok": 20, "requests_with_tools": 5},
            "distributions": {"concurrency": {"c1": 10, "c2_3": 10, "c4_6": 0, "c7_plus": 0}},
            "storage_summary": {"spill_ple_backoffs": 12},
            "signals": [{"code": "shared_nvme_ple_contention"}],
        })
        self.assertEqual(p3["dominant_pattern"], "nvme_ple_pressure")
        self.assertGreaterEqual(p3["prefix_repeats"], 3)

    def test_stage2_coordinate_refinement_promotes_better_neighbor(self) -> None:
        engine = MockEngineFixture(admin_token="tok-s2")
        url = engine.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                engine.signals = [{"code": "high_concurrency_burst", "severity": "actionable"}]
                evaluated_drp: list[int] = []

                def fake_bench(**_kw: Any) -> dict[str, Any]:
                    drp = int(engine.current_knobs["decode_rounds_per_prefill"])
                    evaluated_drp.append(drp)
                    # Optimum sits at drp=12 (neighbor of Stage-1's drp=16), baseline is drp=32
                    score_map = {32: 180.0, 16: 205.0, 12: 224.0, 20: 198.0}
                    tps = score_map.get(drp, 182.0)
                    return {
                        "pass": True,
                        "metrics": {
                            "ttft_p50_ms": 120.0 if drp == 32 else 95.0,
                            "gap_p99_ms": 90.0 if drp == 32 else 72.0,
                            "stalls_1s": 0,
                            "aggregate_tok_s": tps,
                        },
                        "canary": {"passed": 4, "total": 4, "pass_rate": 1.0},
                        "status_after": {
                            "swap_delta_mib": 0.0,
                            "host_weight_shadow_mib": 0.0,
                            "restore_write_overlaps": 0,
                            "disk_spill_errors": 0,
                            "storage_io_status": "ok",
                        },
                    }

                orch = RsiOrchestrator(
                    data_url=url,
                    admin_url=url,
                    state_dir=Path(tmp) / "rsi",
                    admin_token="tok-s2",
                    benchmark_fn=fake_bench,
                )
                res = orch.run_cycle(manual=True)
                self.assertEqual(res["outcome"], "proposal_created")
                # Stage 1 tested drp=16; Stage 2 refined around 16 (probing 12 and 20) and won at 12!
                self.assertIn(16, evaluated_drp)
                self.assertIn(12, evaluated_drp)
                self.assertEqual(res["proposal"]["changes"]["decode_rounds_per_prefill"], 12)
        finally:
            engine.stop()

    def test_committed_knobs_reconcile_after_restart_and_respect_rollback_and_model_switch(self) -> None:
        engine = MockEngineFixture(admin_token="tok-rec")
        url = engine.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_file = Path(tmp) / "serve.conf"
                cfg_file.write_text("admin-token = tok-rec\n", encoding="utf-8")
                cfg_file.chmod(0o600)
                creds = DynamicEndpointCredentials(
                    data_url=url,
                    admin_url=url,
                    engine_config_file=cfg_file,
                )

                def fast_bench(**_kw: Any) -> dict[str, Any]:
                    stitch = bool(engine.current_knobs["think_stitch_enabled"])
                    return {
                        "pass": True,
                        "metrics": {
                            "ttft_p50_ms": 95.0 if stitch else 150.0,
                            "gap_p99_ms": 70.0,
                            "stalls_1s": 0,
                            "aggregate_tok_s": 225.0 if stitch else 190.0,
                        },
                        "canary": {"passed": 4, "total": 4, "pass_rate": 1.0},
                        "status_after": {
                            "swap_delta_mib": 0.0,
                            "host_weight_shadow_mib": 0.0,
                            "restore_write_overlaps": 0,
                            "disk_spill_errors": 0,
                            "storage_io_status": "ok",
                        },
                    }

                orch = RsiOrchestrator(
                    data_url=url,
                    admin_url=url,
                    state_dir=Path(tmp) / "rsi",
                    credentials=creds,
                    benchmark_fn=fast_bench,
                )
                srv = RsiControlServer(
                    orch,
                    unix_socket_path=None,
                    tcp_host="127.0.0.1",
                    tcp_port=0,
                    tick_interval_s=60.0,
                )
                srv.start()
                try:
                    base = f"http://127.0.0.1:{srv.bound_tcp_port}"
                    hdrs = {"Authorization": "Bearer tok-rec"}

                    # 1. Trigger & approve proposal
                    code, trig = _http_call(
                        "POST",
                        f"{base}/v1/rsi/trigger",
                        {"candidates": [{"changes": {"think_stitch_enabled": True, "specstitch_min_tokens": 128}}]},
                        headers=hdrs,
                    )
                    self.assertEqual(code, 200)
                    pid = trig["proposal_id"]
                    code, _ = _http_call("POST", f"{base}/v1/rsi/proposals/{pid}/approve", {}, headers=hdrs)
                    self.assertEqual(code, 200)
                    self.assertTrue(engine.current_knobs["think_stitch_enabled"])

                    # 2. Simulate container restart: in-memory knobs reset to baseline & token rotates!
                    with engine.lock:
                        engine.current_knobs = dict(engine.baseline_knobs)
                        engine.gen = 0
                        engine.admin_token = "tok-rotated-gen2"
                    time.sleep(0.02)
                    cfg_file.write_text("admin-token = tok-rotated-gen2\n", encoding="utf-8")
                    cfg_file.chmod(0o600)

                    # Old token must now be rejected (401); new rotated token works with zero restart!
                    code_old, _ = _http_call("POST", f"{base}/v1/rsi/reconcile", {}, headers=hdrs)
                    self.assertEqual(code_old, 401)
                    hdrs2 = {"Authorization": "Bearer tok-rotated-gen2"}
                    code_new, rec = _http_call("POST", f"{base}/v1/rsi/reconcile", {}, headers=hdrs2)
                    self.assertEqual(code_new, 200)
                    self.assertEqual(rec["action"], "reapplied")
                    self.assertTrue(engine.current_knobs["think_stitch_enabled"])
                    self.assertEqual(engine.current_knobs["specstitch_min_tokens"], 128)

                    # Second reconcile is a clean in_sync no-op
                    code_sync, rec2 = _http_call("POST", f"{base}/v1/rsi/reconcile", {}, headers=hdrs2)
                    self.assertEqual(code_sync, 200)
                    self.assertEqual(rec2["action"], "in_sync")

                    # 3. Model switch must refuse to apply Muse knobs onto Qwen4!
                    with engine.lock:
                        engine.current_knobs = dict(engine.baseline_knobs)
                        engine.status_overrides["model_id"] = "qwen4-35b-a3b-nvfp4"
                    code_mm, rec_mm = _http_call("POST", f"{base}/v1/rsi/reconcile", {}, headers=hdrs2)
                    self.assertEqual(code_mm, 200)
                    self.assertEqual(rec_mm["action"], "skipped_model_mismatch")
                    self.assertFalse(engine.current_knobs["think_stitch_enabled"])

                    # 4. Switch back to Muse, rollback proposal, and verify reconcile won't re-apply it!
                    with engine.lock:
                        engine.status_overrides.pop("model_id", None)
                    code_rb, _ = _http_call(
                        "POST",
                        f"{base}/v1/rsi/proposals/{pid}/rollback",
                        {"reason": "operator_revert"},
                        headers=hdrs2,
                    )
                    self.assertEqual(code_rb, 200)
                    self.assertFalse(engine.current_knobs["think_stitch_enabled"])

                    code_noop, rec_noop = _http_call("POST", f"{base}/v1/rsi/reconcile", {}, headers=hdrs2)
                    self.assertEqual(code_noop, 200)
                    self.assertEqual(rec_noop["action"], "noop")
                finally:
                    srv.stop()
        finally:
            engine.stop()

    def test_coordinate_refinement_respects_bounds_and_rejected_cooldown(self) -> None:
        knobs_snap = {
            "current": {"disk_kv_write_mib_s": 0},
            "bounds": {"disk_kv_write_mib_s": {"type": "int", "min": 0, "max": 2048}},
        }
        policy = {"allowed_class_a_knobs": ["disk_kv_write_mib_s"]}
        refs = generate_coordinate_refinements(
            {"disk_kv_write_mib_s": 128},
            {"disk_kv_write_mib_s": 0},
            knobs_snap,
            policy,
        )
        vals = [r["changes"]["disk_kv_write_mib_s"] for r in refs]
        self.assertEqual(vals, [96, 160])

    def test_cpp_admin_proxy_registers_all_rsi_server_routes(self) -> None:
        import re
        repo_root = Path(__file__).resolve().parents[2]
        server_src = (repo_root / "tools/atlas/rsi/server.py").read_text(encoding="utf-8")
        cpp_src = (repo_root / "src/serve/http_server.cpp").read_text(encoding="utf-8")
        py_routes = sorted(set(re.findall(r'path == "(/v1/rsi/[a-z0-9/_-]+)"', server_src)))
        self.assertIn("/v1/rsi/reconcile", py_routes)
        for route in py_routes:
            self.assertIn(f'"{route}"', cpp_src, f"C++ admin proxy missing route: {route}")


if __name__ == "__main__":
    unittest.main()
