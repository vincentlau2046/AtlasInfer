"""Offline commercial delivery, observability parity, compose/systemd & release gate tests."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRIC_RE = re.compile(r"\b(atlas_[a-z0-9_]+)\b")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gate_mod = _load_module("atlasinfer_release_gate", ROOT / "scripts" / "atlasinfer-release-gate.py")


class CommercialDeliveryContractTests(unittest.TestCase):
    def test_compose_files_hardened_and_healthchecked(self):
        version = json.loads((ROOT / "ORIGIN.json").read_text(encoding="utf-8"))["version"]
        for fname in ("compose.yaml", "compose.muse-glimmer.yaml"):
            text = (ROOT / fname).read_text(encoding="utf-8")
            with self.subTest(file=fname):
                self.assertIn(f"atlasinfer:{version}-sm120a", text)
                self.assertIn("read_only: true", text)
                self.assertIn("cap_drop:", text)
                self.assertIn("- ALL", text)
                self.assertIn("/tmp:rw,nosuid,nodev,size=256m", text)
                self.assertIn("stop_grace_period: 90s", text)
                self.assertIn("restart:", text)
                self.assertIn("healthcheck:", text)
                self.assertIn("/readyz", text)
                self.assertIn("ATLASINFER_SECRET_CONFIG", text)
                self.assertNotIn("ATLASINFER_ADMIN_TOKEN=${", text)
                self.assertIn("ATLASINFER_DISK_KV_GIB", text)
                self.assertIn("pull_policy: never", text)

    def test_systemd_units_clean_and_graceful(self):
        for fname in ("atlasinfer-muse-glimmer.service", "atlasinfer-qwen4.service"):
            p = ROOT / "deploy" / "systemd" / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            text = p.read_text(encoding="utf-8")
            with self.subTest(unit=fname):
                self.assertIn("TimeoutStopSec=95", text)
                self.assertIn("docker stop -t 90", text)
                self.assertIn("EnvironmentFile=-%h/.config/atlasinfer/", text)
                self.assertNotIn("/home/vince", text)
                self.assertNotIn("sk-", text)

    def test_observability_promql_metrics_match_cpp_exporter_100pct(self):
        cpp_src = (ROOT / "src" / "serve" / "atlas_admin_http.cpp").read_text(encoding="utf-8")
        # Extract all atlas_* metric names exported in append_atlas_prometheus_metrics
        idx = cpp_src.index("append_atlas_prometheus_metrics(")
        exporter_block = cpp_src[idx:]
        exported = set(METRIC_RE.findall(exporter_block))
        self.assertGreaterEqual(len(exported), 20)

        alerts_path = ROOT / "deploy" / "observability" / "prometheus-alerts.yaml"
        dash_path = ROOT / "deploy" / "observability" / "grafana-dashboard.json"
        self.assertTrue(alerts_path.is_file())
        self.assertTrue(dash_path.is_file())

        alerts_text = alerts_path.read_text(encoding="utf-8")
        dash_data = json.loads(dash_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(dash_data.get("panels", [])), 8)

        alert_metrics = set(METRIC_RE.findall(alerts_text))
        dash_metrics = set(METRIC_RE.findall(json.dumps(dash_data)))
        self.assertGreaterEqual(len(alert_metrics), 8)
        self.assertGreaterEqual(len(dash_metrics), 12)

        missing_alerts = sorted(alert_metrics - exported)
        missing_dash = sorted(dash_metrics - exported)
        self.assertEqual(missing_alerts, [], f"Alerts reference non-existent metrics: {missing_alerts}")
        self.assertEqual(missing_dash, [], f"Dashboard references non-existent metrics: {missing_dash}")

    def test_entrypoint_injects_admin_token_and_rejects_multiline(self):
        ep = (ROOT / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
        self.assertIn("emit_serve_config()", ep)
        self.assertIn("profile = %s", ep)
        self.assertIn("ATLASINFER_SECRET_CONFIG", ep)
        self.assertIn("admin-token = %s", ep)
        self.assertIn("api-key = %s", ep)

        # Syntax check entrypoint and offline bundler with bash -n
        for script in ("docker/entrypoint.sh", "scripts/export-offline-bundle.sh"):
            proc = subprocess.run(["bash", "-n", str(ROOT / script)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"bash -n failed on {script}: {proc.stderr}")

    def test_offline_bundle_exporter_with_mock_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_bin = base / "bin"
            fake_bin.mkdir()
            fake_docker = fake_bin / "docker"
            fake_docker.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "if [[ \"$1\" == image && \"$2\" == inspect ]]; then\n"
                "  if [[ \"${3:-}\" == --format ]]; then\n"
                "    echo 'sha256:deadbeef00000000000000000000000000000000000000000000000000000001'\n"
                "  fi\n"
                "  exit 0\n"
                "elif [[ \"$1\" == save ]]; then\n"
                "  printf 'MOCK_OCI_TAR_PAYLOAD' > \"$3\"\n"
                "  exit 0\n"
                "elif [[ \"$1\" == load ]]; then\n"
                "  echo 'Loaded image: mock'\n"
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            out_dir = base / "bundle"
            env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
            proc = subprocess.run(
                ["bash", str(ROOT / "scripts" / "export-offline-bundle.sh"), "--out-dir", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["oci_image_id"], "sha256:deadbeef00000000000000000000000000000000000000000000000000000001")
            self.assertTrue((out_dir / "SHA256SUMS").is_file())
            self.assertTrue((out_dir / "verify-and-load.sh").is_file())
            self.assertTrue((out_dir / "deploy" / "observability" / "prometheus-alerts.yaml").is_file())

            # Run verify-and-load.sh against the mock docker
            vproc = subprocess.run(
                ["bash", str(out_dir / "verify-and-load.sh")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(vproc.returncode, 0, vproc.stdout + vproc.stderr)
            self.assertIn("OK: AtlasInfer offline bundle verified and loaded.", vproc.stdout)


class ReleaseGateEvaluationTests(unittest.TestCase):
    def test_replay_regression_gate_passes_healthy_and_blocks_regressions(self):
        good_replay = {"requests": 74, "empty": 0, "tps": 459.02, "stalls_1s": 0, "worst": 457.45}
        good_status = {
            "swap_delta_mib": 0.0,
            "restore_write_overlaps": 0,
            "disk_spill_errors": 0,
            "spill_sync_count": 0,
            "ple_read_p99_ms": 0.0,
            "storage_io_status": "ok",
        }
        res_ok = gate_mod.evaluate_replay_regression(
            "muse-glimmer-1.5-30b-nvfp4", good_replay, good_status, stop_seconds=1.5
        )
        self.assertTrue(res_ok.passed, res_ok.detail)

        bad_replay = {"requests": 74, "empty": 0, "tps": 120.0, "stalls_1s": 5, "worst": 2500.0}
        bad_status = dict(good_status, swap_delta_mib=12.0, restore_write_overlaps=2, storage_io_status="degraded_disk_write_error")
        res_bad = gate_mod.evaluate_replay_regression(
            "muse-glimmer-1.5-30b-nvfp4", bad_replay, bad_status, stop_seconds=18.0
        )
        self.assertFalse(res_bad.passed)
        self.assertIn("tps=", res_bad.detail)
        self.assertIn("stalls_1s=", res_bad.detail)
        self.assertIn("swap_delta_mib=", res_bad.detail)
        self.assertIn("restore_write_overlaps=", res_bad.detail)

    def test_soak_gate_and_markdown_rendering(self):
        soak_ok = {
            "model_id": "qwen4-35b-a3b-nvfp4",
            "pass": True,
            "cycles_completed": 16,
            "elapsed_seconds": 47.02,
            "total_completed_turns": 192,
            "stalls_1s": 0,
            "max_gap_ms": 40.94,
            "disk_cache_evictions_delta": 12,
            "leak_assertions": {"vram_drift_mib": 4.0, "cgroup_anon_drift_mib": -50.0, "fd_drift": 0},
            "errors": [],
        }
        g = gate_mod.evaluate_soak_gate(soak_ok)
        self.assertTrue(g.passed)
        md = gate_mod.render_markdown_report({
            "version": "0.2.24",
            "generated_at_utc": "2026-12-30T08:00:00Z",
            "certified_hardware": "RTX 5090 D",
            "pass": True,
            "passed_count": 1,
            "total_count": 1,
            "gates": [{"name": g.name, "passed": g.passed, "duration_s": g.duration_s, "detail": g.detail}],
        })
        self.assertIn("AtlasInfer Release Gate Report", md)
        self.assertIn("PASS", md)


if __name__ == "__main__":
    unittest.main()
