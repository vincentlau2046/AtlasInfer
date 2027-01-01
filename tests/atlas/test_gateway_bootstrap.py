"""No credentials, upstream sockets or GPU required."""
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from scripts import atlasfabric


class Bootstrap(unittest.TestCase):
    def test_binding_is_local_and_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "af"
            with patch.object(atlasfabric, "verify_server") as verify:
                atlasfabric.initialize(root, 18100)
                verify.assert_called_once_with(18100)
                with self.assertRaises(FileExistsError):
                    atlasfabric.initialize(root, 18101)
            cfg = root / "config"
            binding = json.loads((cfg / "bindings.json").read_text())["bindings"]["atlasinfer"]
            for api in ("openai", "anthropic"):
                self.assertEqual(binding[f"{api}_base_url"], "http://127.0.0.1:18100")
            self.assertEqual(stat.S_IMODE((cfg / "keys.json").stat().st_mode), 0o600)
            entry = json.loads((cfg / "keys.json").read_text())["keys"][0]
            self.assertNotIn("key", entry)
            self.assertEqual(entry["ref"], "keys/local")
            self.assertEqual(stat.S_IMODE((root / "secrets/keys/local").stat().st_mode), 0o600)
            profile = json.loads((cfg / "profiles.json").read_text())["profiles"]["atlasinfer"]
            self.assertEqual(profile["models"], [atlasfabric.MODEL])
            self.assertTrue(profile["default_route"])
            self.assertIsNone(profile["credential_ref"])

    def test_no_root_for_wrong_model_or_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "af"
            for replies in ([{"status": "loading"}],
                            [{"status": "ready"}, {"data": [{"id": "another"}]}]):
                with patch.object(atlasfabric, "request", side_effect=replies):
                    with self.assertRaises(RuntimeError):
                        atlasfabric.initialize(root, 18090)
                self.assertFalse(root.exists())

    def test_partial_stream_never_passes(self):
        answer = {"choices": [{"message": {"content": "34271"}}]}
        truncated = [b'{"choices":[{"delta":{"content":"34271"}}]}']
        with patch.object(atlasfabric, "request", side_effect=[answer, truncated]):
            with self.assertRaises(RuntimeError):
                atlasfabric.smoke(18090, None)

    def test_admin_status_invariants(self):
        healthy = {
            "state": "L0_ACTIVE",
            "model_id": atlasfabric.MODEL,
            "kv_dtype": "rk8v4",
            "tier_planner": "quartet-cost-aware",
            "host_cache_budget_mib": 2048.0,
            "swap_delta_mib": 0.0,
            "host_weight_shadow_mib": 0.02,
            "restore_write_overlaps": 0,
            "ple_read_p99_ms": 1.2,
            "storage_io_status": "ok",
        }
        with patch.object(atlasfabric, "request", return_value=healthy):
            out = atlasfabric.verify_admin_status(18091)
            self.assertEqual(out["state"], "L0_ACTIVE")
        for bad in (
            dict(healthy, state="LOADING"),
            dict(healthy, model_id="other"),
            dict(healthy, swap_delta_mib=1.5),
            dict(healthy, host_weight_shadow_mib=128.0),
            dict(healthy, restore_write_overlaps=1),
        ):
            with patch.object(atlasfabric, "request", return_value=bad):
                with self.assertRaises(RuntimeError):
                    atlasfabric.verify_admin_status(18091)

    def test_muse_glimmer_model_route(self):
        muse_id = "muse-glimmer-1.5-30b-nvfp4"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "af-muse"
            with patch.object(atlasfabric, "verify_server") as verify:
                atlasfabric.initialize(root, 18102, model=muse_id)
                verify.assert_called_once_with(18102, muse_id)
            profile = json.loads((root / "config/profiles.json").read_text())["profiles"]["atlasinfer"]
            self.assertEqual(profile["models"], [muse_id])
        healthy_muse = {
            "state": "L0_ACTIVE",
            "model_id": muse_id,
            "kv_dtype": "int8",
            "tier_planner": "quartet-cost-aware",
            "host_cache_budget_mib": 2048.0,
            "swap_delta_mib": 0.0,
            "host_weight_shadow_mib": 0.0,
            "restore_write_overlaps": 0,
            "ple_read_p99_ms": 0.0,
            "storage_io_status": "ok",
        }
        with patch.object(atlasfabric, "request", return_value=healthy_muse):
            out = atlasfabric.verify_admin_status(18091, model=muse_id)
            self.assertEqual(out["model_id"], muse_id)

    def test_verify_managed_rsi_diagnostics_strict_9_fields(self):
        good = {
            "deployment_id": "ai_muse",
            "runtime_generation": 2,
            "observed_at": "2027-01-01T06:00:00Z",
            "collection_state": "ok",
            "reason_code": None,
            "engine_version": "0.2.27+abc123456",
            "runtime_state": "L0_ACTIVE",
            "served_model": "muse-glimmer-1.5-30b-nvfp4",
            "queue_depth": 0,
        }
        with patch.object(atlasfabric, "request", return_value=good):
            out = atlasfabric.verify_managed_rsi_diagnostics(
                9200, "ai_muse", model="muse-glimmer-1.5-30b-nvfp4"
            )
            self.assertEqual(out["engine_version"], "0.2.27+abc123456")

        # Extra non-whitelist field must be rejected
        with patch.object(atlasfabric, "request", return_value={**good, "admin_token": "leak"}):
            with self.assertRaises(RuntimeError):
                atlasfabric.verify_managed_rsi_diagnostics(9200, "ai_muse")

        # Degraded collection state must be rejected
        with patch.object(
            atlasfabric,
            "request",
            return_value={**good, "collection_state": "stale_generation", "reason_code": "stale_generation"},
        ):
            with self.assertRaises(RuntimeError):
                atlasfabric.verify_managed_rsi_diagnostics(9200, "ai_muse")
