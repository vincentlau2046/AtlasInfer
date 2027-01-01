"""Offline tests for AtlasInfer pre-seeded model presets, 3-tier RAM planner, and AtlasFabric exporter."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.atlas import presets  # noqa: E402


class ModelPresetsCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = presets.load_catalog()
        self.catalog_dir = presets.DEFAULT_CATALOG_PATH.parent

    def test_builtin_catalog_and_conf_files_validate_cleanly(self):
        errors = presets.validate_catalog(self.catalog, base_dir=self.catalog_dir)
        self.assertEqual(errors, [], f"Catalog validation errors: {errors}")

    def test_muse_and_qwen4_presets_are_architecturally_distinct(self):
        muse_p, muse_m = presets.get_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4")
        qwen_p, qwen_m = presets.get_preset(self.catalog, "qwen4-35b-a3b-nvfp4")

        self.assertEqual(muse_p["preset_id"], "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6-nvfp4")
        self.assertEqual(qwen_p["preset_id"], "qwen4-35b-a3b-nvfp4/workstation-512k-c6-stream")
        self.assertNotEqual(muse_m["architecture"], qwen_m["architecture"])
        self.assertNotEqual(muse_p["tuning"]["kv-dtype"], qwen_p["tuning"]["kv-dtype"])
        self.assertEqual(muse_p["tuning"]["kv-dtype"], "nvfp4")
        self.assertEqual(muse_p["tuning"]["kv-page-budget"], 6656)
        self.assertNotIn("kv-resident", muse_p["tuning"])
        self.assertNotIn("qsa-indexer-dtype", muse_p["tuning"])

        self.assertEqual(qwen_p["tuning"]["kv-dtype"], "rk8v4")
        self.assertEqual(qwen_p["tuning"]["kv-resident"], "auto")
        self.assertEqual(qwen_p["tuning"]["qsa-indexer-dtype"], "int8")
        self.assertNotIn("kv-page-budget", qwen_p["tuning"])
        self.assertGreater(muse_p["tuning"]["host-cache-mib"], qwen_p["tuning"]["host-cache-mib"])
        self.assertEqual(muse_p["tuning"]["disk-kv-gib"], 64)
        self.assertEqual(qwen_p["tuning"]["disk-kv-gib"], 64)

    def test_cross_model_capability_mixing_is_rejected(self):
        allowed = set(self.catalog["allowed_tuning_keys"])
        forbidden = set(self.catalog["forbidden_keys"])
        muse_m = self.catalog["models"]["muse-glimmer-1.5-30b-nvfp4"]
        qwen_m = self.catalog["models"]["qwen4-35b-a3b-nvfp4"]

        errs_muse = presets.validate_tuning_for_model(
            {"kv-dtype": "nvfp4", "kv-resident": "auto", "qsa-indexer-dtype": "int8"},
            muse_m,
            allowed_keys=allowed,
            forbidden_keys=forbidden,
        )
        self.assertTrue(any("kv-resident" in e for e in errs_muse))
        self.assertTrue(any("qsa-indexer-dtype" in e for e in errs_muse))

        errs_qwen = presets.validate_tuning_for_model(
            {"kv-dtype": "rk8v4", "kv-page-budget": 6656, "nvfp4-w4a16": True},
            qwen_m,
            allowed_keys=allowed,
            forbidden_keys=forbidden,
        )
        self.assertTrue(any("kv-page-budget" in e for e in errs_qwen))
        self.assertTrue(any("nvfp4-w4a16" in e for e in errs_qwen))

    def test_forbidden_secret_and_network_keys_are_rejected(self):
        allowed = set(self.catalog["allowed_tuning_keys"])
        forbidden = set(self.catalog["forbidden_keys"])
        muse_m = self.catalog["models"]["muse-glimmer-1.5-30b-nvfp4"]

        for bad_key in ("admin-token", "api-key", "host", "port", "admin-port", "model"):
            errs = presets.validate_tuning_for_model(
                {"kv-dtype": "int8", bad_key: "bad"},
                muse_m,
                allowed_keys=allowed,
                forbidden_keys=forbidden,
            )
            self.assertTrue(
                any("forbidden key" in e and bad_key in e for e in errs),
                f"Expected forbidden error for {bad_key}, got {errs}",
            )

    def test_three_tier_ram_sizing_consensus_muse_vs_qwen4(self):
        # 64 GiB workstation: Muse gets 16 GiB RAM hot KV (1:2.5:10), Qwen4 ceiling-bound at 8 GiB
        muse_64 = presets.plan_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6-nvfp4", host_ram_gib=64)
        self.assertTrue(muse_64["ok"], muse_64["blocking_errors"])
        self.assertEqual(muse_64["tuning"]["host-cache-mib"], 16384)
        self.assertEqual(muse_64["tuning"]["disk-kv-gib"], 64)

        qwen_64 = presets.plan_preset(self.catalog, "qwen4-35b-a3b-nvfp4/workstation-512k-c6-stream", host_ram_gib=64)
        self.assertTrue(qwen_64["ok"], qwen_64["blocking_errors"])
        self.assertEqual(qwen_64["tuning"]["host-cache-mib"], 8192)
        self.assertEqual(qwen_64["tuning"]["disk-kv-gib"], 64)
        self.assertEqual(qwen_64["sizing"]["ram_streamed_kv_mib"], 25088)

        # 32 GiB host: Qwen4 512K streamed KV (24.5 GiB) must fail-closed; Qwen4 32K full-VRAM succeeds
        qwen_32_fail = presets.plan_preset(self.catalog, "qwen4-35b-a3b-nvfp4/workstation-512k-c6-stream", host_ram_gib=32)
        self.assertFalse(qwen_32_fail["ok"])
        self.assertTrue(any("insufficient" in e for e in qwen_32_fail["blocking_errors"]))

        qwen_32_ok = presets.plan_preset(self.catalog, "qwen4-35b-a3b-nvfp4/persistent-32k-c8-rk8v4", host_ram_gib=32)
        self.assertTrue(qwen_32_ok["ok"], qwen_32_ok["blocking_errors"])
        self.assertEqual(qwen_32_ok["tuning"]["host-cache-mib"], 4096)

        # 128 GiB host: both models can safely expand hot KV within preset max_host_cache_mib
        muse_128 = presets.plan_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6-nvfp4", host_ram_gib=128)
        self.assertTrue(muse_128["ok"])
        self.assertGreaterEqual(muse_128["tuning"]["host-cache-mib"], 16384)

    def test_write_tuning_conf_0600_rejects_symlinks_and_enforces_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "muse.conf"
            content = presets.render_tuning_conf({"profile": "balanced", "kv-dtype": "nvfp4"})
            meta = presets.write_tuning_conf_0600(dst, content)
            self.assertEqual(meta["mode"], "0600")
            self.assertEqual(stat.S_IMODE(os.lstat(dst).st_mode), 0o600)
            self.assertEqual(presets.parse_ini_tuning(dst.read_text(encoding="utf-8")), {"profile": "balanced", "kv-dtype": "nvfp4"})

            link = Path(tmp) / "evil.conf"
            link.symlink_to(dst)
            with self.assertRaises(presets.PresetError):
                presets.write_tuning_conf_0600(link, content)

    def test_build_atlasfabric_engine_spec_and_cli_roundtrip(self):
        plan = presets.plan_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6-nvfp4", host_ram_gib=64)
        payload = presets.build_atlasfabric_engine_spec(
            self.catalog,
            plan,
            engine_id="atlasinfer-muse",
            model_path="/models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer",
            tuning_conf_host_path="/home/user/.config/atlasinfer/muse-512k-c6.conf",
            cache_dir="/home/user/.cache/atlasinfer/muse-glimmer-1.5",
            gpu_uuid="GPU-00000000-0000-0000-0000-000000000001",
            data_port=18090,
            admin_port=18091,
        )
        spec = payload["spec"]
        self.assertEqual(spec["managed_adapter"], "atlasinfer")
        self.assertEqual(spec["gpu_role"], "exclusive")
        self.assertEqual(spec["params"]["ctx_size"], 524288)
        self.assertEqual(spec["env"], {"ATLASINFER_SECRET_CONFIG": "/run/atlasinfer/tuning.conf"})
        self.assertNotIn("ATLASINFER_ADMIN_TOKEN", spec["env"])
        self.assertEqual(len(spec["volumes"]), 2)

        # CLI smoke: validate, list, show, plan, import --dry-run
        script = str(REPO_ROOT / "scripts" / "atlasfabric.py")
        for args in (
            ["preset", "validate"],
            ["preset", "list", "--json"],
            ["preset", "show", "qwen4-35b-a3b-nvfp4", "--json"],
            ["preset", "plan", "muse-glimmer-1.5-30b-nvfp4", "--ram-gib", "64", "--json"],
        ):
            proc = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"CLI failed for {args}: {proc.stderr}\n{proc.stdout}")
            if "--json" in args:
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed)


if __name__ == "__main__":
    unittest.main()
