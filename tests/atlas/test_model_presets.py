"""Offline tests for AtlasInfer long-context per-model presets, 3-tier RAM planner, and AtlasFabric exporter."""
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

    def test_all_builtin_presets_are_long_context_coding_agent_only(self):
        all_presets = self.catalog["presets"]
        self.assertEqual(len(all_presets), 8)
        for p in all_presets:
            ctx = p["tuning"]["max-context"]
            self.assertIn(
                ctx,
                (262144, 524288, 1048576),
                f"{p['preset_id']} has non-Coding-Agent short context {ctx}",
            )
            self.assertEqual(p["tuning"]["disk-kv-gib"], 64)
            self.assertEqual(p["verification"]["swap_delta_mib"], 0.0)

    def test_each_model_defines_independent_scenarios_and_architecture_params(self):
        muse_m = self.catalog["models"]["muse-glimmer-1.5-30b-nvfp4"]
        qwen_m = self.catalog["models"]["qwen4-35b-a3b-nvfp4"]
        muse_scenarios = set(muse_m["scenarios"].keys())
        qwen_scenarios = set(qwen_m["scenarios"].keys())
        self.assertEqual(len(muse_scenarios), 4)
        self.assertEqual(len(qwen_scenarios), 4)
        self.assertEqual(muse_scenarios & qwen_scenarios, set(), "Model scenarios must be independently defined")

        muse_p, _ = presets.get_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4")
        qwen_p, _ = presets.get_preset(self.catalog, "qwen4-35b-a3b-nvfp4")
        self.assertEqual(muse_p["preset_id"], "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6")
        self.assertEqual(qwen_p["preset_id"], "qwen4-35b-a3b-nvfp4/workstation-512k-c6")

        # Muse uses nvfp4 + kv-page-budget (and spec=none for BS=16, prefill-chunk=512 for 1M BS=2)
        muse_swarm, _ = presets.get_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4/swarm-256k-c16")
        self.assertEqual(muse_swarm["tuning"]["max-concurrency"], 16)
        self.assertEqual(muse_swarm["tuning"]["spec"], "none")
        self.assertEqual(muse_swarm["tuning"]["kv-page-budget"], 8192)

        muse_1m, _ = presets.get_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4/monorepo-1m-c2")
        self.assertEqual(muse_1m["tuning"]["max-context"], 1048576)
        self.assertEqual(muse_1m["tuning"]["prefill-chunk"], 2048)
        self.assertEqual(muse_1m["tuning"]["kv-page-budget"], 7680)

        # Qwen4 uses rk8v4 + kv-resident + qsa-indexer-dtype (BS=12 zero-swap 256K swarm, BS=4/6 512K, BS=2 1M)
        qwen_swarm, _ = presets.get_preset(self.catalog, "qwen4-35b-a3b-nvfp4/swarm-256k-c12")
        self.assertEqual(qwen_swarm["tuning"]["max-concurrency"], 12)
        self.assertEqual(qwen_swarm["tuning"]["kv-resident"], 2048)
        self.assertEqual(qwen_swarm["tuning"]["qsa-indexer-dtype"], "int8")
        self.assertNotIn("kv-page-budget", qwen_swarm["tuning"])

    def test_cross_model_capability_and_dflash2_bs_limit_enforced(self):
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

        # Muse BS=16 without spec=none must be rejected (DFlash2 cap is BS <= 8)
        errs_dflash = presets.validate_tuning_for_model(
            {"kv-dtype": "nvfp4", "max-concurrency": 16, "max-context": 262144},
            muse_m,
            allowed_keys=allowed,
            forbidden_keys=forbidden,
        )
        self.assertTrue(any("DFlash2" in e for e in errs_dflash))

        errs_qwen = presets.validate_tuning_for_model(
            {"kv-dtype": "rk8v4", "kv-page-budget": 6656, "nvfp4-w4a16": True, "vision": True},
            qwen_m,
            allowed_keys=allowed,
            forbidden_keys=forbidden,
        )
        self.assertTrue(any("kv-page-budget" in e for e in errs_qwen))
        self.assertTrue(any("nvfp4-w4a16" in e for e in errs_qwen))
        self.assertTrue(any("vision" in e for e in errs_qwen))

    def test_vision_overlay_opt_in_and_fail_closed_gate(self):
        # Muse 1.5 includes builtin 'vision' -> opt-in overlay succeeds with +268 MiB VRAM accounting
        for pid in (
            "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6",
            "muse-glimmer-1.5-30b-nvfp4/monorepo-1m-c2",
        ):
            base = presets.plan_preset(self.catalog, pid, host_ram_gib=64)
            vl = presets.plan_preset(self.catalog, pid, host_ram_gib=64, vision=True, vision_residency="overlay")
            self.assertTrue(vl["ok"], f"{pid} --vision failed: {vl['blocking_errors']}")
            self.assertTrue(vl["tuning"]["vision"])
            self.assertEqual(vl["tuning"]["vision-residency"], "overlay")
            self.assertEqual(vl["sizing"]["vision_vram_overhead_mib"], 400)
            self.assertEqual(vl["sizing"]["estimated_vram_mib"], base["sizing"]["estimated_vram_mib"] + 400)

        # Qwen4 artifact lacks 'vision' component -> must fail-closed
        qwen_vl = presets.plan_preset(
            self.catalog, "qwen4-35b-a3b-nvfp4/workstation-512k-c6", host_ram_gib=64, vision=True
        )
        self.assertFalse(qwen_vl["ok"])
        self.assertTrue(any("vision" in e for e in qwen_vl["blocking_errors"]))

        script = str(REPO_ROOT / "scripts" / "atlasfabric.py")
        ok_proc = subprocess.run(
            [sys.executable, script, "preset", "plan", "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6",
             "--vision", "--ram-gib", "64", "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
        self.assertTrue(json.loads(ok_proc.stdout)["tuning"]["vision"])

        fail_proc = subprocess.run(
            [sys.executable, script, "preset", "plan", "qwen4-35b-a3b-nvfp4/workstation-512k-c6",
             "--vision", "--ram-gib", "64", "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(fail_proc.returncode, 2)
        self.assertFalse(json.loads(fail_proc.stdout)["ok"])

    def test_forbidden_secret_and_network_keys_are_rejected(self):
        allowed = set(self.catalog["allowed_tuning_keys"])
        forbidden = set(self.catalog["forbidden_keys"])
        muse_m = self.catalog["models"]["muse-glimmer-1.5-30b-nvfp4"]

        for bad_key in ("admin-token", "api-key", "host", "port", "admin-port", "model"):
            errs = presets.validate_tuning_for_model(
                {"kv-dtype": "nvfp4", bad_key: "bad"},
                muse_m,
                allowed_keys=allowed,
                forbidden_keys=forbidden,
            )
            self.assertTrue(
                any("forbidden key" in e and bad_key in e for e in errs),
                f"Expected forbidden error for {bad_key}, got {errs}",
            )

    def test_three_tier_ram_sizing_across_long_context_tiers(self):
        # 64 GiB workstation: Muse gets 16 GiB RAM hot KV across all 4 tiers
        for pid in (
            "muse-glimmer-1.5-30b-nvfp4/swarm-256k-c16",
            "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c6",
            "muse-glimmer-1.5-30b-nvfp4/workstation-512k-c8",
            "muse-glimmer-1.5-30b-nvfp4/monorepo-1m-c2",
        ):
            plan = presets.plan_preset(self.catalog, pid, host_ram_gib=64)
            self.assertTrue(plan["ok"], f"{pid} failed: {plan['blocking_errors']}")
            self.assertEqual(plan["tuning"]["host-cache-mib"], 16384)

        # 64 GiB workstation: Qwen4 gets 16 GiB for 2.1M tiers (512K C4, 1M C2) and 8 GiB for 3.15M tiers (512K C6, 256K C12)
        for pid, expected_mib in (
            ("qwen4-35b-a3b-nvfp4/workstation-512k-c4", 16384),
            ("qwen4-35b-a3b-nvfp4/monorepo-1m-c2", 16384),
            ("qwen4-35b-a3b-nvfp4/workstation-512k-c6", 8192),
            ("qwen4-35b-a3b-nvfp4/swarm-256k-c12", 8192),
        ):
            plan = presets.plan_preset(self.catalog, pid, host_ram_gib=64)
            self.assertTrue(plan["ok"], f"{pid} failed: {plan['blocking_errors']}")
            self.assertEqual(plan["tuning"]["host-cache-mib"], expected_mib)

        # 32 GiB RAM host: Qwen4 3.15M streamed KV (24.5 GiB) must fail-closed
        qwen_32_fail = presets.plan_preset(self.catalog, "qwen4-35b-a3b-nvfp4/workstation-512k-c6", host_ram_gib=32)
        self.assertFalse(qwen_32_fail["ok"])
        self.assertTrue(any("insufficient" in e for e in qwen_32_fail["blocking_errors"]))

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
        plan = presets.plan_preset(self.catalog, "muse-glimmer-1.5-30b-nvfp4/monorepo-1m-c2", host_ram_gib=64)
        payload = presets.build_atlasfabric_engine_spec(
            self.catalog,
            plan,
            engine_id="atlasinfer-muse",
            model_path="/models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer",
            tuning_conf_host_path="/home/user/.config/atlasinfer/muse-1m-c2.conf",
            cache_dir="/home/user/.cache/atlasinfer/muse-glimmer-1.5",
            gpu_uuid="GPU-00000000-0000-0000-0000-000000000001",
            data_port=18090,
            admin_port=18091,
        )
        spec = payload["spec"]
        self.assertEqual(spec["managed_adapter"], "atlasinfer")
        self.assertEqual(spec["gpu_role"], "exclusive")
        self.assertEqual(spec["params"]["ctx_size"], 1048576)
        self.assertEqual(spec["env"], {"ATLASINFER_SECRET_CONFIG": "/run/atlasinfer/tuning.conf"})
        self.assertNotIn("ATLASINFER_ADMIN_TOKEN", spec["env"])
        self.assertEqual(len(spec["volumes"]), 2)

        script = str(REPO_ROOT / "scripts" / "atlasfabric.py")
        for args in (
            ["preset", "validate"],
            ["preset", "list", "--json"],
            ["preset", "show", "qwen4-35b-a3b-nvfp4", "--json"],
            ["preset", "plan", "muse-glimmer-1.5-30b-nvfp4/monorepo-1m-c2", "--ram-gib", "64", "--json"],
        ):
            proc = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"CLI failed for {args}: {proc.stderr}\n{proc.stdout}")
            if "--json" in args:
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed)


if __name__ == "__main__":
    unittest.main()
