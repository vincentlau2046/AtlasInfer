"""Offline unit tests for atlasinfer-doctor, atlasinfer-support-bundle, and soak_commercial."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import resource
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


doctor = _load_module("atlasinfer_doctor", "scripts/atlasinfer-doctor.py")
bundle = _load_module("atlasinfer_support_bundle", "scripts/atlasinfer-support-bundle.py")
soak = _load_module("atlasinfer_soak_commercial", "bench/atlas/soak_commercial.py")


class DoctorTests(unittest.TestCase):
    def _make_model_dir(
        self,
        base: Path,
        filenames: list[str],
        write_sums: bool = True,
        magic: bytes = doctor.NINFER_V3_MAGIC,
    ) -> Path:
        d = base / "models"
        d.mkdir(parents=True, exist_ok=True)
        lines = []
        for fn in filenames:
            p = d / fn
            payload = magic + b"\x00" * 1024
            p.write_bytes(payload)
            lines.append(f"{hashlib.sha256(payload).hexdigest()}  {fn}\n")
        if write_sums:
            (d / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
        return d

    def _healthy_env(self, cg_path: Path, same_dev: bool = False):
        def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
            if cmd[0] == "nvidia-smi":
                return 0, "0, NVIDIA GeForce RTX 5090 D, 12.0, 32607, 31000, 570.124.06", ""
            if cmd[:2] == ["docker", "info"]:
                return 0, "28.1.1|map[nvidia:{} runc:{}]|2", ""
            if cmd[:3] == ["docker", "image", "inspect"]:
                return 0, "sha256:deadbeef1234567890abcdef|587202560", ""
            return 1, "", "unexpected cmd"

        return doctor.ProbeEnv(
            system="Linux",
            machine="x86_64",
            run_cmd=run_cmd,
            port_free=lambda _h, _p: True,
            disk_usage=lambda _p: (1000 * 1024**3, 200 * 1024**3, 800 * 1024**3),
            stat_dev=lambda p: 100 if same_dev else (100 if "models" in str(p) else 200),
            cgroup_v2_path=cg_path,
            memlock_limit=lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        )

    def test_doctor_all_pass_with_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cg = root / "cgroup.controllers"
            cg.write_text("memory cpu\n")
            muse_dir = self._make_model_dir(
                root / "muse",
                ["Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer"],
                magic=doctor.NINFER_V4_MAGIC,
            )
            cache_dir = root / "cache"
            cache_dir.mkdir()
            report = doctor.run_doctor(
                models=["muse"],
                gpu_id=0,
                image="atlasinfer:0.2.23-sm120a",
                data_port=18090,
                admin_port=18091,
                disk_kv_gib=32,
                model_dirs={"muse": muse_dir, "qwen4": root / "qwen4"},
                cache_dirs={"muse": cache_dir, "qwen4": cache_dir},
                verify_sha256=True,
                allow_small_artifacts=True,
                env=self._healthy_env(cg),
                version="0.2.23",
            )
            self.assertEqual(report["overall"], "ready")
            self.assertEqual(report["summary"]["fail"], 0)
            self.assertEqual(report["summary"]["warn"], 0)
            self.assertIn("READY", doctor.format_human(report))

    def test_doctor_warns_same_disk_for_qwen4_ple_and_blocks_bad_magic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cg = root / "cgroup.controllers"
            cg.write_text("memory\n")
            qdir = self._make_model_dir(
                root / "qwen4",
                ["qwen4-35b-a3b-nvfp4.ninfer", "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"],
            )
            cache_dir = root / "cache"
            cache_dir.mkdir()
            report = doctor.run_doctor(
                models=["qwen4"],
                gpu_id=0,
                image="atlasinfer:0.2.23-sm120a",
                data_port=18090,
                admin_port=18091,
                disk_kv_gib=32,
                model_dirs={"muse": root / "muse", "qwen4": qdir},
                cache_dirs={"muse": cache_dir, "qwen4": cache_dir},
                verify_sha256=True,
                allow_small_artifacts=True,
                env=self._healthy_env(cg, same_dev=True),
                version="0.2.23",
            )
            self.assertEqual(report["overall"], "warnings")
            storage_chk = next(c for c in report["checks"] if c["id"] == "storage_qwen4")
            self.assertEqual(storage_chk["status"], "warn")
            self.assertTrue(storage_chk["metrics"]["same_block_device"])

            # Corrupt magic header -> blocking fail
            (qdir / "qwen4-35b-a3b-nvfp4.ninfer").write_bytes(b"BADMAGIC12345678")
            bad = doctor.run_doctor(
                models=["qwen4"],
                gpu_id=0,
                image="atlasinfer:0.2.23-sm120a",
                data_port=18090,
                admin_port=18091,
                disk_kv_gib=32,
                model_dirs={"muse": root / "muse", "qwen4": qdir},
                cache_dirs={"muse": cache_dir, "qwen4": cache_dir},
                verify_sha256=False,
                allow_small_artifacts=True,
                env=self._healthy_env(cg, same_dev=False),
                version="0.2.23",
            )
            self.assertEqual(bad["overall"], "blocked")
            art_chk = next(c for c in bad["checks"] if c["id"] == "artifacts_qwen4")
            self.assertEqual(art_chk["status"], "fail")


class SupportBundleRedactionTests(unittest.TestCase):
    def test_bundle_redacts_secrets_tokens_uuids_and_usernames(self):
        canaries = [
            "SUPER_SECRET_ADMIN_TOKEN_998877",
            "sk-ant-secretcanary1234567890",
            "GPU-12345678-90ab-cdef-1234-567890abcdef",
            "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz012345",
            "hf_SecretHuggingFaceToken9999",
            "mysecretuser42",
        ]

        def fake_http(url: str, _timeout: float) -> tuple[int, str]:
            if url.endswith("/v1/status"):
                return 200, json.dumps({"state": "L0_ACTIVE", "disk_spill_errors": 0})
            if url.endswith("/debug/config"):
                return 200, json.dumps({
                    "admin_token_configured": True,
                    "api_key": canaries[1],
                    "note": f"Authorization: Bearer {canaries[0]}",
                })
            return 200, "ok"

        def fake_cmd(cmd: list[str]) -> tuple[int, str, str]:
            if cmd[0] == "nvidia-smi":
                return 0, f"0, RTX 5090 D, {canaries[2]}\n", ""
            if cmd[:2] == ["docker", "inspect"]:
                inspect_payload = [{
                    "Config": {
                        "Env": [
                            f"ATLASINFER_ADMIN_TOKEN={canaries[0]}",
                            f"HF_TOKEN={canaries[4]}",
                            f"HOME=/home/{canaries[5]}",
                            "ATLASINFER_PROFILE=balanced",
                        ],
                        "Cmd": [
                            "atlasinfer-serve",
                            "/models/m.ninfer",
                            "--admin-token",
                            canaries[0],
                            f"--api-key={canaries[1]}",
                        ],
                    },
                    "Args": ["--admin-token", canaries[0]],
                }]
                return 0, json.dumps(inspect_payload), ""
            if cmd[:2] == ["docker", "logs"]:
                return (
                    0,
                    f"INFO started /home/{canaries[5]}/models\n"
                    f"WARN header x-api-key: {canaries[3]}\n"
                    f"INFO uuid {canaries[2]}\n",
                    "",
                )
            return 0, "{}", ""

        with tempfile.TemporaryDirectory() as tmp:
            out_tar = Path(tmp) / "support.tar.gz"
            res = bundle.collect_support_bundle(
                output_path=out_tar,
                admin_url="http://127.0.0.1:18091",
                data_url="http://127.0.0.1:18090",
                container="atlasinfer-test",
                http_get=fake_http,
                run_cmd=fake_cmd,
                extra_doctor_json=json.dumps({"overall": "ready", "host": f"/home/{canaries[5]}"}),
            )
            self.assertTrue(out_tar.is_file())
            self.assertGreaterEqual(res["file_count"], 12)
            with tarfile.open(out_tar, "r:gz") as tf:
                names = tf.getnames()
                self.assertTrue(any(n.endswith("/manifest.json") for n in names))
                self.assertTrue(any(n.endswith("/container/inspect.json") for n in names))
                for member in tf.getmembers():
                    f = tf.extractfile(member)
                    assert f is not None
                    content = f.read().decode("utf-8")
                    for canary in canaries:
                        self.assertNotIn(
                            canary,
                            content,
                            f"Canary secret {canary!r} leaked into {member.name}!",
                        )
                # Ensure non-secret fields remain intact
                inspect_member = next(m for m in tf.getmembers() if m.name.endswith("/container/inspect.json"))
                inspect_txt = tf.extractfile(inspect_member).read().decode("utf-8")
                self.assertIn("ATLASINFER_PROFILE=balanced", inspect_txt)
                self.assertIn("[REDACTED]", inspect_txt)


class SoakLeakAssertionTests(unittest.TestCase):
    def test_flat_samples_pass_and_leaking_samples_fail(self):
        flat = [
            {"vram_used_mib": 25000, "cgroup_anon_mib": 1500, "host_cache_budget_mib": 8192, "swap_delta_mib": 0.0, "fd_count": 48, "disk_cache_used_mib": 500, "disk_cache_budget_mib": 32768, "disk_spill_errors": 0},
            {"vram_used_mib": 25500, "cgroup_anon_mib": 5200, "host_cache_budget_mib": 8192, "swap_delta_mib": 0.0, "fd_count": 50, "disk_cache_used_mib": 900, "disk_cache_budget_mib": 32768, "disk_spill_errors": 0},
            {"vram_used_mib": 25500, "cgroup_anon_mib": 9400, "host_cache_budget_mib": 8192, "swap_delta_mib": 0.0, "fd_count": 50, "disk_cache_used_mib": 910, "disk_cache_budget_mib": 32768, "disk_spill_errors": 0},
            {"vram_used_mib": 25510, "cgroup_anon_mib": 9480, "host_cache_budget_mib": 8192, "swap_delta_mib": 0.0, "fd_count": 50, "disk_cache_used_mib": 920, "disk_cache_budget_mib": 32768, "disk_spill_errors": 0},
        ]
        res_ok = soak.evaluate_leak_assertions(flat)
        self.assertTrue(res_ok["ok"])

        leaking = list(flat[:-1]) + [
            {"vram_used_mib": 26200, "cgroup_anon_mib": 10200, "host_cache_budget_mib": 8192, "swap_delta_mib": 0.0, "fd_count": 90, "disk_cache_used_mib": 920, "disk_cache_budget_mib": 32768, "disk_spill_errors": 1},
        ]
        res_bad = soak.evaluate_leak_assertions(leaking)
        self.assertFalse(res_bad["ok"])
        self.assertFalse(res_bad["vram_flat"])
        self.assertFalse(res_bad["cgroup_anon_flat"])
        self.assertFalse(res_bad["fd_flat"])
        self.assertFalse(res_bad["zero_spill_errors"])


if __name__ == "__main__":
    unittest.main()
