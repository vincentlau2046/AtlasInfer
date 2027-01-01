"""Check the shipped profiles, version policy and replay failure conditions."""
import json
import os
import subprocess
import tempfile
from pathlib import Path
import unittest

from bench.atlas.stream_replay import differences

ROOT = Path(__file__).resolve().parents[2]


class Release(unittest.TestCase):
    def test_version_line_and_image(self):
        version = json.loads((ROOT / "ORIGIN.json").read_text())["version"]
        self.assertRegex(version, r"^0\.2\.\d+$")
        for path in (
            "scripts/build-image.sh",
            "scripts/run-container.sh",
            "scripts/qwen4-35b.sh",
            "scripts/muse-glimmer-1.5.sh",
            "compose.yaml",
            "compose.muse-glimmer.yaml",
            "README.md",
            "tests/atlas/conftest.py",
        ):
            with self.subTest(path=path):
                self.assertIn(f"atlasinfer:{version}-sm120a", (ROOT / path).read_text())

    def test_digest_order_and_missing_results(self):
        ref = dict(requests=2, empty=0, hashes=["a", "b"])
        self.assertEqual(differences(ref, ref), 0)
        self.assertEqual(differences(ref, dict(hashes=["b", "a"])), 2)
        self.assertEqual(differences(ref, dict(hashes=["a"])), 1)
        with self.assertRaises(ValueError):
            differences(dict(ref, empty=1), ref)

    def test_qwen4_launcher_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            models = base / "models"
            models.mkdir()
            for name in ("qwen4-35b-a3b-nvfp4.ninfer", "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"):
                (models / name).write_text("fixture")
            docker = base / "docker"
            docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            docker.chmod(0o700)
            env = dict(PATH=tmp + os.pathsep + os.environ["PATH"], HOME=tmp,
                       ATLASINFER_MODEL_DIR=str(models))
            for profile in ("persistent", "desktop", "fixed", "memory", "typo"):
                with self.subTest(profile=profile):
                    env["ATLASINFER_PROFILE"] = profile
                    proc = subprocess.run(["bash", ROOT / "scripts/qwen4-35b.sh"], env=env,
                                          text=True, capture_output=True)
                    args = proc.stdout.splitlines()
                    if profile == "typo":
                        self.assertNotEqual(proc.returncode, 0)
                        self.assertNotIn("run", args)
                        continue
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertIn("--read-only", args)
                    self.assertIn("--cap-drop=ALL", args)
                    self.assertIn("/tmp:rw,nosuid,nodev,size=256m", args)
                    self.assertEqual(args[args.index("--kv-dtype") + 1], "rk8v4")
                    self.assertEqual(args[args.index("--tier-planner") + 1], "quartet-cost-aware")
                    self.assertEqual("--disk-kv-path" in args, profile in ("persistent", "desktop"))
                    self.assertEqual("--disk-kv-restore" in args, profile in ("persistent", "desktop"))
                    self.assertEqual("--disk-kv-async" in args, profile in ("persistent", "desktop"))
                    if profile in ("persistent", "desktop"):
                        self.assertEqual(args[args.index("--disk-kv-gib") + 1], "32")
                    self.assertEqual("--qwen4-fixed-rows" in args, profile == "fixed")
                    if profile == "desktop":
                        self.assertEqual(args[args.index("--spec") + 1], "mtp")
                        self.assertEqual(args[args.index("--draft-tokens") + 1], "4")
                        self.assertEqual(args[args.index("--lookup-ngram") + 1], "8")
                        self.assertEqual(args[args.index("--think-stitch") + 1], "tool-gap-spec")
                    else:
                        self.assertEqual(args[args.index("--spec") + 1], "none")
                        self.assertNotIn("--think-stitch", args)
                    if profile == "fixed":
                        self.assertEqual(args[args.index("--resting-state-codec") + 1], "fp32")
                        self.assertEqual(args[args.index("--decode-rounds-per-prefill") + 1], "32")
                        self.assertNotIn("--host-cache-mib", args)
                    else:
                        self.assertEqual(args[args.index("--host-cache-mib") + 1], "auto")
                        self.assertEqual(args[args.index("--host-cache-max-mib") + 1], "4096")
                        self.assertEqual(args[args.index("--host-cache-reserve-mib") + 1], "6144")
            override_env = dict(env, ATLASINFER_PROFILE="persistent", ATLASINFER_KV_DTYPE="nvfp4",
                                ATLASINFER_TIER_PLANNER="lru-uniform",
                                ATLASINFER_HOST_CACHE_MIB="1024",
                                ATLASINFER_DISK_KV_GIB="16",
                                ATLASINFER_DISK_KV_WRITE_MIB_S="128",
                                ATLASINFER_ADMIN_TOKEN="tok-test")
            proc = subprocess.run(["bash", ROOT / "scripts/qwen4-35b.sh"], env=override_env,
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            override_args = proc.stdout.splitlines()
            self.assertEqual(override_args[override_args.index("--kv-dtype") + 1], "nvfp4")
            self.assertEqual(override_args[override_args.index("--tier-planner") + 1], "lru-uniform")
            self.assertEqual(override_args[override_args.index("--host-cache-mib") + 1], "1024")
            self.assertEqual(override_args[override_args.index("--disk-kv-gib") + 1], "16")
            self.assertEqual(override_args[override_args.index("--disk-kv-write-mib-s") + 1], "128")
            # Zero-plaintext token invariant: even legacy ATLASINFER_ADMIN_TOKEN must NEVER appear in Docker argv
            self.assertNotIn("--admin-token", override_args)
            self.assertNotIn("tok-test", override_args)
            self.assertEqual(override_args[override_args.index("--config") + 1], "/run/atlasinfer/serve.conf")
            self.assertIn("--profile", override_args)
            self.assertNotIn("--host-cache-max-mib", override_args)
            # Explicit 0600 ATLASINFER_SECRET_CONFIG mounts read-only and rejects permissive files/symlinks
            sec = base / "serve.conf"
            sec.write_text("admin-token = secret-from-file\n", encoding="utf-8")
            sec.chmod(0o600)
            sec_proc = subprocess.run(
                ["bash", ROOT / "scripts/qwen4-35b.sh"],
                env=dict(env, ATLASINFER_PROFILE="persistent", ATLASINFER_SECRET_CONFIG=str(sec)),
                text=True, capture_output=True,
            )
            self.assertEqual(sec_proc.returncode, 0, sec_proc.stderr)
            sec_args = sec_proc.stdout.splitlines()
            self.assertNotIn("secret-from-file", sec_args)
            self.assertEqual(sec_args[sec_args.index("--config") + 1], "/run/atlasinfer/serve.conf")
            self.assertTrue(any("dst=/run/atlasinfer/serve.conf,readonly" in a for a in sec_args))
            sec.chmod(0o644)
            bad_perm = subprocess.run(
                ["bash", ROOT / "scripts/qwen4-35b.sh"],
                env=dict(env, ATLASINFER_PROFILE="persistent", ATLASINFER_SECRET_CONFIG=str(sec)),
                text=True, capture_output=True,
            )
            self.assertNotEqual(bad_perm.returncode, 0)
            for bad_var in ({"ATLASINFER_HOST_CACHE_MIB": "0"}, {"ATLASINFER_DISK_KV_GIB": "0"}):
                bad_run = subprocess.run(
                    ["bash", ROOT / "scripts/qwen4-35b.sh"],
                    env=dict(env, ATLASINFER_PROFILE="persistent", **bad_var),
                    text=True, capture_output=True,
                )
                self.assertNotEqual(bad_run.returncode, 0)

    def test_muse_glimmer_launcher_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            models = base / "models"
            models.mkdir()
            (models / "Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer").write_text("fixture")
            docker = base / "docker"
            docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            docker.chmod(0o700)
            env = dict(PATH=tmp + os.pathsep + os.environ["PATH"], HOME=tmp,
                       ATLASINFER_MODEL_DIR=str(models))
            for profile in ("balanced", "desktop", "longctx", "exact", "typo"):
                with self.subTest(profile=profile):
                    env["ATLASINFER_PROFILE"] = profile
                    proc = subprocess.run(["bash", ROOT / "scripts/muse-glimmer-1.5.sh"], env=env,
                                          text=True, capture_output=True)
                    args = proc.stdout.splitlines()
                    if profile == "typo":
                        self.assertNotEqual(proc.returncode, 0)
                        self.assertNotIn("run", args)
                        continue
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertIn("--read-only", args)
                    self.assertIn("--cap-drop=ALL", args)
                    self.assertIn("/tmp:rw,nosuid,nodev,size=256m", args)
                    self.assertEqual(args[args.index("--model-id") + 1], "muse-glimmer-1.5-30b-nvfp4")
                    self.assertEqual(args[args.index("--host-weight-policy") + 1], "evict")
                    self.assertEqual(args[args.index("--tier-planner") + 1], "quartet-cost-aware")
                    self.assertIn("--recover-invariant-failures", args)
                    self.assertEqual(args[args.index("--spec") + 1], "dflash2")
                    self.assertEqual(args[args.index("--draft-tokens") + 1], "7")
                    self.assertEqual(args[args.index("--host-cache-mib") + 1], "auto")
                    self.assertEqual(args[args.index("--host-cache-max-mib") + 1], "8192")
                    self.assertEqual(args[args.index("--host-cache-reserve-mib") + 1], "8192")
                    self.assertNotIn("--vision", args)
                    if profile == "balanced":
                        self.assertEqual(args[args.index("--kv-dtype") + 1], "int8")
                        self.assertEqual(args[args.index("--max-context") + 1], "65536")
                        self.assertEqual(args[args.index("--max-concurrency") + 1], "8")
                        self.assertEqual(args[args.index("--disk-kv-gib") + 1], "32")
                        self.assertNotIn("--think-stitch", args)
                        self.assertIn("--disk-kv-restore", args)
                        self.assertIn("--disk-kv-async", args)
                    elif profile == "desktop":
                        self.assertEqual(args[args.index("--kv-dtype") + 1], "int8")
                        self.assertEqual(args[args.index("--think-stitch") + 1], "tool-gap-spec")
                        self.assertEqual(args[args.index("--disk-kv-gib") + 1], "32")
                        self.assertIn("--disk-kv-restore", args)
                        self.assertIn("--disk-kv-async", args)
                    elif profile == "longctx":
                        self.assertEqual(args[args.index("--kv-dtype") + 1], "k8v4")
                        self.assertEqual(args[args.index("--max-context") + 1], "131072")
                        self.assertEqual(args[args.index("--max-concurrency") + 1], "4")
                        self.assertEqual(args[args.index("--disk-kv-gib") + 1], "32")
                        self.assertIn("--disk-kv-restore", args)
                        self.assertIn("--disk-kv-async", args)
                    elif profile == "exact":
                        self.assertEqual(args[args.index("--kv-dtype") + 1], "bf16")
                        self.assertEqual(args[args.index("--max-concurrency") + 1], "1")
                        self.assertIn("--nvfp4-w4a16", args)
                        self.assertIn("--draft-gemv-order", args)
                        self.assertNotIn("--disk-kv-restore", args)
                        self.assertNotIn("--disk-kv-async", args)
            vis_env = dict(env, ATLASINFER_PROFILE="balanced", ATLASINFER_VISION="1",
                           ATLASINFER_VISION_RESIDENCY="resident")
            vis_proc = subprocess.run(["bash", ROOT / "scripts/muse-glimmer-1.5.sh"], env=vis_env,
                                      text=True, capture_output=True)
            self.assertEqual(vis_proc.returncode, 0, vis_proc.stderr)
            vis_args = vis_proc.stdout.splitlines()
            self.assertIn("--vision", vis_args)
            self.assertEqual(vis_args[vis_args.index("--vision-residency") + 1], "resident")
            bad_vis = subprocess.run(
                ["bash", ROOT / "scripts/muse-glimmer-1.5.sh"],
                env=dict(env, ATLASINFER_PROFILE="balanced", ATLASINFER_VISION="2"),
                text=True, capture_output=True,
            )
            self.assertNotEqual(bad_vis.returncode, 0)
