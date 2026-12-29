"""Check the shipped profile, version policy and replay failure conditions."""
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
        for path in ("scripts/build-image.sh", "scripts/run-container.sh", "scripts/qwen4-35b.sh",
                     "compose.yaml", "README.md", "tests/atlas/conftest.py"):
            with self.subTest(path=path):
                self.assertIn(f"atlasinfer:qwen4-35b-{version}-sm120a", (ROOT / path).read_text())

    def test_digest_order_and_missing_results(self):
        ref = dict(requests=2, empty=0, hashes=["a", "b"])
        self.assertEqual(differences(ref, ref), 0)
        self.assertEqual(differences(ref, dict(hashes=["b", "a"])), 2)
        self.assertEqual(differences(ref, dict(hashes=["a"])), 1)
        with self.assertRaises(ValueError):
            differences(dict(ref, empty=1), ref)

    def test_launcher_policy(self):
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
                    self.assertEqual(args[args.index("--kv-dtype") + 1], "rk8v4")
                    self.assertEqual(args[args.index("--tier-planner") + 1], "quartet-cost-aware")
                    self.assertEqual("--disk-kv-path" in args, profile in ("persistent", "desktop"))
                    self.assertEqual("--disk-kv-restore" in args, profile in ("persistent", "desktop"))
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
                        self.assertEqual(args[args.index("--host-cache-max-mib") + 1], "2048")
                        self.assertEqual(args[args.index("--host-cache-reserve-mib") + 1], "6144")
            override_env = dict(env, ATLASINFER_PROFILE="persistent", ATLASINFER_KV_DTYPE="nvfp4",
                                ATLASINFER_TIER_PLANNER="lru-uniform",
                                ATLASINFER_HOST_CACHE_MIB="1024")
            proc = subprocess.run(["bash", ROOT / "scripts/qwen4-35b.sh"], env=override_env,
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            override_args = proc.stdout.splitlines()
            self.assertEqual(override_args[override_args.index("--kv-dtype") + 1], "nvfp4")
            self.assertEqual(override_args[override_args.index("--tier-planner") + 1], "lru-uniform")
            self.assertEqual(override_args[override_args.index("--host-cache-mib") + 1], "1024")
            self.assertNotIn("--host-cache-max-mib", override_args)
            bad_cache = subprocess.run(
                ["bash", ROOT / "scripts/qwen4-35b.sh"],
                env=dict(env, ATLASINFER_PROFILE="persistent", ATLASINFER_HOST_CACHE_MIB="0"),
                text=True, capture_output=True,
            )
            self.assertNotEqual(bad_cache.returncode, 0)
