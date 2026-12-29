"""Unit test enforcing AtlasInfer automated architecture guardrails (v0.2.18+)."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class ArchitectureGuardTest(unittest.TestCase):
    def test_architecture_guardrails_pass(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_architecture.py")],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Architecture guardrail failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("PASS: all AtlasInfer architecture guardrails satisfied.", proc.stdout)


if __name__ == "__main__":
    unittest.main()
