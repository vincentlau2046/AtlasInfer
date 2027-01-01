#!/usr/bin/env python3
"""AtlasInfer Automated Commercial Release Gate (RTX 5090 / 5090 D sm_120a).

Runs deterministic offline + optional live GPU qualification gates and writes a
machine-readable release_report.json plus human-readable Markdown summary card:
  - Offline gates: architecture guardrails, include boundaries, offline Python suites,
    compose/systemd/observability Prometheus contract parity.
  - Optional live gates: live /readyz + /v1/status + /metrics parity, HTTP negative
    boundary probes, commercial soak evaluation, and canonical 74-turn throughput &
    tail-latency regression thresholds.

Exit codes:
  0 = all executed gates PASS
  1 = one or more gates FAILED
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    # Canonical 8-way 74-turn --direct (thinking=disabled, cap=64) regression floors on RTX 5090 D.
    "muse-glimmer-1.5-30b-nvfp4": {
        "min_74turn_tps": 180.0,
        "max_74turn_stalls_1s": 4.0,
        "max_74turn_worst_gap_ms": 3000.0,
        "max_stop_seconds": 10.0,
        "max_ple_p99_ms": 25.0,
    },
    "qwen4-35b-a3b-nvfp4": {
        "min_74turn_tps": 175.0,
        "max_74turn_stalls_1s": 1.0,
        "max_74turn_worst_gap_ms": 1200.0,
        "max_stop_seconds": 10.0,
        "max_ple_p99_ms": 25.0,
    },
}


@dataclass
class GateResult:
    name: str
    passed: bool
    duration_s: float
    detail: str
    metrics: dict[str, Any]


def run_cmd_gate(name: str, cmd: list[str], cwd: Path = REPO_ROOT, timeout_s: int = 300) -> GateResult:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        dur = round(time.monotonic() - t0, 2)
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        tail = "\n".join(combined.splitlines()[-8:])
        return GateResult(
            name=name,
            passed=(proc.returncode == 0),
            duration_s=dur,
            detail=f"rc={proc.returncode}" + (f" | {tail}" if proc.returncode != 0 else ""),
            metrics={"returncode": proc.returncode},
        )
    except Exception as exc:
        return GateResult(
            name=name,
            passed=False,
            duration_s=round(time.monotonic() - t0, 2),
            detail=f"exception: {exc}",
            metrics={"returncode": -1},
        )


def evaluate_replay_regression(
    model_id: str,
    replay_json: dict[str, Any],
    status_json: dict[str, Any] | None = None,
    stop_seconds: float | None = None,
    thresholds: dict[str, dict[str, float]] | None = None,
) -> GateResult:
    """Evaluate a canonical 74-turn stream_replay result against commercial regression thresholds."""
    t0 = time.monotonic()
    table = thresholds or DEFAULT_THRESHOLDS
    rule = table.get(model_id)
    if rule is None:
        return GateResult(
            name=f"replay_gate:{model_id}",
            passed=False,
            duration_s=0.0,
            detail=f"Unknown model_id for regression thresholds: {model_id}",
            metrics={},
        )

    failures: list[str] = []
    tps = float(replay_json.get("tps", 0.0))
    empty = int(replay_json.get("empty", 0))
    stalls = int(replay_json.get("stalls_1s", 0))
    worst = float(replay_json.get("worst", 0.0))
    reqs = int(replay_json.get("requests", 0))

    if reqs <= 0:
        failures.append(f"requests={reqs} <= 0")
    if empty != 0:
        failures.append(f"empty={empty} != 0")
    if tps < rule["min_74turn_tps"]:
        failures.append(f"tps={tps:.2f} < min={rule['min_74turn_tps']:.2f}")
    if stalls > rule["max_74turn_stalls_1s"]:
        failures.append(f"stalls_1s={stalls} > max={int(rule['max_74turn_stalls_1s'])}")
    if worst > rule["max_74turn_worst_gap_ms"]:
        failures.append(f"worst_gap_ms={worst:.2f} > max={rule['max_74turn_worst_gap_ms']:.2f}")
    if stop_seconds is not None and stop_seconds > rule["max_stop_seconds"]:
        failures.append(f"stop_seconds={stop_seconds:.2f} > max={rule['max_stop_seconds']:.2f}")

    metrics: dict[str, Any] = {
        "model_id": model_id,
        "requests": reqs,
        "empty": empty,
        "tps": tps,
        "stalls_1s": stalls,
        "worst_gap_ms": worst,
    }
    if stop_seconds is not None:
        metrics["stop_seconds"] = round(stop_seconds, 2)

    if status_json is not None:
        swap = float(status_json.get("swap_delta_mib", 0.0))
        overlaps = int(status_json.get("restore_write_overlaps", 0))
        spill_errs = int(status_json.get("disk_spill_errors", 0))
        sync_spills = int(status_json.get("spill_sync_count", 0))
        ple_p99 = float(status_json.get("ple_read_p99_ms", 0.0))
        io_status = str(status_json.get("storage_io_status", "unknown"))
        metrics.update({
            "swap_delta_mib": swap,
            "restore_write_overlaps": overlaps,
            "disk_spill_errors": spill_errs,
            "spill_sync_count": sync_spills,
            "ple_read_p99_ms": ple_p99,
            "storage_io_status": io_status,
        })
        if swap > 1.0:
            failures.append(f"swap_delta_mib={swap:.2f} > 1.0")
        if overlaps > 0:
            failures.append(f"restore_write_overlaps={overlaps} > 0")
        if spill_errs > 0:
            failures.append(f"disk_spill_errors={spill_errs} > 0")
        if sync_spills > 0:
            failures.append(f"spill_sync_count={sync_spills} > 0")
        if ple_p99 > rule["max_ple_p99_ms"]:
            failures.append(f"ple_read_p99_ms={ple_p99:.2f} > max={rule['max_ple_p99_ms']:.2f}")
        if io_status != "ok":
            failures.append(f"storage_io_status={io_status} != ok")

    passed = len(failures) == 0
    detail = "PASS" if passed else "; ".join(failures)
    return GateResult(
        name=f"replay_gate:{model_id}",
        passed=passed,
        duration_s=round(time.monotonic() - t0, 3),
        detail=detail,
        metrics=metrics,
    )


def evaluate_soak_gate(soak_json: dict[str, Any]) -> GateResult:
    """Validate a soak_commercial.py JSON report as a release gate."""
    model_id = str(soak_json.get("model_id", "unknown"))
    ok = bool(soak_json.get("pass", False))
    leaks = soak_json.get("leak_assertions") or {}
    errors = soak_json.get("errors") or []
    detail = "PASS" if ok else f"FAIL errors={errors[:3]} leaks={leaks}"
    return GateResult(
        name=f"soak_gate:{model_id}",
        passed=ok,
        duration_s=float(soak_json.get("elapsed_seconds", 0.0)),
        detail=detail,
        metrics={
            "cycles_completed": soak_json.get("cycles_completed", 0),
            "elapsed_seconds": soak_json.get("elapsed_seconds", 0.0),
            "total_completed_turns": soak_json.get("total_completed_turns", 0),
            "stalls_1s": soak_json.get("stalls_1s", 0),
            "max_gap_ms": soak_json.get("max_gap_ms", 0.0),
            "vram_drift_mib": leaks.get("vram_drift_mib"),
            "cgroup_anon_drift_mib": leaks.get("cgroup_anon_drift_mib"),
            "fd_drift": leaks.get("fd_drift"),
            "disk_cache_evictions_delta": soak_json.get("disk_cache_evictions_delta", 0),
        },
    )


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# AtlasInfer Release Gate Report (`{report['version']}`)",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Overall**: `{'PASS' if report['pass'] else 'FAIL'}` ({report['passed_count']}/{report['total_count']})",
        f"- **Certified Target**: `{report['certified_hardware']}`",
        "",
        "| Gate | Status | Duration (s) | Detail |",
        "|---|---|---:|---|",
    ]
    for g in report["gates"]:
        status = "PASS" if g["passed"] else "FAIL"
        detail = str(g["detail"]).replace("\n", " ").replace("|", "/")[:160]
        lines.append(f"| `{g['name']}` | **{status}** | {g['duration_s']:.2f} | {detail} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-only", action="store_true", help="Run only offline repository & contract gates")
    parser.add_argument("--live-data-url", default="", help="Optional live server data URL (e.g. http://127.0.0.1:18090)")
    parser.add_argument("--live-admin-url", default="", help="Optional live server admin URL (e.g. http://127.0.0.1:18091)")
    parser.add_argument("--live-model-id", default="", help="Model ID served at --live-data-url")
    parser.add_argument("--admin-token", default="", help="Optional admin token for live negative & auth checks")
    parser.add_argument("--soak-report", action="append", default=[], help="Path to soak_commercial.py JSON report to gate")
    parser.add_argument(
        "--replay-report",
        action="append",
        default=[],
        help="MODEL_ID:REPLAY_JSON[:STATUS_JSON[:STOP_S]] entry to gate against regression thresholds",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(argv)

    version = json.loads((REPO_ROOT / "ORIGIN.json").read_text(encoding="utf-8"))["version"]
    gates: list[GateResult] = []

    gates.append(run_cmd_gate("arch_guardrails", [sys.executable, "scripts/check_architecture.py"]))
    if (REPO_ROOT / "scripts/check-include-boundaries.py").is_file():
        gates.append(run_cmd_gate("include_boundaries", [sys.executable, "scripts/check-include-boundaries.py"]))

    offline_tests = [
        "tests/atlas/test_architecture_guard.py",
        "tests/atlas/test_doctor_and_bundle.py",
        "tests/atlas/test_e2e_atlasfabric_multitool.py",
        "tests/atlas/test_gateway_bootstrap.py",
        "tests/atlas/test_model_presets.py",
        "tests/atlas/test_release_profile.py",
        "tests/atlas/test_rsi_phase2.py",
        "tests/atlas/test_rsi_phase25.py",
        "tests/atlas/test_v0224_commercial_delivery.py",
    ]
    existing_tests = [t for t in offline_tests if (REPO_ROOT / t).is_file()]
    gates.append(
        run_cmd_gate(
            "offline_python_suites",
            [sys.executable, "-m", "unittest", "-v", *existing_tests],
        )
    )

    if not args.offline_only and args.live_data_url and args.live_admin_url and args.live_model_id:
        neg_cmd = [
            sys.executable,
            "tests/atlas/test_http_negative_boundaries.py",
            "--data-url",
            args.live_data_url,
            "--admin-url",
            args.live_admin_url,
            "--model-id",
            args.live_model_id,
        ]
        if args.admin_token:
            neg_cmd.extend(["--admin-token", args.admin_token])
        gates.append(run_cmd_gate(f"live_http_negative:{args.live_model_id}", neg_cmd, timeout_s=180))

    for soak_path in args.soak_report:
        data = json.loads(Path(soak_path).read_text(encoding="utf-8"))
        gates.append(evaluate_soak_gate(data))

    for spec in args.replay_report:
        parts = spec.split(":")
        model_id = parts[0]
        replay_data = json.loads(Path(parts[1]).read_text(encoding="utf-8"))
        status_data = json.loads(Path(parts[2]).read_text(encoding="utf-8")) if len(parts) >= 3 and parts[2] else None
        stop_s = float(parts[3]) if len(parts) >= 4 and parts[3] else None
        gates.append(evaluate_replay_regression(model_id, replay_data, status_data, stop_s))

    passed_count = sum(1 for g in gates if g.passed)
    report = {
        "schema_version": 1,
        "version": version,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "certified_hardware": "Single NVIDIA Blackwell GPU (RTX 5090 / RTX 5090 D 32 GB, sm_120a, Linux x86_64)",
        "pass": passed_count == len(gates),
        "passed_count": passed_count,
        "total_count": len(gates),
        "gates": [
            {
                "name": g.name,
                "passed": g.passed,
                "duration_s": g.duration_s,
                "detail": g.detail,
                "metrics": g.metrics,
            }
            for g in gates
        ],
    }

    json_text = json.dumps(report, indent=2) + "\n"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json_text, encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(json_text)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
