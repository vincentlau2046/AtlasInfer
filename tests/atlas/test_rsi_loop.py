"""Unit & contract tests for F11/D10 regression-guarded RSI control loop."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tools.atlas.rsi import EXIT_ERROR, EXIT_IMPROVED, EXIT_NO_IMPROVEMENT, EXIT_REGRESSION_BLOCKED
from tools.atlas.rsi.advisor import validate_candidate_patch
from tools.atlas.rsi.ledger import RsiLedger
from tools.atlas.rsi.verifier import evaluate_candidate


def _make_report(
    passed: bool = True,
    needle: float = 1.0,
    coding: float = 1.0,
    itl_p95: float = 25.0,
    swap_mib: float = 0.0,
    shadow_mib: float = 0.02,
) -> dict:
    return {
        "profile": "rsi-fast",
        "pass": passed,
        "needle_copy_edit": {"exact_copy_edit_rate": needle, "json_valid_rate": 1.0},
        "coding_eval": {"pass_at_1": coding, "passed": int(coding * 5), "total": 5},
        "concurrency": {"c4": {"itl_p95_ms": itl_p95, "ttft_p50_ms": 40.0, "aggregate_tok_s": 700.0}},
        "status_after": {"swap_delta_mib": swap_mib, "host_weight_shadow_mib": shadow_mib},
    }


def test_whitelist_and_bounds_enforcement() -> None:
    ok = validate_candidate_patch({
        "kv_dtype": "rk8v4",
        "prefill_stall_budget_ms": 40,
        "disk_kv_write_mib_s": 256,
        "disk_kv_gib": 32,
    })
    assert ok == {
        "kv_dtype": "rk8v4",
        "prefill_stall_budget_ms": 40,
        "disk_kv_write_mib_s": 256,
        "disk_kv_gib": 32,
    }

    # Muse 1.5 kv_dtype values accepted globally and narrowed by runtime /debug/config tunables
    muse_meta = {"kv_dtype": {"allowed": ["int8", "k8v4", "bf16", "nvfp4"]}}
    assert validate_candidate_patch({"kv_dtype": "int8"}, tunables_meta=muse_meta) == {"kv_dtype": "int8"}
    assert validate_candidate_patch({"kv_dtype": "k8v4"}, tunables_meta=muse_meta) == {"kv_dtype": "k8v4"}
    with pytest.raises(ValueError, match="Invalid value"):
        validate_candidate_patch({"kv_dtype": "rk8v4"}, tunables_meta=muse_meta)

    with pytest.raises(ValueError, match="Disallowed"):
        validate_candidate_patch({"rm_rf_root": 1})

    with pytest.raises(ValueError, match="out of range"):
        validate_candidate_patch({"max_concurrency": 64})

    with pytest.raises(ValueError, match="out of range"):
        validate_candidate_patch({"disk_kv_gib": 0})

    with pytest.raises(ValueError, match="Invalid value"):
        validate_candidate_patch({"kv_dtype": "int2_bogus"})


def test_regression_rollback_guard_and_ledger(tmp_path: Path) -> None:
    base = _make_report(itl_p95=30.0, needle=1.0, coding=1.0)
    # Candidate improves ITL from 30ms -> 20ms, BUT regresses coding pass@1 (1.0 -> 0.8)
    cand_reg = _make_report(itl_p95=20.0, needle=1.0, coding=0.8)
    code, verdict = evaluate_candidate(base, cand_reg, objective="itl_p95")
    assert code == EXIT_REGRESSION_BLOCKED
    assert verdict["decision"] == "regression_blocked"
    assert any("pass@1" in r for r in verdict["regression_reasons"])

    # Candidate with non-zero swap delta is also blocked
    cand_swap = _make_report(itl_p95=20.0, swap_mib=4.0)
    code2, verdict2 = evaluate_candidate(base, cand_swap, objective="itl_p95")
    assert code2 == EXIT_REGRESSION_BLOCKED
    assert any("swap" in r for r in verdict2["regression_reasons"])

    # Candidate with non-zero restore_write_overlaps or degraded storage_io_status is blocked (G3)
    cand_overlap = _make_report(itl_p95=20.0)
    cand_overlap["status_after"]["restore_write_overlaps"] = 1
    code_ov, verdict_ov = evaluate_candidate(base, cand_overlap, objective="itl_p95")
    assert code_ov == EXIT_REGRESSION_BLOCKED
    assert any("restore_write_overlaps" in r for r in verdict_ov["regression_reasons"])

    cand_io = _make_report(itl_p95=20.0)
    cand_io["status_after"]["storage_io_status"] = "degraded_ple_read_tail"
    code_io, verdict_io = evaluate_candidate(base, cand_io, objective="itl_p95")
    assert code_io == EXIT_REGRESSION_BLOCKED
    assert any("storage_io_status" in r for r in verdict_io["regression_reasons"])

    # Strict Pareto improvement without regression -> EXIT_IMPROVED
    cand_good = _make_report(itl_p95=22.0, needle=1.0, coding=1.0)
    code3, verdict3 = evaluate_candidate(base, cand_good, objective="itl_p95")
    assert code3 == EXIT_IMPROVED
    assert verdict3["decision"] == "improved"

    # Atomic ledger keep & rollback
    ledger = RsiLedger(tmp_path / "rsi.jsonl", tmp_path / "best.json")
    ledger.save_best_config({"prefill_stall_budget_ms": 0})
    ledger.append({"decision": "improved", "previous_config": {"prefill_stall_budget_ms": 0}})
    ledger.save_best_config({"prefill_stall_budget_ms": 40})
    restored = ledger.rollback_to_previous_best()
    assert restored == {"prefill_stall_budget_ms": 0}
    assert ledger.load_best_config() == {"prefill_stall_budget_ms": 0}


def test_pluggable_external_verifier_openai_and_anthropic(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"case_id":"c1","output":"ok"}\n', encoding="utf-8")
    verdict_box = {"approved": False, "reason": "detected subtle think loop"}

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            content = json.dumps(verdict_box)
            if self.path.endswith("/v1/messages"):
                resp = {"content": [{"type": "text", "text": content}]}
            else:
                resp = {"choices": [{"message": {"content": content}}]}
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    srv = HTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = _make_report(itl_p95=30.0)
        cand = _make_report(itl_p95=20.0)

        # OpenAI veto -> EXIT_REGRESSION_BLOCKED (20)
        code, v = evaluate_candidate(
            base, cand, objective="itl_p95", samples_path=samples,
            verifier_provider="openai", verifier_base_url=f"http://127.0.0.1:{port}",
            verifier_model="gpt-5-verifier",
        )
        assert code == EXIT_REGRESSION_BLOCKED
        assert v["external_verifier"]["approved"] is False

        # Anthropic approval -> EXIT_IMPROVED (0)
        verdict_box["approved"] = True
        verdict_box["reason"] = "clean semantic parity"
        code2, v2 = evaluate_candidate(
            base, cand, objective="itl_p95", samples_path=samples,
            verifier_provider="anthropic", verifier_base_url=f"http://127.0.0.1:{port}",
            verifier_model="claude-verifier",
        )
        assert code2 == EXIT_IMPROVED
        assert v2["external_verifier"]["approved"] is True
    finally:
        srv.shutdown()


def test_agent_cli_single_json_stdout_contract(tmp_path: Path) -> None:
    base_f = tmp_path / "base.json"
    cand_f = tmp_path / "cand.json"
    cfg_f = tmp_path / "bad_cfg.json"
    ledger_f = tmp_path / "ledger.jsonl"
    best_f = tmp_path / "best.json"
    base_f.write_text(json.dumps(_make_report(itl_p95=30.0)), encoding="utf-8")
    cand_f.write_text(json.dumps(_make_report(itl_p95=30.0)), encoding="utf-8")
    cfg_f.write_text(json.dumps({"illegal_knob": 999}), encoding="utf-8")

    # 1. Invalid knob -> exit code 2 + valid single JSON object on stdout
    p_bad = subprocess.run(
        [
            sys.executable, "-m", "tools.atlas.rsi.cli", "evaluate",
            "--baseline", str(base_f), "--candidate", str(cand_f),
            "--candidate-config", str(cfg_f),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert p_bad.returncode == EXIT_ERROR
    parsed_bad = json.loads(p_bad.stdout)
    assert parsed_bad["ok"] is False

    # 2. No improvement -> exit code 10 + valid single JSON object on stdout
    p_noop = subprocess.run(
        [
            sys.executable, "-m", "tools.atlas.rsi.cli", "evaluate",
            "--baseline", str(base_f), "--candidate", str(cand_f),
            "--ledger", str(ledger_f), "--best-config", str(best_f),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert p_noop.returncode == EXIT_NO_IMPROVEMENT
    parsed_noop = json.loads(p_noop.stdout)
    assert parsed_noop["decision"] == "no_improvement_rolled_back"

    # 3. History & rollback -> exit code 0 + valid single JSON stdout
    p_hist = subprocess.run(
        [sys.executable, "-m", "tools.atlas.rsi.cli", "history", "--ledger", str(ledger_f)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert p_hist.returncode == 0
    assert len(json.loads(p_hist.stdout)["entries"]) == 1


def test_rsi_step_allow_restart_applies_and_rolls_back_tier1_flags(tmp_path: Path, monkeypatch) -> None:
    from contextlib import redirect_stdout
    import io
    import tools.atlas.rsi.cli as rsi_cli
    from tools.atlas.rsi import EXIT_REGRESSION_BLOCKED

    ledger_path = tmp_path / "rsi_restart_ledger.jsonl"
    best_path = tmp_path / "best.json"
    best_path.write_text(json.dumps({"kv_policy": "nvfp4-vanilla", "tier_planner": "lru-uniform"}), encoding="utf-8")

    restart_calls: list[dict] = []
    compose_files: list[str] = []

    def fake_restart(cfg: dict, **kwargs) -> None:
        restart_calls.append(dict(cfg))
        compose_files.append(str(kwargs.get("compose_file", "")))

    def fake_run_matrix(out_dir: Path, **_kwargs) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        is_base = out_dir.name == "baseline"
        rep = {
            "pass": is_base,
            "needle_copy_edit": {"exact_copy_edit_rate": 1.0, "json_valid_rate": 1.0},
            "concurrency": {"c4": {"itl_p95_ms": 6.0 if is_base else 5.0, "ttft_p50_ms": 100.0, "aggregate_tok_s": 500.0}},
            "status_after": {"host_weight_shadow_mib": 0.02, "swap_delta_mib": 0.0 if is_base else 12.0},
        }
        (out_dir / "eval_report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    monkeypatch.setattr(rsi_cli, "_restart_container_with_config", fake_restart, raising=False)
    monkeypatch.setattr(rsi_cli, "_run_rsi_fast_eval", fake_run_matrix, raising=False)
    monkeypatch.setattr(
        rsi_cli,
        "collect_snapshot",
        lambda *_a, **_kw: {"status": {}, "metrics": {}, "artifact_manifest": {"sha256": "abc"}},
    )
    monkeypatch.setattr(
        rsi_cli,
        "diagnose_snapshot",
        lambda *_a, **_kw: {
            "bottleneck": "cache_thrash",
            "hypothesis": "enable quartet planner",
            "changes": {"tier_planner": "quartet-cost-aware"},
            "expected_delta": "lower recompute",
        },
    )

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = rsi_cli.main([
            "step",
            "--max-iters", "1",
            "--allow-restart",
            "--ledger", str(ledger_path),
            "--best-config", str(best_path),
            "--work-dir", str(tmp_path / "work"),
        ])
    assert rc == EXIT_REGRESSION_BLOCKED
    assert len(restart_calls) == 2
    assert restart_calls[0]["tier_planner"] == "quartet-cost-aware"
    assert restart_calls[1]["tier_planner"] == "lru-uniform"
    assert compose_files == ["compose.yaml", "compose.yaml"]
    assert json.loads(best_path.read_text(encoding="utf-8"))["tier_planner"] == "lru-uniform"


def test_rsi_restart_polls_readyz_endpoint(monkeypatch) -> None:
    import tools.atlas.rsi.cli as rsi_cli

    polled_urls: list[str] = []

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(rsi_cli.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(
        rsi_cli.urllib.request,
        "urlopen",
        lambda url, timeout=3.0: (polled_urls.append(str(url)), _FakeResp())[1],
    )
    rsi_cli._restart_container_with_config(
        {"disk_kv_gib": 32, "disk_kv_write_mib_s": 128},
        admin_url="http://127.0.0.1:18091",
    )
    assert polled_urls == ["http://127.0.0.1:18091/readyz"]
