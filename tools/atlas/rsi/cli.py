"""Agent-CLI-callable JSON entrypoint for AtlasInfer RSI (python3 -m tools.atlas.rsi)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import EXIT_ERROR, EXIT_IMPROVED, EXIT_NO_IMPROVEMENT, EXIT_REGRESSION_BLOCKED
from .advisor import TIER1_WHITELIST, diagnose_snapshot, validate_candidate_patch
from .collector import collect_snapshot
from .ledger import RsiLedger
from .verifier import evaluate_candidate


def _emit(payload: dict, code: int) -> int:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return code


def _run_rsi_fast_eval(out_dir: Path, data_url: str = "http://127.0.0.1:18090", admin_url: str = "http://127.0.0.1:18091") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "bench/atlas/run_p0_matrix.py",
            "--profile", "rsi-fast", "--reuse-running",
            "--data-url", data_url,
            "--admin-url", admin_url,
            "--out-dir", str(out_dir),
        ],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))


def _restart_container_with_config(
    cfg: dict,
    compose_file: str = "compose.yaml",
    admin_url: str = "http://127.0.0.1:18091",
    ready_timeout_s: float = 180.0,
) -> None:
    """Applies validated Tier-1 config via docker compose restart and waits for /readyz."""
    validate_candidate_patch(cfg)
    env = dict(os.environ)
    env_map = {
        "kv_dtype": "ATLAS_KV_DTYPE",
        "kv_policy": "ATLAS_KV_POLICY",
        "kv_anchor_budget_pct": "ATLAS_KV_ANCHOR_BUDGET_PCT",
        "tier_planner": "ATLAS_TIER_PLANNER",
        "think_stitch": "ATLAS_THINK_STITCH",
        "prefill_stall_budget_ms": "ATLAS_PREFILL_STALL_BUDGET_MS",
        "max_concurrency": "ATLAS_MAX_CONCURRENCY",
        "max_context": "ATLAS_MAX_CONTEXT",
        "host_cache_mib": "ATLAS_HOST_CACHE_MIB",
        "host_weight_policy": "ATLAS_HOST_WEIGHT_POLICY",
        "disk_kv_write_mib_s": "ATLASINFER_DISK_KV_WRITE_MIB_S",
        "disk_kv_gib": "ATLASINFER_DISK_KV_GIB",
    }
    for k, env_name in env_map.items():
        if k in cfg:
            env[env_name] = str(cfg[k])
    subprocess.run(
        ["docker", "compose", "-f", compose_file, "up", "-d", "--force-recreate"],
        env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + ready_timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{admin_url.rstrip('/')}/readyz", timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Container did not become ready at {admin_url}/readyz within {ready_timeout_s}s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atlasinfer-rsi")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_col.add_argument("--model-dir", type=Path, default=None)
    p_col.add_argument("--out", type=Path, default=None)

    p_diag = sub.add_parser("diagnose")
    p_diag.add_argument("--snapshot", type=Path, required=True)
    p_diag.add_argument("--objective", default="itl_p95", choices=["itl_p95", "ttft", "throughput"])
    p_diag.add_argument("--advisor", default="local", choices=["local", "external"])
    p_diag.add_argument("--base-url", default="http://127.0.0.1:18090")
    p_diag.add_argument("--model", default="qwen4-35b-a3b-nvfp4")
    p_diag.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    p_diag.add_argument("--api-key-env", default=None)
    p_diag.add_argument("--ledger", type=Path, default=None)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--baseline", type=Path, required=True)
    p_eval.add_argument("--candidate", type=Path, required=True)
    p_eval.add_argument("--candidate-config", type=Path, default=None)
    p_eval.add_argument("--objective", default="itl_p95", choices=["itl_p95", "ttft", "throughput"])
    p_eval.add_argument("--samples", type=Path, default=None)
    p_eval.add_argument("--verifier-provider", default=None, choices=["openai", "anthropic"])
    p_eval.add_argument("--verifier-base-url", default=None)
    p_eval.add_argument("--verifier-model", default=None)
    p_eval.add_argument("--verifier-api-key-env", default=None)
    p_eval.add_argument("--ledger", type=Path, default=None)
    p_eval.add_argument("--best-config", type=Path, default=None)

    p_step = sub.add_parser("step")
    p_step.add_argument("--max-iters", type=int, default=2)
    p_step.add_argument("--objective", default="itl_p95", choices=["itl_p95", "ttft", "throughput"])
    p_step.add_argument("--data-url", default="http://127.0.0.1:18090")
    p_step.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_step.add_argument("--model-dir", type=Path, default=None)
    p_step.add_argument("--ledger", type=Path, required=True)
    p_step.add_argument("--best-config", type=Path, default=None)
    p_step.add_argument("--work-dir", type=Path, default=Path("runs/rsi-work"))
    p_step.add_argument("--allow-restart", action="store_true")
    p_step.add_argument("--compose-file", default="compose.yaml")

    p_hist = sub.add_parser("history")
    p_hist.add_argument("--ledger", type=Path, required=True)

    p_rb = sub.add_parser("rollback")
    p_rb.add_argument("--ledger", type=Path, required=True)
    p_rb.add_argument("--best-config", type=Path, required=True)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "collect":
            snap = collect_snapshot(args.admin_url, args.model_dir)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
            return _emit(snap, 0)

        if args.cmd == "diagnose":
            snap = json.loads(args.snapshot.read_text(encoding="utf-8"))
            hist = RsiLedger(args.ledger, args.ledger.with_suffix(".best.json")).read_history() if args.ledger else []
            prop = diagnose_snapshot(
                snap,
                objective=args.objective,
                advisor=args.advisor,
                base_url=args.base_url,
                model=args.model,
                provider=args.provider,
                api_key_env=args.api_key_env,
                recent_history=hist,
            )
            return _emit(prop, 0)

        if args.cmd == "evaluate":
            if args.candidate_config:
                cand_cfg = json.loads(args.candidate_config.read_text(encoding="utf-8"))
                validate_candidate_patch(cand_cfg)
            else:
                cand_cfg = {}
            base_rep = json.loads(args.baseline.read_text(encoding="utf-8"))
            cand_rep = json.loads(args.candidate.read_text(encoding="utf-8"))
            code, verdict = evaluate_candidate(
                base_rep,
                cand_rep,
                objective=args.objective,
                samples_path=args.samples,
                verifier_provider=args.verifier_provider,
                verifier_base_url=args.verifier_base_url,
                verifier_model=args.verifier_model,
                verifier_api_key_env=args.verifier_api_key_env,
            )
            if args.ledger and args.best_config:
                ledger = RsiLedger(args.ledger, args.best_config)
                prev = ledger.load_best_config()
                if code == EXIT_IMPROVED and cand_cfg:
                    ledger.save_best_config({**prev, **cand_cfg})
                ledger.append({
                    **verdict,
                    "candidate_changes": cand_cfg,
                    "previous_config": prev,
                })
            return _emit(verdict, code)

        if args.cmd == "step":
            best_path = args.best_config or args.ledger.with_suffix(".best.json")
            ledger = RsiLedger(args.ledger, best_path)
            args.work_dir.mkdir(parents=True, exist_ok=True)
            base_dir = args.work_dir / "baseline"
            base_rep = _run_rsi_fast_eval(base_dir, data_url=args.data_url, admin_url=args.admin_url)
            iterations: list[dict] = []
            final_code = EXIT_NO_IMPROVEMENT
            for it in range(1, args.max_iters + 1):
                snap = collect_snapshot(args.admin_url, args.model_dir)
                prop = diagnose_snapshot(
                    snap, objective=args.objective, advisor="local",
                    base_url=args.data_url, recent_history=ledger.read_history(),
                )
                tunables_meta = snap.get("config", {}).get("tunables")
                changes = validate_candidate_patch(
                    prop.get("changes", {}),
                    tunables_meta=tunables_meta if isinstance(tunables_meta, dict) else None,
                )
                prev_best = ledger.load_best_config()
                if not prev_best:
                    tunables = snap.get("config", {}).get("tunables", {})
                    prev_best = {
                        k: v["value"]
                        for k, v in tunables.items()
                        if k in TIER1_WHITELIST and isinstance(v, dict) and "value" in v
                    }
                cand_cfg = {**prev_best, **changes}
                rolled_back = False
                if args.allow_restart and changes:
                    try:
                        _restart_container_with_config(
                            cand_cfg, compose_file=args.compose_file, admin_url=args.admin_url,
                        )
                        cand_dir = args.work_dir / f"iter_{it}"
                        cand_rep = _run_rsi_fast_eval(
                            cand_dir, data_url=args.data_url, admin_url=args.admin_url,
                        )
                        code, verdict = evaluate_candidate(
                            base_rep, cand_rep, objective=args.objective,
                        )
                    except Exception:
                        _restart_container_with_config(
                            prev_best, compose_file=args.compose_file, admin_url=args.admin_url,
                        )
                        raise
                    if code == EXIT_IMPROVED:
                        ledger.save_best_config(cand_cfg)
                    else:
                        _restart_container_with_config(
                            prev_best, compose_file=args.compose_file, admin_url=args.admin_url,
                        )
                        rolled_back = True
                else:
                    cand_dir = args.work_dir / f"iter_{it}"
                    cand_rep = _run_rsi_fast_eval(
                        cand_dir, data_url=args.data_url, admin_url=args.admin_url,
                    )
                    code, verdict = evaluate_candidate(
                        base_rep, cand_rep, objective=args.objective,
                    )
                rec = {
                    "iteration": it,
                    "artifact_manifest": snap.get("artifact_manifest"),
                    "proposal": prop,
                    "candidate_changes": changes,
                    "previous_config": prev_best,
                    "rolled_back": rolled_back,
                    **verdict,
                }
                ledger.append(rec)
                iterations.append(rec)
                if code == EXIT_IMPROVED:
                    final_code = EXIT_IMPROVED
                    base_rep = cand_rep
                elif code == EXIT_REGRESSION_BLOCKED and final_code != EXIT_IMPROVED:
                    final_code = EXIT_REGRESSION_BLOCKED
            return _emit({"ok": True, "iterations": iterations}, final_code)

        if args.cmd == "history":
            ledger = RsiLedger(args.ledger, args.ledger.with_suffix(".best.json"))
            return _emit({"entries": ledger.read_history()}, 0)

        if args.cmd == "rollback":
            ledger = RsiLedger(args.ledger, args.best_config)
            restored = ledger.rollback_to_previous_best()
            return _emit({"ok": True, "restored_config": restored}, 0)

        return _emit({"ok": False, "error": "unknown command"}, EXIT_ERROR)
    except Exception as exc:
        return _emit({"ok": False, "error": str(exc)}, EXIT_ERROR)


if __name__ == "__main__":
    raise SystemExit(main())
