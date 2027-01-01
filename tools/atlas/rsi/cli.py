"""Agent-CLI-callable JSON entrypoint & daemon launcher for AtlasInfer RSI (python3 -m tools.atlas.rsi)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import EXIT_ERROR, EXIT_IMPROVED, EXIT_NO_IMPROVEMENT, EXIT_REGRESSION_BLOCKED
from .advisor import TIER1_WHITELIST, diagnose_snapshot, validate_candidate_patch
from .collector import collect_snapshot
from .credentials import DynamicEndpointCredentials
from .ledger import RsiLedger
from .orchestrator import RsiOrchestrator
from .preempt import http_json, make_admin_headers
from .server import RsiControlServer
from .shadow_bench import run_shadow_benchmark
from .verifier import evaluate_candidate


def _emit(payload: dict, code: int) -> int:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return code


def _run_rsi_fast_eval(
    out_dir: Path,
    data_url: str = "http://127.0.0.1:18090",
    admin_url: str = "http://127.0.0.1:18091",
    admin_token: str = "",
) -> dict:
    """Runs workload-matched shadow benchmark + precision canary (replaces removed run_p0_matrix.py)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _, status = http_json("GET", f"{admin_url.rstrip('/')}/v1/status", timeout=5.0)
    _, profile = http_json("GET", f"{admin_url.rstrip('/')}/v1/rsi/workload-profile", timeout=5.0)
    model_id = str((status or {}).get("model_id", "qwen4-35b-a3b-nvfp4"))
    shadow = run_shadow_benchmark(
        data_url=data_url,
        admin_url=admin_url,
        model_id=model_id,
        workload_profile=profile if isinstance(profile, dict) else None,
        admin_token=admin_token,
    )
    # Bridge to legacy rsi-fast fields so evaluate_candidate() works uniformly
    m = shadow["metrics"]
    canary_rate = float(shadow["canary"]["pass_rate"])
    report = {
        **shadow,
        "needle_copy_edit": {"exact_copy_edit_rate": canary_rate, "json_valid_rate": canary_rate},
        "coding_eval": {"pass_at_1": canary_rate},
        "concurrency": {
            "c4": {
                "itl_p95_ms": m["gap_p99_ms"],
                "ttft_p50_ms": m["ttft_p50_ms"],
                "aggregate_tok_s": m["aggregate_tok_s"],
            }
        },
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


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
        "kv_dtype": "ATLASINFER_KV_DTYPE",
        "tier_planner": "ATLASINFER_TIER_PLANNER",
        "host_cache_mib": "ATLASINFER_HOST_CACHE_MIB",
        "disk_kv_write_mib_s": "ATLASINFER_DISK_KV_WRITE_MIB_S",
        "disk_kv_gib": "ATLASINFER_DISK_KV_GIB",
    }
    for k, env_name in env_map.items():
        if k in cfg:
            env[env_name] = str(cfg[k])
    subprocess.run(
        ["docker", "compose", "-f", compose_file, "up", "-d", "--force-recreate"],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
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


def _default_state_dir() -> Path:
    cache_dir = os.environ.get("ATLASINFER_CACHE_DIR")
    if cache_dir:
        return Path(cache_dir) / "rsi"
    return Path.home() / ".cache" / "atlasinfer" / "rsi"


def _resolve_admin_token(arg_val: str | None) -> str:
    if arg_val:
        return arg_val
    return os.environ.get("ATLASINFER_ADMIN_TOKEN", "")


def _add_auth_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--admin-token", default=None, help="Deprecated plaintext token (prefer 0600 file options)")
    parser.add_argument("--admin-token-file", type=Path, default=None, help="0600 single-line admin token file")
    parser.add_argument("--engine-config-file", type=Path, default=None, help="0600 serve.conf file (`admin-token = ...`)")
    parser.add_argument("--atlasfabric-root", type=Path, default=None, help="Read-only AtlasFabric 0.1.72+ root for managed discovery")
    parser.add_argument("--deployment-id", default=None, help="Target AtlasFabric deployment ID (with --atlasfabric-root)")


def _build_credentials(args: argparse.Namespace) -> DynamicEndpointCredentials:
    data_url = getattr(args, "data_url", "http://127.0.0.1:18090")
    admin_url = getattr(args, "admin_url", "http://127.0.0.1:18091")
    token_file = getattr(args, "admin_token_file", None)
    cfg_file = getattr(args, "engine_config_file", None)
    af_root = getattr(args, "atlasfabric_root", None)
    dep_id = getattr(args, "deployment_id", None)
    static_tok = _resolve_admin_token(getattr(args, "admin_token", None))
    return DynamicEndpointCredentials(
        data_url=data_url,
        admin_url=admin_url,
        admin_token=static_tok,
        admin_token_file=token_file,
        engine_config_file=cfg_file,
        atlasfabric_root=af_root,
        deployment_id=dep_id,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atlasinfer-rsi")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # --- Phase 2/2.5 Daemon & Standard Control-Plane Client Commands ---
    p_daemon = sub.add_parser("daemon", help="Run idle-window RSI orchestrator & /v1/rsi/* control server")
    p_daemon.add_argument("--data-url", default="http://127.0.0.1:18090")
    p_daemon.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_daemon.add_argument("--state-dir", type=Path, default=_default_state_dir())
    p_daemon.add_argument("--cache-dir", type=Path, default=None)
    p_daemon.add_argument("--socket", type=Path, default=None, help="Unix socket path (default: <state-dir>/control.sock)")
    p_daemon.add_argument("--no-unix-socket", action="store_true")
    p_daemon.add_argument("--listen", default="", help="Optional loopback TCP listen address, e.g. 127.0.0.1:18092")
    p_daemon.add_argument("--tick-seconds", type=float, default=15.0)
    _add_auth_args(p_daemon)

    p_st = sub.add_parser("status", help="Query GET /v1/rsi/status on admin port")
    p_st.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_st.add_argument("--atlasfabric-root", type=Path, default=None)
    p_st.add_argument("--deployment-id", default=None)

    p_pol = sub.add_parser("policy", help="Get or update /v1/rsi/policy")
    p_pol.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_pol.add_argument("--set-json", default=None, help="JSON patch object to PUT to /v1/rsi/policy")
    _add_auth_args(p_pol)

    p_props = sub.add_parser("proposals", help="List or inspect RSI proposals")
    p_props.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_props.add_argument("--status", default=None)
    p_props.add_argument("--id", default=None)
    p_props.add_argument("--atlasfabric-root", type=Path, default=None)
    p_props.add_argument("--deployment-id", default=None)

    p_app = sub.add_parser("approve", help="Approve an RSI proposal via POST /v1/rsi/proposals/{id}/approve")
    p_app.add_argument("proposal_id")
    p_app.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_app.add_argument("--timing", default="immediate", choices=["immediate", "next_idle_window"])
    p_app.add_argument("--by", default="cli_operator")
    p_app.add_argument("--comment", default="")
    _add_auth_args(p_app)

    p_rej = sub.add_parser("reject", help="Reject an RSI proposal via POST /v1/rsi/proposals/{id}/reject")
    p_rej.add_argument("proposal_id")
    p_rej.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_rej.add_argument("--by", default="cli_operator")
    p_rej.add_argument("--comment", default="")
    _add_auth_args(p_rej)

    p_rb_prop = sub.add_parser("rollback-proposal", help="Rollback an applied proposal via /v1/rsi/proposals/{id}/rollback")
    p_rb_prop.add_argument("proposal_id")
    p_rb_prop.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_rb_prop.add_argument("--reason", default="manual_cli_rollback")
    _add_auth_args(p_rb_prop)

    p_trig = sub.add_parser("trigger", help="Trigger one manual preemptible RSI cycle via POST /v1/rsi/trigger")
    p_trig.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_trig.add_argument("--dry-run", action="store_true")
    _add_auth_args(p_trig)

    p_nvme = sub.add_parser("calibrate-nvme", help="Run Class C NVMe pSLC knee calibration")
    p_nvme.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_nvme.add_argument("--probe-mib", type=int, default=64)
    _add_auth_args(p_nvme)

    p_rec = sub.add_parser("reconcile", help="Re-apply persisted committed Class A knobs via POST /v1/rsi/reconcile")
    p_rec.add_argument("--admin-url", default="http://127.0.0.1:18091")
    _add_auth_args(p_rec)

    p_led = sub.add_parser("ledger", help="Fetch immutable RSI audit ledger via GET /v1/rsi/ledger")
    p_led.add_argument("--admin-url", default="http://127.0.0.1:18091")
    p_led.add_argument("--limit", type=int, default=100)
    p_led.add_argument("--atlasfabric-root", type=Path, default=None)
    p_led.add_argument("--deployment-id", default=None)

    # --- Existing Composable Subcommands (Preserved) ---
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
        if args.cmd == "daemon":
            creds = _build_credentials(args)
            ep = creds.resolve()
            state_dir = Path(args.state_dir)
            cache_dir = Path(args.cache_dir) if args.cache_dir else state_dir.parent
            sock_path = None if args.no_unix_socket else (args.socket or (state_dir / "control.sock"))
            tcp_host: str | None = None
            tcp_port: int | None = None
            if args.listen:
                if ":" not in args.listen:
                    raise ValueError("--listen must be HOST:PORT (e.g. 127.0.0.1:18092)")
                tcp_host, port_s = args.listen.rsplit(":", 1)
                tcp_port = int(port_s)
            orch = RsiOrchestrator(
                data_url=ep.data_url,
                admin_url=ep.admin_url,
                state_dir=state_dir,
                admin_token=ep.admin_token,
                cache_dir=cache_dir,
                credentials=creds,
            )
            srv = RsiControlServer(
                orch,
                unix_socket_path=sock_path,
                tcp_host=tcp_host,
                tcp_port=tcp_port,
                admin_token=ep.admin_token,
                tick_interval_s=args.tick_seconds,
            )
            stop_flag = [False]

            def _on_signal(_signum: int, _frame: object) -> None:
                stop_flag[0] = True

            signal.signal(signal.SIGINT, _on_signal)
            signal.signal(signal.SIGTERM, _on_signal)
            srv.start()
            sys.stderr.write(
                json.dumps({
                    "event": "rsi_daemon_started",
                    "state_dir": str(state_dir),
                    "unix_socket": str(sock_path) if sock_path else None,
                    "tcp_listen": f"{tcp_host}:{srv.bound_tcp_port}" if srv.bound_tcp_port else None,
                    "endpoint_source": ep.source,
                    "managed_deployment_id": ep.deployment_id,
                    "admin_url": ep.admin_url,
                    "data_url": ep.data_url,
                })
                + "\n"
            )
            sys.stderr.flush()
            try:
                while not stop_flag[0]:
                    time.sleep(0.25)
            finally:
                srv.stop()
            return 0

        if args.cmd == "status":
            ep = _build_credentials(args).resolve()
            code, body = http_json("GET", f"{ep.admin_url}/v1/rsi/status")
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "policy":
            ep = _build_credentials(args).resolve()
            if args.set_json:
                patch = json.loads(args.set_json)
                code, body = http_json(
                    "PUT",
                    f"{ep.admin_url}/v1/rsi/policy",
                    payload=patch,
                    headers=make_admin_headers(ep.admin_token, include_json=True),
                )
            else:
                code, body = http_json("GET", f"{ep.admin_url}/v1/rsi/policy")
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "proposals":
            ep = _build_credentials(args).resolve()
            if args.id:
                url = f"{ep.admin_url}/v1/rsi/proposals/{args.id}"
            elif args.status:
                url = f"{ep.admin_url}/v1/rsi/proposals?status={args.status}"
            else:
                url = f"{ep.admin_url}/v1/rsi/proposals"
            code, body = http_json("GET", url)
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "approve":
            ep = _build_credentials(args).resolve()
            code, body = http_json(
                "POST",
                f"{ep.admin_url}/v1/rsi/proposals/{args.proposal_id}/approve",
                payload={"apply_timing": args.timing, "approved_by": args.by, "comment": args.comment},
                headers=make_admin_headers(ep.admin_token, include_json=True),
            )
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "reject":
            ep = _build_credentials(args).resolve()
            code, body = http_json(
                "POST",
                f"{ep.admin_url}/v1/rsi/proposals/{args.proposal_id}/reject",
                payload={"rejected_by": args.by, "comment": args.comment},
                headers=make_admin_headers(ep.admin_token, include_json=True),
            )
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "rollback-proposal":
            ep = _build_credentials(args).resolve()
            code, body = http_json(
                "POST",
                f"{ep.admin_url}/v1/rsi/proposals/{args.proposal_id}/rollback",
                payload={"reason": args.reason, "actor": "cli_operator"},
                headers=make_admin_headers(ep.admin_token, include_json=True),
            )
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "trigger":
            ep = _build_credentials(args).resolve()
            code, body = http_json(
                "POST",
                f"{ep.admin_url}/v1/rsi/trigger",
                payload={"dry_run": bool(args.dry_run)},
                headers=make_admin_headers(ep.admin_token, include_json=True),
                timeout=300.0,
            )
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "calibrate-nvme":
            ep = _build_credentials(args).resolve()
            code, body = http_json(
                "POST",
                f"{ep.admin_url}/v1/rsi/calibrate-nvme",
                payload={"probe_mib_per_tier": args.probe_mib},
                headers=make_admin_headers(ep.admin_token, include_json=True),
                timeout=300.0,
            )
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "reconcile":
            ep = _build_credentials(args).resolve()
            code, body = http_json(
                "POST",
                f"{ep.admin_url}/v1/rsi/reconcile",
                payload={},
                headers=make_admin_headers(ep.admin_token, include_json=True),
                timeout=15.0,
            )
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

        if args.cmd == "ledger":
            ep = _build_credentials(args).resolve()
            code, body = http_json("GET", f"{ep.admin_url}/v1/rsi/ledger?limit={args.limit}")
            return _emit(body if isinstance(body, dict) else {"raw": body}, 0 if code == 200 else EXIT_ERROR)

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
                    snap,
                    objective=args.objective,
                    advisor="local",
                    base_url=args.data_url,
                    recent_history=ledger.read_history(),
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
