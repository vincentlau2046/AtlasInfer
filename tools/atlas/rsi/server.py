"""Standard HTTP / AF_UNIX control-plane server for AtlasInfer RSI Phase 2 (/v1/rsi/*)."""

from __future__ import annotations

import hmac
import json
import os
import re
import socketserver
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .orchestrator import RsiOrchestrator

_RE_PROPOSAL_ID = re.compile(r"^/v1/rsi/proposals/([^/]+)$")
_RE_PROPOSAL_ACTION = re.compile(r"^/v1/rsi/proposals/([^/]+)/(approve|reject|rollback)$")


def _check_admin_token(headers: Any, admin_token: str) -> bool:
    if not admin_token:
        return True
    auth = str(headers.get("Authorization") or "")
    if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), admin_token):
        return True
    if hmac.compare_digest(str(headers.get("x-api-key") or ""), admin_token):
        return True
    if hmac.compare_digest(str(headers.get("X-Atlas-Admin-Token") or ""), admin_token):
        return True
    return False


def _make_handler(orchestrator: RsiOrchestrator, admin_token: str) -> type[BaseHTTPRequestHandler]:
    class RsiRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            if length > 2 * 1024 * 1024:
                raise ValueError("request body exceeds 2 MiB limit")
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("request body must be a JSON object")
            return parsed

        def _require_write_auth(self) -> bool:
            live_tok = orchestrator.current_admin_token() or admin_token
            if _check_admin_token(self.headers, live_tok):
                return True
            self._send_json(
                401,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                        "message": "missing or invalid admin token",
                    }
                },
            )
            return False

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                if path == "/v1/rsi/status":
                    self._send_json(200, orchestrator.get_status())
                    return
                if path == "/v1/rsi/policy":
                    self._send_json(200, orchestrator.get_policy())
                    return
                if path == "/v1/rsi/workload-profile":
                    self._send_json(200, orchestrator._engine_get("/v1/rsi/workload-profile"))
                    return
                if path == "/v1/rsi/proposals":
                    st = (qs.get("status") or [None])[0]
                    props = orchestrator.list_proposals(status_filter=st)
                    self._send_json(200, {"proposals": props, "count": len(props)})
                    return
                m = _RE_PROPOSAL_ID.match(path)
                if m:
                    pid = urllib.parse.unquote(m.group(1))
                    prop = orchestrator.get_proposal(pid)
                    if prop is None:
                        self._send_json(404, {"error": {"code": "not_found", "message": f"proposal not found: {pid}"}})
                        return
                    self._send_json(200, prop)
                    return
                if path == "/v1/rsi/ledger":
                    limit = int((qs.get("limit") or ["200"])[0])
                    entries = orchestrator.store.read_ledger(limit=max(1, min(2000, limit)))
                    self._send_json(200, {"entries": entries, "count": len(entries)})
                    return
                self._send_json(404, {"error": {"code": "not_found", "message": f"unknown route: {path}"}})
            except Exception as exc:
                self._send_json(500, {"error": {"code": "internal_error", "message": str(exc)}})

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if not self._require_write_auth():
                return
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": {"code": "invalid_json", "message": str(exc)}})
                return
            try:
                if path == "/v1/rsi/policy":
                    actor = str(body.pop("updated_by", "operator"))
                    updated = orchestrator.update_policy(body, actor=actor)
                    self._send_json(200, {"ok": True, "policy": updated})
                    return
                self._send_json(404, {"error": {"code": "not_found", "message": f"unknown route: {path}"}})
            except ValueError as exc:
                self._send_json(400, {"error": {"code": "invalid_policy", "message": str(exc)}})
            except Exception as exc:
                self._send_json(500, {"error": {"code": "internal_error", "message": str(exc)}})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if not self._require_write_auth():
                return
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": {"code": "invalid_json", "message": str(exc)}})
                return
            try:
                m = _RE_PROPOSAL_ACTION.match(path)
                if m:
                    pid = urllib.parse.unquote(m.group(1))
                    action = m.group(2)
                    if action == "approve":
                        prop = orchestrator.approve_proposal(
                            pid,
                            apply_timing=str(body.get("apply_timing", "immediate")),
                            approved_by=str(body.get("approved_by", "operator")),
                            comment=str(body.get("comment", "")),
                        )
                        self._send_json(200, {"ok": True, "proposal": prop})
                        return
                    if action == "reject":
                        prop = orchestrator.reject_proposal(
                            pid,
                            rejected_by=str(body.get("rejected_by", "operator")),
                            comment=str(body.get("comment", "")),
                        )
                        self._send_json(200, {"ok": True, "proposal": prop})
                        return
                    if action == "rollback":
                        prop = orchestrator.rollback_proposal(
                            pid,
                            reason=str(body.get("reason", "manual_rollback")),
                            actor=str(body.get("actor", "operator")),
                        )
                        self._send_json(200, {"ok": True, "proposal": prop})
                        return

                if path == "/v1/rsi/trigger":
                    res = orchestrator.run_cycle(
                        manual=True,
                        dry_run=bool(body.get("dry_run", False)),
                        force_candidates=body.get("candidates"),
                        override_concurrency=body.get("concurrency"),
                        override_turns=body.get("turns"),
                        include_canary=bool(body.get("include_canary", True)),
                        min_improvement_pct=body.get("min_improvement_pct"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/v1/rsi/calibrate-nvme":
                    probe_mib = int(body.get("probe_mib_per_tier", 64))
                    raw_tiers = body.get("tiers_mib_s") or [64, 128, 256, 512]
                    tiers = tuple(int(t) for t in raw_tiers)
                    res = orchestrator.run_nvme_calibration(
                        probe_mib_per_tier=max(4, min(1024, probe_mib)),
                        tiers_mib_s=tiers,
                    )
                    self._send_json(200, res)
                    return

                if path == "/v1/rsi/reconcile":
                    res = orchestrator.reconcile_committed_knobs()
                    self._send_json(200, res)
                    return

                self._send_json(404, {"error": {"code": "not_found", "message": f"unknown route: {path}"}})
            except KeyError as exc:
                self._send_json(404, {"error": {"code": "not_found", "message": str(exc)}})
            except ValueError as exc:
                self._send_json(400, {"error": {"code": "invalid_request", "message": str(exc)}})
            except Exception as exc:
                self._send_json(500, {"error": {"code": "internal_error", "message": str(exc)}})

    return RsiRequestHandler


if hasattr(socketserver, "UnixStreamServer"):
    class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        allow_reuse_address = True

        def get_request(self) -> tuple[Any, Any]:
            req, _ = super().get_request()
            return req, ("127.0.0.1", 0)
else:
    ThreadingUnixHTTPServer = None  # type: ignore[misc,assignment]


class RsiControlServer:
    """Runs the RSI HTTP control plane on a shared Unix socket and/or loopback TCP port."""

    def __init__(
        self,
        orchestrator: RsiOrchestrator,
        unix_socket_path: Path | None = None,
        tcp_host: str | None = None,
        tcp_port: int | None = None,
        admin_token: str = "",
        tick_interval_s: float = 15.0,
    ) -> None:
        self.orchestrator = orchestrator
        self.unix_socket_path = Path(unix_socket_path) if unix_socket_path else None
        self.tcp_host = tcp_host
        self.tcp_port = tcp_port
        self.admin_token = admin_token
        self.tick_interval_s = max(1.0, float(tick_interval_s))

        self._unix_srv: Any = None
        self._tcp_srv: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self._stop_event = threading.Event()
        self.bound_tcp_port: int | None = None

    def start(self) -> None:
        handler_cls = _make_handler(self.orchestrator, self.admin_token)

        if self.unix_socket_path is not None and ThreadingUnixHTTPServer is not None:
            self.unix_socket_path.parent.mkdir(parents=True, exist_ok=True)
            if self.unix_socket_path.exists():
                self.unix_socket_path.unlink()
            old_umask = os.umask(0o077)
            try:
                self._unix_srv = ThreadingUnixHTTPServer(str(self.unix_socket_path), handler_cls)
                os.chmod(self.unix_socket_path, 0o600)
            finally:
                os.umask(old_umask)
            t = threading.Thread(target=self._unix_srv.serve_forever, name="rsi-unix-http", daemon=True)
            t.start()
            self._threads.append(t)

        if self.tcp_host is not None and self.tcp_port is not None:
            self._tcp_srv = ThreadingHTTPServer((self.tcp_host, int(self.tcp_port)), handler_cls)
            self.bound_tcp_port = int(self._tcp_srv.server_address[1])
            t = threading.Thread(target=self._tcp_srv.serve_forever, name="rsi-tcp-http", daemon=True)
            t.start()
            self._threads.append(t)

        sched = threading.Thread(target=self._scheduler_loop, name="rsi-scheduler", daemon=True)
        sched.start()
        self._threads.append(sched)

    def _scheduler_loop(self) -> None:
        # Best-effort immediate reconcile of persisted committed Class A knobs on startup
        try:
            self.orchestrator.reconcile_committed_knobs()
        except Exception:
            pass
        while not self._stop_event.wait(self.tick_interval_s):
            try:
                self.orchestrator.scheduler_tick()
            except Exception:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        if self._unix_srv is not None:
            self._unix_srv.shutdown()
            self._unix_srv.server_close()
            self._unix_srv = None
            if self.unix_socket_path and self.unix_socket_path.exists():
                try:
                    self.unix_socket_path.unlink()
                except OSError:
                    pass
        if self._tcp_srv is not None:
            self._tcp_srv.shutdown()
            self._tcp_srv.server_close()
            self._tcp_srv = None
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=2.0)
        self._threads.clear()
