"""Sub-millisecond foreground-traffic preemption guard for idle RSI trials."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any


class PreemptedError(RuntimeError):
    """Raised immediately when real foreground traffic preempts an idle RSI trial."""

    def __init__(self, reason: str, detect_ms: float = 0.0, restore_ms: float = 0.0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detect_ms = detect_ms
        self.restore_ms = restore_ms


def _build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def make_admin_headers(admin_token: str = "", include_json: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    if include_json:
        headers["Content-Type"] = "application/json"
    if admin_token:
        headers["Authorization"] = f"Bearer {admin_token}"
        headers["X-Atlas-Admin-Token"] = admin_token
    return headers


def make_probe_headers(admin_token: str = "", request_id: str | None = None) -> dict[str, str]:
    headers = make_admin_headers(admin_token, include_json=True)
    headers["X-Atlas-Rsi-Probe"] = "1"
    if request_id:
        headers["X-Request-Id"] = request_id
    return headers


def http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, Any]:
    opener = _build_opener()
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req_headers = dict(headers or {})
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


class PreemptionGuard:
    """Watches :8081 /v1/rsi/preempt-watch on a background thread and cancels probes on arrival.

    The exact millisecond a real foreground user request arrives on :8080:
      1. The C++ server increments foreground_request_seq and wakes /v1/rsi/preempt-watch (<1ms).
      2. This guard sets preempted_event, cancels every in-flight RSI probe via
         POST /v1/requests/:id/cancel, and atomically restores baseline Class A knobs.
    """

    def __init__(
        self,
        admin_url: str,
        data_url: str,
        admin_token: str = "",
        baseline_knobs: dict[str, Any] | None = None,
        watch_timeout_ms: int = 1500,
    ) -> None:
        self.admin_url = admin_url.rstrip("/")
        self.data_url = data_url.rstrip("/")
        self.admin_token = admin_token
        self.baseline_knobs = dict(baseline_knobs) if baseline_knobs else None
        self.watch_timeout_ms = max(50, min(5000, int(watch_timeout_ms)))

        self._stop_event = threading.Event()
        self.preempted_event = threading.Event()
        self._lock = threading.Lock()
        self._active_probe_ids: set[str] = set()
        self._thread: threading.Thread | None = None

        self.start_seq: int = 0
        self.observed_seq: int = 0
        self.preempt_reason: str = ""
        self.preempt_detected_at: float | None = None
        self.restore_elapsed_ms: float = 0.0
        self.cancelled_probe_ids: list[str] = []
        self._knobs_dirty = False

    def mark_knobs_dirty(self, dirty: bool = True) -> None:
        with self._lock:
            self._knobs_dirty = dirty

    def register_probe(self, request_id: str) -> None:
        with self._lock:
            self._active_probe_ids.add(request_id)

    def unregister_probe(self, request_id: str) -> None:
        with self._lock:
            self._active_probe_ids.discard(request_id)

    def is_preempted(self) -> bool:
        return self.preempted_event.is_set()

    def check_or_raise(self) -> None:
        if self.preempted_event.is_set():
            raise PreemptedError(
                self.preempt_reason or "foreground traffic arrived",
                restore_ms=self.restore_elapsed_ms,
            )

    def _query_initial_seq(self) -> tuple[int, int]:
        code, body = http_json("GET", f"{self.admin_url}/v1/status", timeout=5.0)
        if code == 200 and isinstance(body, dict):
            seq = int(body.get("foreground_request_seq", 0))
            fg_active = int(body.get("foreground_active_requests", body.get("active_requests", 0)))
            return seq, fg_active
        return 0, 0

    def _cancel_active_probes_and_restore(self, reason: str) -> None:
        t0 = time.monotonic()
        with self._lock:
            probe_ids = list(self._active_probe_ids)
            dirty = self._knobs_dirty
            self._knobs_dirty = False
            if not self.preempt_reason:
                self.preempt_reason = reason
            if self.preempt_detected_at is None:
                self.preempt_detected_at = t0
        self.preempted_event.set()

        headers = make_admin_headers(self.admin_token, include_json=True)
        for req_id in probe_ids:
            try:
                http_json(
                    "POST",
                    f"{self.data_url}/v1/requests/{req_id}/cancel",
                    payload={},
                    headers=headers,
                    timeout=1.5,
                )
                self.cancelled_probe_ids.append(req_id)
            except Exception:
                pass

        if dirty:
            try:
                if self.baseline_knobs:
                    http_json(
                        "PATCH",
                        f"{self.admin_url}/admin/runtime-knobs",
                        payload={"changes": self.baseline_knobs},
                        headers=headers,
                        timeout=2.0,
                    )
                else:
                    http_json(
                        "POST",
                        f"{self.admin_url}/admin/runtime-knobs/reset",
                        payload={},
                        headers=headers,
                        timeout=2.0,
                    )
            except Exception:
                pass
        self.restore_elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    def _watch_loop(self) -> None:
        opener = _build_opener()
        while not self._stop_event.is_set() and not self.preempted_event.is_set():
            url = (
                f"{self.admin_url}/v1/rsi/preempt-watch"
                f"?since_seq={self.start_seq}&timeout_ms={self.watch_timeout_ms}"
            )
            try:
                req = urllib.request.Request(url, method="GET")
                with opener.open(req, timeout=(self.watch_timeout_ms / 1000.0) + 3.0) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        self.observed_seq = int(data.get("foreground_request_seq", self.observed_seq))
                        if data.get("preempted") or int(data.get("foreground_active_requests", 0)) > 0:
                            self._cancel_active_probes_and_restore(
                                f"foreground request arrived (seq {self.start_seq} -> {self.observed_seq})"
                            )
                            return
                        continue
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    # Fallback for older servers or unit mocks without /v1/rsi/preempt-watch
                    seq, fg_active = self._query_initial_seq()
                    self.observed_seq = seq
                    if fg_active > 0 or seq > self.start_seq:
                        self._cancel_active_probes_and_restore("foreground activity detected (poll fallback)")
                        return
                    self._stop_event.wait(0.05)
                    continue
            except Exception:
                self._stop_event.wait(0.05)

    def start(self) -> None:
        seq, fg_active = self._query_initial_seq()
        self.start_seq = seq
        self.observed_seq = seq
        if fg_active > 0:
            self._cancel_active_probes_and_restore("foreground request already active at trial start")
            return
        self._thread = threading.Thread(target=self._watch_loop, name="rsi-preempt-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)

    def __enter__(self) -> PreemptionGuard:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    def summary(self) -> dict[str, Any]:
        return {
            "preempted": self.is_preempted(),
            "reason": self.preempt_reason,
            "start_seq": self.start_seq,
            "observed_seq": self.observed_seq,
            "restore_elapsed_ms": self.restore_elapsed_ms,
            "cancelled_probes": list(self.cancelled_probe_ids),
        }
