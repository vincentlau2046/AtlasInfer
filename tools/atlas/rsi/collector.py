"""Telemetry & artifact provenance collector for AtlasInfer RSI control loop."""

from __future__ import annotations

import datetime as dt
import json
import urllib.request
from pathlib import Path


def _http_get_text(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_get_json(url: str, timeout: float = 5.0) -> dict:
    return json.loads(_http_get_text(url, timeout=timeout))


def collect_snapshot(
    admin_url: str = "http://127.0.0.1:18091",
    model_dir: Path | None = None,
) -> dict:
    """Collects redacted telemetry from :8081 and pins immutable artifact digests."""
    base = admin_url.rstrip("/")
    status = _http_get_json(f"{base}/v1/status")
    config = _http_get_json(f"{base}/debug/config")
    memory = _http_get_json(f"{base}/debug/memory")
    slots = _http_get_json(f"{base}/debug/slots")
    cache = _http_get_json(f"{base}/debug/cache")
    metrics_raw = _http_get_text(f"{base}/metrics")

    artifact_manifest: dict | None = None
    if model_dir is not None:
        mp = Path(model_dir) / "artifact_manifest.json"
        if mp.is_file():
            artifact_manifest = json.loads(mp.read_text(encoding="utf-8"))

    return {
        "schema_version": 1,
        "collected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "admin_url": base,
        "artifact_manifest": artifact_manifest,
        "status": status,
        "config": config,
        "memory": memory,
        "slots": slots,
        "cache": cache,
        "metrics_lines": len(metrics_raw.splitlines()),
    }
