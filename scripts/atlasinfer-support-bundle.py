#!/usr/bin/env python3
"""AtlasInfer commercial diagnostic bundle collector (atlasinfer-support-bundle).

Collects a privacy-safe, redacted .tar.gz support bundle containing:
  - /v1/status, /metrics, /debug/{config,memory,slots,cache,profile}
  - ORIGIN.json & atlasinfer-doctor JSON summary
  - nvidia-smi summary (with GPU UUIDs redacted)
  - Sanitized docker inspect & container log tail (optional --container)

Strict privacy contract:
  - Never collects prompts, completions, message histories, or request payloads.
  - Redacts Bearer tokens, API keys, --admin-token/--api-key flags, secret env vars,
    GPU UUIDs, and host usernames across every file in the archive.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]

REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # HTTP Authorization / API key headers
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s\"',;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:x-api-key|x-atlas-admin-token|api[-_]?key)\s*[:=]\s*)[^\s\"',;]+"), r"\1[REDACTED]"),
    # CLI secret flags (--admin-token foo, --admin-token=foo, --api-key bar)
    (re.compile(r"(--(?:admin-token|api-key|hf-token|token)(?:=|\s+))[^\s\"',;\]]+"), r"\1[REDACTED]"),
    # JSON fields carrying tokens/secrets
    (re.compile(r'(?i)("(?:api_key|admin_token|token|secret|password|authorization|x-api-key)"\s*:\s*")[^"]*(")'), r"\1[REDACTED]\2"),
    # Secret environment variables (KEY=val)
    (re.compile(r"(?im)^([A-Z0-9_]*(?:TOKEN|SECRET|KEY|PASSWORD|PASSWD|AUTH|CREDENTIAL)[A-Z0-9_]*)=.*$"), r"\1=[REDACTED]"),
    # Well-known token prefixes
    (re.compile(r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})\b"), "[REDACTED_TOKEN]"),
    # NVIDIA GPU / MIG UUIDs
    (re.compile(r"\b(?:MIG-)?GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "GPU-[REDACTED]"),
    # Host usernames in /home/<user> or /Users/<user>
    (re.compile(r"(/(?:home|Users)/)[^/\s\"',;:\]]+"), r"\1[USER]"),
]

ADMIN_ENDPOINTS: list[tuple[str, str]] = [
    ("health.json", "/health"),
    ("v1_status.json", "/v1/status"),
    ("debug_config.json", "/debug/config"),
    ("debug_memory.json", "/debug/memory"),
    ("debug_slots.json", "/debug/slots"),
    ("debug_cache.json", "/debug/cache"),
    ("debug_profile.json", "/debug/profile"),
    ("metrics.prom", "/metrics"),
]


def redact_text(text: str) -> str:
    out = text
    for pattern, repl in REDACTION_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def sanitize_docker_inspect(raw_json: str) -> str:
    """Parse docker inspect output, scrub env secrets & Cmd tokens, and redact text."""
    try:
        parsed = json.loads(raw_json)
    except Exception:
        return redact_text(raw_json)

    def _scrub_cmd(cmd: list[Any]) -> list[Any]:
        scrubbed: list[Any] = []
        mask_next = False
        for item in cmd:
            s = str(item)
            if mask_next:
                scrubbed.append("[REDACTED]")
                mask_next = False
                continue
            if s in ("--admin-token", "--api-key", "--hf-token", "--token"):
                scrubbed.append(s)
                mask_next = True
                continue
            scrubbed.append(redact_text(s))
        return scrubbed

    if isinstance(parsed, list):
        for obj in parsed:
            if not isinstance(obj, dict):
                continue
            cfg = obj.get("Config")
            if isinstance(cfg, dict):
                if isinstance(cfg.get("Env"), list):
                    safe_env = []
                    for entry in cfg["Env"]:
                        k, sep, v = str(entry).partition("=")
                        if any(tok in k.upper() for tok in ("TOKEN", "SECRET", "KEY", "PASS", "AUTH", "CRED")):
                            safe_env.append(f"{k}=[REDACTED]" if sep else k)
                        else:
                            safe_env.append(redact_text(str(entry)))
                    cfg["Env"] = safe_env
                if isinstance(cfg.get("Cmd"), list):
                    cfg["Cmd"] = _scrub_cmd(cfg["Cmd"])
                if isinstance(cfg.get("Entrypoint"), list):
                    cfg["Entrypoint"] = _scrub_cmd(cfg["Entrypoint"])
            if isinstance(obj.get("Args"), list):
                obj["Args"] = _scrub_cmd(obj["Args"])
    return redact_text(json.dumps(parsed, indent=2))


def default_http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return 0, f"error: {exc}"


def default_run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=20)
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{cmd[0]}: timed out"


def collect_support_bundle(
    *,
    output_path: Path,
    admin_url: str,
    data_url: str = "",
    container: str = "",
    log_tail: int = 500,
    repo_root: Path = ROOT,
    http_get: Callable[[str, float], tuple[int, str]] = default_http_get,
    run_cmd: Callable[[list[str]], tuple[int, str, str]] = default_run_cmd,
    extra_doctor_json: str | None = None,
) -> dict[str, Any]:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = f"atlasinfer-support-{ts}"
    files: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    # 1. ORIGIN.json (product version metadata)
    origin = repo_root / "ORIGIN.json"
    if origin.is_file():
        files["ORIGIN.json"] = redact_text(origin.read_text(encoding="utf-8", errors="replace"))
        records.append({"file": "ORIGIN.json", "source": "repo", "ok": True})

    # 2. Admin & Data endpoints (read-only metadata only; zero prompt/completion payloads)
    base_admin = admin_url.rstrip("/")
    for filename, path in ADMIN_ENDPOINTS:
        code, body = http_get(f"{base_admin}{path}", 5.0)
        files[f"admin/{filename}"] = redact_text(body)
        records.append({"file": f"admin/{filename}", "url_path": path, "http_status": code, "ok": code == 200})

    if data_url:
        code, body = http_get(f"{data_url.rstrip('/')}/healthz", 5.0)
        files["data/healthz.json"] = redact_text(body)
        records.append({"file": "data/healthz.json", "url_path": "/healthz", "http_status": code, "ok": code == 200})

    # 3. GPU snapshot (no UUIDs)
    rc, out, err = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,pstate,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks.sm,clocks.mem,power.draw",
        "--format=csv",
    ])
    files["host/nvidia_smi.txt"] = redact_text(out if rc == 0 else f"rc={rc}\n{err}\n{out}")
    records.append({"file": "host/nvidia_smi.txt", "source": "nvidia-smi", "ok": rc == 0})

    # 4. Doctor preflight JSON
    if extra_doctor_json is not None:
        files["host/doctor.json"] = redact_text(extra_doctor_json)
        records.append({"file": "host/doctor.json", "source": "atlasinfer-doctor", "ok": True})
    else:
        doctor_script = repo_root / "scripts/atlasinfer-doctor.py"
        if doctor_script.is_file():
            rc, out, err = run_cmd([sys.executable, str(doctor_script), "--allow-bound-ports", "--json"])
            files["host/doctor.json"] = redact_text(out if out.strip() else f"rc={rc}\n{err}")
            records.append({"file": "host/doctor.json", "source": "atlasinfer-doctor", "ok": rc in (0, 2)})

    # 5. Optional Docker container inspect & log tail (strictly redacted)
    if container:
        rc, out, err = run_cmd(["docker", "inspect", container])
        files["container/inspect.json"] = sanitize_docker_inspect(out) if rc == 0 else redact_text(f"rc={rc}\n{err}")
        records.append({"file": "container/inspect.json", "source": f"docker inspect {container}", "ok": rc == 0})

        rc, out, err = run_cmd(["docker", "logs", "--tail", str(log_tail), container])
        combined = out + ("\n" + err if err else "")
        files["container/logs_tail.txt"] = redact_text(combined)
        records.append({"file": "container/logs_tail.txt", "source": f"docker logs --tail {log_tail}", "ok": rc == 0})

    manifest = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bundle_prefix": prefix,
        "privacy_policy": "zero_prompts_zero_secrets_zero_gpu_uuids",
        "redaction_rules": len(REDACTION_PATTERNS),
        "artifacts": records,
    }
    files["manifest.json"] = json.dumps(manifest, indent=2) + "\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_path, "w:gz") as tar:
        for rel, content in sorted(files.items()):
            payload = content.encode("utf-8")
            info = tarfile.TarInfo(name=f"{prefix}/{rel}")
            info.size = len(payload)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))

    return {
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "file_count": len(files),
        "manifest": manifest,
    }


def main(argv: list[str] | None = None) -> int:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_out = Path(f"atlasinfer-support-{ts}.tar.gz")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admin-url", default=os.environ.get("ATLASINFER_ADMIN_URL", "http://127.0.0.1:18091"))
    parser.add_argument("--data-url", default=os.environ.get("ATLASINFER_DATA_URL", "http://127.0.0.1:18090"))
    parser.add_argument("--container", default="", help="Optional running Docker container name/id for redacted inspect & logs")
    parser.add_argument("--log-tail", type=int, default=500, help="Lines of container logs to include (default 500)")
    parser.add_argument("-o", "--output", type=Path, default=default_out, help="Output .tar.gz path")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON summary")
    args = parser.parse_args(argv)

    result = collect_support_bundle(
        output_path=args.output,
        admin_url=args.admin_url,
        data_url=args.data_url,
        container=args.container,
        log_tail=args.log_tail,
    )
    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Support bundle written: {result['output_path']} ({result['size_bytes']} bytes, {result['file_count']} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
