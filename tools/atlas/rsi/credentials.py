"""Zero-plaintext 0600 credential loading and read-only AtlasFabric managed-instance discovery."""

from __future__ import annotations

import json
import os
import re
import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SAFE_INSTANCE_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")


def _validate_secret_file(path: Path, *, require_private_mode: bool = True) -> os.stat_result:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(f"secret file unreadable: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"refusing symlink secret file: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"secret path is not a regular file: {path}")
    if require_private_mode and os.name == "posix":
        if (st.st_mode & 0o077) != 0:
            raise PermissionError(
                f"secret file {path} has overly permissive mode {oct(st.st_mode & 0o777)}; require 0600 or 0400"
            )
    return st


def _parse_token_text(raw: str, fmt: str = "auto") -> str:
    text = raw.strip()
    if not text:
        return ""
    if fmt in ("config", "auto") and text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON config secret file must contain an object")
        for key in ("admin-token", "admin_token"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                tok = val.strip()
                if "\n" in tok or "\r" in tok:
                    raise ValueError("admin-token must be single-line")
                return tok
        return ""
    if fmt == "raw":
        if "\n" in text or "\r" in text:
            raise ValueError("raw token file must be single-line")
        return text
    # INI format (`admin-token = ...`), matching atlasinfer-serve --config and AtlasFabric serve.conf
    found_kv = False
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith(";"):
            continue
        if "=" in s:
            found_kv = True
            k, _, v = s.partition("=")
            key = k.strip().lower()
            if key in ("admin-token", "admin_token"):
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                if "\n" in val or "\r" in val:
                    raise ValueError("admin-token must be single-line")
                return val
    if fmt == "auto" and not found_kv and "\n" not in text and "\r" not in text:
        return text
    return ""


def read_admin_token_from_file(
    path: str | Path,
    *,
    fmt: str = "auto",
    require_private_mode: bool = True,
) -> str:
    """Reads an admin token from a 0600 regular file (raw token or serve.conf INI/JSON)."""
    p = Path(path)
    _validate_secret_file(p, require_private_mode=require_private_mode)
    raw = p.read_text(encoding="utf-8")
    return _parse_token_text(raw, fmt=fmt)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _select_atlasfabric_engine_spec(
    engines_cfg: dict[str, Any], deployment_id: str | None
) -> tuple[str, dict[str, Any]] | None:
    engines = engines_cfg.get("engines")
    if isinstance(engines, dict):
        if deployment_id:
            spec = engines.get(deployment_id)
            return (deployment_id, spec) if isinstance(spec, dict) else None
        matches = [
            (eid, spec)
            for eid, spec in engines.items()
            if isinstance(spec, dict) and spec.get("managed_adapter") == "atlasinfer"
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            matches.sort(key=lambda item: item[0])
            return matches[0]
    elif isinstance(engines, list):
        candidates = []
        for spec in engines:
            if not isinstance(spec, dict):
                continue
            eid = str(spec.get("id") or "")
            if deployment_id and eid == deployment_id:
                return eid, spec
            if not deployment_id and spec.get("managed_adapter") == "atlasinfer":
                candidates.append((eid, spec))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0]
    return None


def discover_atlasfabric_target(
    af_root: str | Path,
    deployment_id: str | None = None,
    *,
    require_private_mode: bool = True,
) -> dict[str, Any] | None:
    """Read-only discovery of an AtlasFabric 0.1.72+ managed AtlasInfer instance.

    Reads:
      - `<root>/config/engines.json` (data port, admin port, managed_adapter)
      - `<root>/data/engines-state.json` (instance_id, generation, admin_config_path)
      - `<root>/secrets/engines/<instance_id>.conf` (0600 admin-token)
    Never mutates any AtlasFabric file.
    """
    root = Path(af_root)
    cfg = _read_json_if_exists(root / "config" / "engines.json")
    if cfg is None:
        return None
    selected = _select_atlasfabric_engine_spec(cfg, deployment_id)
    if selected is None:
        return None
    eid, spec = selected
    if spec.get("managed_adapter") != "atlasinfer":
        return None

    data_port = spec.get("port")
    admin_port = spec.get("admin_port")
    if not isinstance(data_port, int) or isinstance(data_port, bool) or not (1 <= data_port <= 65535):
        return None
    if not isinstance(admin_port, int) or isinstance(admin_port, bool) or not (1 <= admin_port <= 65535):
        return None

    state_doc = _read_json_if_exists(root / "data" / "engines-state.json") or {}
    entry = (state_doc.get("engines") or {}).get(eid) if isinstance(state_doc.get("engines"), dict) else None
    instance_id = entry.get("instance_id") if isinstance(entry, dict) else None
    generation = entry.get("generation") if isinstance(entry, dict) else None

    cfg_path: Path | None = None
    if isinstance(entry, dict) and isinstance(entry.get("admin_config_path"), str) and entry["admin_config_path"]:
        cfg_path = Path(entry["admin_config_path"])
    elif isinstance(instance_id, str) and _SAFE_INSTANCE_RE.fullmatch(instance_id):
        candidate = root / "secrets" / "engines" / f"{instance_id}.conf"
        if candidate.exists():
            cfg_path = candidate

    token = ""
    if cfg_path is not None and cfg_path.exists():
        token = read_admin_token_from_file(
            cfg_path, fmt="config", require_private_mode=require_private_mode
        )

    return {
        "deployment_id": eid,
        "data_url": f"http://127.0.0.1:{data_port}",
        "admin_url": f"http://127.0.0.1:{admin_port}",
        "instance_id": instance_id,
        "generation": generation,
        "admin_config_path": str(cfg_path) if cfg_path else None,
        "admin_token": token,
    }


@dataclass
class ResolvedEndpoint:
    data_url: str
    admin_url: str
    admin_token: str
    deployment_id: str | None = None
    instance_id: str | None = None
    generation: int | None = None
    source: str = "static"


class DynamicEndpointCredentials:
    """Thread-safe live token & endpoint provider supporting 0600 files and AtlasFabric rotation."""

    def __init__(
        self,
        *,
        data_url: str = "http://127.0.0.1:18090",
        admin_url: str = "http://127.0.0.1:18091",
        admin_token: str = "",
        admin_token_file: Path | None = None,
        engine_config_file: Path | None = None,
        atlasfabric_root: Path | None = None,
        deployment_id: str | None = None,
        require_private_mode: bool = True,
    ) -> None:
        self._fallback_data_url = data_url.rstrip("/")
        self._fallback_admin_url = admin_url.rstrip("/")
        self._static_token = admin_token
        self._token_file = Path(admin_token_file) if admin_token_file else None
        self._config_file = Path(engine_config_file) if engine_config_file else None
        self._af_root = Path(atlasfabric_root) if atlasfabric_root else None
        self._deployment_id = deployment_id
        self._require_private_mode = require_private_mode

        self._lock = threading.RLock()
        self._cached_file_sig: tuple[int, int, int] | None = None
        self._cached_file_token: str = ""
        self._last_resolved = ResolvedEndpoint(
            data_url=self._fallback_data_url,
            admin_url=self._fallback_admin_url,
            admin_token=self._static_token,
            deployment_id=self._deployment_id,
            source="static",
        )
        # Validate eagerly when an explicit secret file is configured
        if self._token_file is not None or self._config_file is not None or self._af_root is not None:
            self.resolve()

    def _read_cached_file(self, path: Path, fmt: str) -> str:
        st = _validate_secret_file(path, require_private_mode=self._require_private_mode)
        sig = (st.st_ino, st.st_mtime_ns, st.st_size)
        if self._cached_file_sig == sig:
            return self._cached_file_token
        tok = _parse_token_text(path.read_text(encoding="utf-8"), fmt=fmt)
        self._cached_file_sig = sig
        self._cached_file_token = tok
        return tok

    def resolve(self) -> ResolvedEndpoint:
        with self._lock:
            if self._af_root is not None:
                found = discover_atlasfabric_target(
                    self._af_root,
                    self._deployment_id,
                    require_private_mode=self._require_private_mode,
                )
                if found is not None:
                    self._last_resolved = ResolvedEndpoint(
                        data_url=found["data_url"],
                        admin_url=found["admin_url"],
                        admin_token=found["admin_token"],
                        deployment_id=found["deployment_id"],
                        instance_id=found["instance_id"],
                        generation=found["generation"],
                        source="atlasfabric_managed",
                    )
                    return self._last_resolved
                return self._last_resolved

            if self._config_file is not None:
                tok = self._read_cached_file(self._config_file, "config")
                self._last_resolved = ResolvedEndpoint(
                    data_url=self._fallback_data_url,
                    admin_url=self._fallback_admin_url,
                    admin_token=tok,
                    source="engine_config_file",
                )
                return self._last_resolved

            if self._token_file is not None:
                tok = self._read_cached_file(self._token_file, "raw")
                self._last_resolved = ResolvedEndpoint(
                    data_url=self._fallback_data_url,
                    admin_url=self._fallback_admin_url,
                    admin_token=tok,
                    source="admin_token_file",
                )
                return self._last_resolved

            return self._last_resolved

    def current_token(self) -> str:
        return self.resolve().admin_token
