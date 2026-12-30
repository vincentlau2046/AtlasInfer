#!/usr/bin/env python3
"""AtlasInfer commercial host preflight checker (atlasinfer-doctor).

Validates GPU, driver, Docker/NVIDIA runtime, local OCI image, Cgroup v2 & memlock,
NVMe storage headroom & same-device PLE contention, loopback port availability, and
NInfer v3 model artifacts before deploying AtlasInfer.

Exit codes:
  0  All checks passed (ready to deploy)
  2  Passed with warnings (deployable, review advisories)
  1  One or more blocking failures detected
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import platform
import resource
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
NINFER_V3_MAGIC = b"NINFER\x00\x03"
NINFER_V4_MAGIC = b"NINFER\x00\x04"
NINFER_SUPPORTED_MAGICS: dict[bytes, str] = {
    NINFER_V3_MAGIC: "v3",
    NINFER_V4_MAGIC: "v4",
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "muse": {
        "label": "Muse Glimmer 1.5 30B NVFP4",
        "default_dir": "~/models/muse-glimmer-1.5-nvfp4",
        "default_cache": "~/.cache/atlasinfer/muse-glimmer-1.5",
        "files": [
            ("Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer", 10 * 1024**3),
        ],
        "has_disk_ple": False,
    },
    "qwen4": {
        "label": "Qwen4-35B-A3B NVFP4 + PLE",
        "default_dir": "~/models/qwen4-35b-a3b-ninfer",
        "default_cache": "~/.cache/atlasinfer/qwen4-35b",
        "files": [
            ("qwen4-35b-a3b-nvfp4.ninfer", 10 * 1024**3),
            ("Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer", 30 * 1024**3),
        ],
        "has_disk_ple": True,
    },
}


@dataclasses.dataclass
class CheckResult:
    id: str
    name: str
    status: str  # "pass" | "warn" | "fail" | "skip"
    detail: str
    remediation: str = ""
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
        }
        if self.remediation:
            out["remediation"] = self.remediation
        if self.metrics:
            out["metrics"] = self.metrics
        return out


@dataclasses.dataclass
class ProbeEnv:
    system: str = platform.system()
    machine: str = platform.machine()
    run_cmd: Callable[[list[str]], tuple[int, str, str]] = None  # type: ignore[assignment]
    port_free: Callable[[str, int], bool] = None  # type: ignore[assignment]
    disk_usage: Callable[[Path], tuple[int, int, int]] = None  # type: ignore[assignment]
    stat_dev: Callable[[Path], int | None] = None  # type: ignore[assignment]
    cgroup_v2_path: Path = Path("/sys/fs/cgroup/cgroup.controllers")
    memlock_limit: Callable[[], tuple[int, int]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.run_cmd is None:
            self.run_cmd = _default_run_cmd
        if self.port_free is None:
            self.port_free = _default_port_free
        if self.disk_usage is None:
            self.disk_usage = _default_disk_usage
        if self.stat_dev is None:
            self.stat_dev = _default_stat_dev
        if self.memlock_limit is None:
            self.memlock_limit = lambda: resource.getrlimit(resource.RLIMIT_MEMLOCK)


def _default_run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{cmd[0]}: timed out"


def _default_port_free(host: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _default_disk_usage(path: Path) -> tuple[int, int, int]:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.total, usage.used, usage.free


def _default_stat_dev(path: Path) -> int | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return os.stat(probe).st_dev
    except OSError:
        return None


def read_origin_version(repo_root: Path = ROOT) -> str:
    origin = repo_root / "ORIGIN.json"
    if origin.is_file():
        try:
            data = json.loads(origin.read_text(encoding="utf-8"))
            ver = str(data.get("version", "")).strip()
            if ver:
                return ver
        except Exception:
            pass
    return "0.2.23"


def detect_ninfer_magic(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            header = f.read(8)
        return NINFER_SUPPORTED_MAGICS.get(header)
    except OSError:
        return None


def check_v3_magic(path: Path) -> bool:
    return detect_ninfer_magic(path) is not None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[1].lstrip("*").strip()] = parts[0].lower()
    return out


def check_os_arch(env: ProbeEnv) -> CheckResult:
    if env.system == "Linux" and env.machine in ("x86_64", "amd64"):
        return CheckResult(
            id="os_arch",
            name="Host OS & Architecture",
            status="pass",
            detail=f"{env.system} {env.machine}",
            metrics={"system": env.system, "machine": env.machine},
        )
    return CheckResult(
        id="os_arch",
        name="Host OS & Architecture",
        status="fail",
        detail=f"Unsupported host {env.system} {env.machine} (expected Linux x86_64 for sm120a OCI)",
        remediation="Deploy AtlasInfer on a native Linux x86_64 GPU host.",
        metrics={"system": env.system, "machine": env.machine},
    )


def check_gpu(env: ProbeEnv, gpu_id: int) -> CheckResult:
    rc, out, err = env.run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0 or not out:
        return CheckResult(
            id="gpu_nvidia_smi",
            name="NVIDIA GPU & Driver",
            status="fail",
            detail=f"nvidia-smi unavailable (rc={rc}): {err or 'no output'}",
            remediation="Install NVIDIA Linux driver >= 570.x with Blackwell support and verify nvidia-smi.",
        )
    selected: dict[str, Any] | None = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if idx == gpu_id:
            selected = {
                "index": idx,
                "name": parts[1],
                "compute_cap": parts[2],
                "vram_total_mib": int(float(parts[3])),
                "vram_free_mib": int(float(parts[4])),
                "driver_version": parts[5],
            }
            break
    if selected is None:
        return CheckResult(
            id="gpu_nvidia_smi",
            name="NVIDIA GPU & Driver",
            status="fail",
            detail=f"GPU index {gpu_id} not found in nvidia-smi output",
            remediation="Set ATLASINFER_GPU_ID / --gpu to a valid GPU index.",
        )
    vram_mib = selected["vram_total_mib"]
    cc = selected["compute_cap"]
    if vram_mib < 16000:
        return CheckResult(
            id="gpu_nvidia_smi",
            name="NVIDIA GPU & Driver",
            status="fail",
            detail=(
                f"GPU {gpu_id} ({selected['name']}) has only {vram_mib} MiB VRAM "
                f"(>= 24 GiB required for 30B/35B NVFP4 models)"
            ),
            remediation="Use a 32 GB Blackwell GPU (RTX 5090 / 5090 D / RTX PRO).",
            metrics=selected,
        )
    if not cc.startswith("12."):
        return CheckResult(
            id="gpu_nvidia_smi",
            name="NVIDIA GPU & Driver",
            status="warn",
            detail=(
                f"GPU {gpu_id} ({selected['name']}, cc={cc}, {vram_mib} MiB VRAM, "
                f"driver {selected['driver_version']}) is not sm_120 (Blackwell)"
            ),
            remediation="Use a matching sm_XX image tag or rebuild with scripts/build-image.sh.",
            metrics=selected,
        )
    if vram_mib < 30000:
        return CheckResult(
            id="gpu_nvidia_smi",
            name="NVIDIA GPU & Driver",
            status="warn",
            detail=(
                f"GPU {gpu_id} ({selected['name']}, cc={cc}, {vram_mib} MiB VRAM, "
                f"driver {selected['driver_version']}) has < 32 GiB VRAM"
            ),
            remediation="Lower --max-context or --max-concurrency to fit within available VRAM.",
            metrics=selected,
        )
    return CheckResult(
        id="gpu_nvidia_smi",
        name="NVIDIA GPU & Driver",
        status="pass",
        detail=(
            f"GPU {gpu_id}: {selected['name']} (sm_{cc.replace('.', '')}, "
            f"{selected['vram_free_mib']}/{vram_mib} MiB free, driver {selected['driver_version']})"
        ),
        metrics=selected,
    )


def check_docker_and_nvidia_runtime(env: ProbeEnv) -> CheckResult:
    rc, out, err = env.run_cmd([
        "docker", "info", "--format", "{{.ServerVersion}}|{{.Runtimes}}|{{.CgroupVersion}}",
    ])
    if rc != 0 or not out:
        return CheckResult(
            id="docker_runtime",
            name="Docker & NVIDIA Container Toolkit",
            status="fail",
            detail=f"Docker daemon unreachable (rc={rc}): {err or 'no output'}",
            remediation="Start Docker daemon and grant current user Docker access.",
        )
    parts = out.split("|")
    server_ver = parts[0] if len(parts) > 0 else "unknown"
    runtimes = parts[1] if len(parts) > 1 else ""
    cgroup_ver = parts[2] if len(parts) > 2 else ""
    has_nvidia = "nvidia" in runtimes.lower()
    if not has_nvidia:
        return CheckResult(
            id="docker_runtime",
            name="Docker & NVIDIA Container Toolkit",
            status="warn",
            detail=f"Docker {server_ver} reachable (cgroup v{cgroup_ver}), but 'nvidia' runtime not listed in docker info",
            remediation="Install and configure nvidia-container-toolkit (nvidia-ctk runtime configure --runtime=docker).",
            metrics={"docker_version": server_ver, "cgroup_version": cgroup_ver, "nvidia_runtime": False},
        )
    return CheckResult(
        id="docker_runtime",
        name="Docker & NVIDIA Container Toolkit",
        status="pass",
        detail=f"Docker {server_ver} with nvidia runtime (cgroup v{cgroup_ver or '?'})",
        metrics={"docker_version": server_ver, "cgroup_version": cgroup_ver, "nvidia_runtime": True},
    )


def check_oci_image(env: ProbeEnv, image: str) -> CheckResult:
    rc, out, err = env.run_cmd(["docker", "image", "inspect", "--format", "{{.Id}}|{{.Size}}", image])
    if rc != 0 or not out:
        return CheckResult(
            id="oci_image",
            name="Local Offline OCI Image",
            status="fail",
            detail=f"Image '{image}' not present locally ({err or 'not found'})",
            remediation="Load offline tarball via `docker load -i atlasinfer-*.tar` or build via `scripts/build-image.sh`.",
            metrics={"image": image, "present": False},
        )
    parts = out.split("|")
    img_id = parts[0]
    size_mib = round(int(parts[1]) / (1024**2), 1) if len(parts) > 1 and parts[1].isdigit() else 0.0
    return CheckResult(
        id="oci_image",
        name="Local Offline OCI Image",
        status="pass",
        detail=f"{image} present ({size_mib} MiB, {img_id[:19]})",
        metrics={"image": image, "present": True, "id": img_id, "size_mib": size_mib},
    )


def check_cgroup_and_memlock(env: ProbeEnv) -> CheckResult:
    cg_v2 = env.cgroup_v2_path.is_file()
    soft, hard = env.memlock_limit()
    unlimited = (soft == resource.RLIM_INFINITY) or (hard == resource.RLIM_INFINITY)
    if not cg_v2 and env.system == "Linux":
        return CheckResult(
            id="cgroup_memlock",
            name="Cgroup v2 & Memlock Limits",
            status="warn",
            detail="Cgroup v2 controller file not detected; container memory accounting may be incomplete",
            remediation="Enable systemd unified cgroup v2 hierarchy on the Linux host.",
            metrics={"cgroup_v2": False, "memlock_soft": soft, "memlock_hard": hard},
        )
    if not unlimited:
        return CheckResult(
            id="cgroup_memlock",
            name="Cgroup v2 & Memlock Limits",
            status="warn",
            detail=f"Host shell memlock limit is {soft}/{hard} bytes (container launchers override with --ulimit memlock=-1:-1)",
            remediation="Ensure Docker daemon allows --ulimit memlock=-1:-1 for pinned host KV cache.",
            metrics={"cgroup_v2": cg_v2, "memlock_soft": soft, "memlock_hard": hard},
        )
    return CheckResult(
        id="cgroup_memlock",
        name="Cgroup v2 & Memlock Limits",
        status="pass",
        detail=f"cgroup_v2={'yes' if cg_v2 else 'n/a'}, memlock=unlimited",
        metrics={"cgroup_v2": cg_v2, "memlock_unlimited": True},
    )


def check_ports(env: ProbeEnv, data_port: int, admin_port: int, allow_bound: bool) -> CheckResult:
    if data_port == admin_port:
        return CheckResult(
            id="ports_loopback",
            name="Loopback Data & Admin Ports",
            status="fail",
            detail=f"Data port and admin port must be distinct (both {data_port})",
            remediation="Choose distinct ATLASINFER_DATA_PORT and ATLASINFER_ADMIN_PORT.",
            metrics={"data_port": data_port, "admin_port": admin_port},
        )
    data_free = env.port_free("127.0.0.1", data_port)
    admin_free = env.port_free("127.0.0.1", admin_port)
    if data_free and admin_free:
        return CheckResult(
            id="ports_loopback",
            name="Loopback Data & Admin Ports",
            status="pass",
            detail=f"127.0.0.1:{data_port} (data) and 127.0.0.1:{admin_port} (admin) available",
            metrics={"data_port": data_port, "admin_port": admin_port, "data_free": True, "admin_free": True},
        )
    busy = []
    if not data_free:
        busy.append(f"data:{data_port}")
    if not admin_free:
        busy.append(f"admin:{admin_port}")
    return CheckResult(
        id="ports_loopback",
        name="Loopback Data & Admin Ports",
        status="warn" if allow_bound else "fail",
        detail=f"Port(s) already in use on 127.0.0.1: {', '.join(busy)}",
        remediation="Stop the existing AtlasInfer instance or pass different --data-port / --admin-port.",
        metrics={"data_port": data_port, "admin_port": admin_port, "data_free": data_free, "admin_free": admin_free},
    )


def check_storage(
    env: ProbeEnv,
    model_key: str,
    model_dir: Path,
    cache_dir: Path,
    disk_kv_gib: int,
) -> CheckResult:
    spec = MODEL_SPECS[model_key]
    total, _used, free = env.disk_usage(cache_dir)
    free_gib = free / (1024**3)
    total_gib = total / (1024**3)
    model_dev = env.stat_dev(model_dir)
    cache_dev = env.stat_dev(cache_dir)
    same_dev = model_dev is not None and cache_dev is not None and model_dev == cache_dev
    metrics = {
        "cache_dir": str(cache_dir),
        "model_dir": str(model_dir),
        "disk_kv_gib": disk_kv_gib,
        "free_gib": round(free_gib, 2),
        "total_gib": round(total_gib, 2),
        "same_block_device": same_dev,
    }
    if cache_dir.exists() and not os.access(cache_dir, os.W_OK):
        return CheckResult(
            id=f"storage_{model_key}",
            name=f"Storage & NVMe Headroom ({model_key})",
            status="fail",
            detail=f"Cache directory {cache_dir} is not writable",
            remediation="Fix ownership/permissions or select a writable ATLASINFER_CACHE_DIR.",
            metrics=metrics,
        )
    if free_gib < disk_kv_gib + 2.0:
        return CheckResult(
            id=f"storage_{model_key}",
            name=f"Storage & NVMe Headroom ({model_key})",
            status="fail",
            detail=f"Only {free_gib:.1f} GiB free on {cache_dir} (need >= {disk_kv_gib + 2} GiB for --disk-kv-gib {disk_kv_gib} + headroom)",
            remediation="Free disk space, lower ATLASINFER_DISK_KV_GIB, or point ATLASINFER_CACHE_DIR to a larger NVMe volume.",
            metrics=metrics,
        )
    if same_dev and spec["has_disk_ple"]:
        return CheckResult(
            id=f"storage_{model_key}",
            name=f"Storage & NVMe Headroom ({model_key})",
            status="warn",
            detail=(
                f"{free_gib:.1f} GiB free on {cache_dir}, but model PLE table and spill cache share the same block device "
                "(4-tier adaptive PLE spill throttle active; separate NVMe recommended for lowest PLE P99)"
            ),
            remediation="Mount ATLASINFER_CACHE_DIR on a separate NVMe drive if available, or keep --disk-kv-async default.",
            metrics=metrics,
        )
    if free_gib < disk_kv_gib + 8.0:
        return CheckResult(
            id=f"storage_{model_key}",
            name=f"Storage & NVMe Headroom ({model_key})",
            status="warn",
            detail=f"{free_gib:.1f} GiB free on {cache_dir} (tight headroom over --disk-kv-gib {disk_kv_gib})",
            remediation="Keep at least 8 GiB free headroom above ATLASINFER_DISK_KV_GIB.",
            metrics=metrics,
        )
    return CheckResult(
        id=f"storage_{model_key}",
        name=f"Storage & NVMe Headroom ({model_key})",
        status="pass",
        detail=f"{free_gib:.1f} GiB free on {cache_dir} (quota {disk_kv_gib} GiB, same_device={same_dev})",
        metrics=metrics,
    )


def check_artifacts(
    model_key: str,
    model_dir: Path,
    verify_sha256: bool,
    allow_small: bool = False,
) -> CheckResult:
    spec = MODEL_SPECS[model_key]
    if not model_dir.is_dir():
        return CheckResult(
            id=f"artifacts_{model_key}",
            name=f"Model Artifacts ({spec['label']})",
            status="fail",
            detail=f"Model directory does not exist: {model_dir}",
            remediation=f"Download or convert {spec['label']} artifacts into {model_dir}.",
            metrics={"model_dir": str(model_dir)},
        )
    sums_path = model_dir / "SHA256SUMS"
    expected_sums = parse_sha256sums(sums_path) if sums_path.is_file() else {}
    checked_files: list[dict[str, Any]] = []
    for filename, min_bytes in spec["files"]:
        path = model_dir / filename
        if not path.is_file():
            return CheckResult(
                id=f"artifacts_{model_key}",
                name=f"Model Artifacts ({spec['label']})",
                status="fail",
                detail=f"Missing required artifact: {path}",
                remediation=f"Ensure {filename} is present and readable in {model_dir}.",
                metrics={"missing": str(path)},
            )
        size = path.stat().st_size
        if not allow_small and size < min_bytes:
            return CheckResult(
                id=f"artifacts_{model_key}",
                name=f"Model Artifacts ({spec['label']})",
                status="fail",
                detail=f"Artifact {filename} looks truncated ({size / 1024**3:.2f} GiB < {min_bytes / 1024**3:.0f} GiB)",
                remediation="Re-download or re-convert the artifact and verify SHA256SUMS.",
                metrics={"file": filename, "size_bytes": size},
            )
        magic_ver = detect_ninfer_magic(path)
        if magic_ver is None:
            return CheckResult(
                id=f"artifacts_{model_key}",
                name=f"Model Artifacts ({spec['label']})",
                status="fail",
                detail=f"Artifact {filename} does not have valid NInfer v3/v4 magic header",
                remediation="Verify file integrity and regenerate .ninfer artifact.",
                metrics={"file": filename, "magic_ok": False},
            )
        sha_status = "skipped"
        if verify_sha256:
            if filename not in expected_sums:
                sha_status = "missing_checksum"
            else:
                actual = sha256_file(path)
                if actual != expected_sums[filename]:
                    return CheckResult(
                        id=f"artifacts_{model_key}",
                        name=f"Model Artifacts ({spec['label']})",
                        status="fail",
                        detail=f"SHA-256 mismatch for {filename}: expected {expected_sums[filename][:12]}..., got {actual[:12]}...",
                        remediation="Re-download or re-convert the corrupted artifact.",
                        metrics={"file": filename, "sha256_ok": False},
                    )
                sha_status = "verified"
        checked_files.append({
            "file": filename,
            "size_gib": round(size / (1024**3), 2),
            "format": magic_ver,
            "magic_ok": True,
            "sha256": sha_status,
        })
    if verify_sha256 and any(f["sha256"] == "missing_checksum" for f in checked_files):
        return CheckResult(
            id=f"artifacts_{model_key}",
            name=f"Model Artifacts ({spec['label']})",
            status="warn",
            detail=f"NInfer magic OK for {len(checked_files)} file(s), but SHA256SUMS missing entry",
            remediation="Generate SHA256SUMS via tools/atlas/verify_artifact.py --write-manifest.",
            metrics={"files": checked_files},
        )
    return CheckResult(
        id=f"artifacts_{model_key}",
        name=f"Model Artifacts ({spec['label']})",
        status="pass",
        detail=", ".join(f"{f['file']} ({f['size_gib']} GiB, {f['format']} OK, sha={f['sha256']})" for f in checked_files),
        metrics={"files": checked_files},
    )


def run_doctor(
    *,
    models: list[str],
    gpu_id: int,
    image: str,
    data_port: int,
    admin_port: int,
    disk_kv_gib: int,
    model_dirs: dict[str, Path],
    cache_dirs: dict[str, Path],
    verify_sha256: bool = False,
    allow_bound_ports: bool = False,
    allow_small_artifacts: bool = False,
    env: ProbeEnv | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    probe = env or ProbeEnv()
    ver = version or read_origin_version()
    checks: list[CheckResult] = [
        check_os_arch(probe),
        check_gpu(probe, gpu_id),
        check_docker_and_nvidia_runtime(probe),
        check_oci_image(probe, image),
        check_cgroup_and_memlock(probe),
        check_ports(probe, data_port, admin_port, allow_bound=allow_bound_ports),
    ]
    for model_key in models:
        checks.append(check_storage(probe, model_key, model_dirs[model_key], cache_dirs[model_key], disk_kv_gib))
        checks.append(
            check_artifacts(
                model_key,
                model_dirs[model_key],
                verify_sha256=verify_sha256,
                allow_small=allow_small_artifacts,
            )
        )
    summary = {s: sum(1 for c in checks if c.status == s) for s in ("pass", "warn", "fail", "skip")}
    overall = "blocked" if summary["fail"] > 0 else ("warnings" if summary["warn"] > 0 else "ready")
    return {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "atlasinfer_version": ver,
        "expected_image": image,
        "overall": overall,
        "summary": summary,
        "checks": [c.to_dict() for c in checks],
    }


def format_human(report: dict[str, Any]) -> str:
    lines = [
        f"AtlasInfer Doctor v{report['atlasinfer_version']} | image={report['expected_image']} | overall={report['overall'].upper()}",
        "-" * 96,
    ]
    for c in report["checks"]:
        tag = f"[{c['status'].upper():4s}]"
        lines.append(f"{tag} {c['name']:<38s} {c['detail']}")
        if c.get("remediation") and c["status"] in ("warn", "fail"):
            lines.append(f"       -> {c['remediation']}")
    s = report["summary"]
    lines.append("-" * 96)
    lines.append(f"Summary: pass={s['pass']} warn={s['warn']} fail={s['fail']} skip={s['skip']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    version = read_origin_version()
    default_image = os.environ.get("ATLASINFER_IMAGE", f"atlasinfer:{version}-sm120a")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("muse", "qwen4", "both"), default="muse")
    parser.add_argument("--gpu", type=int, default=int(os.environ.get("ATLASINFER_GPU_ID", "0")))
    parser.add_argument("--image", default=default_image)
    parser.add_argument("--data-port", type=int, default=int(os.environ.get("ATLASINFER_DATA_PORT", "18090")))
    parser.add_argument("--admin-port", type=int, default=int(os.environ.get("ATLASINFER_ADMIN_PORT", "18091")))
    parser.add_argument("--disk-kv-gib", type=int, default=int(os.environ.get("ATLASINFER_DISK_KV_GIB", "32")))
    parser.add_argument("--muse-model-dir", type=Path, default=Path(MODEL_SPECS["muse"]["default_dir"]).expanduser())
    parser.add_argument("--qwen4-model-dir", type=Path, default=Path(MODEL_SPECS["qwen4"]["default_dir"]).expanduser())
    parser.add_argument("--muse-cache-dir", type=Path, default=Path(MODEL_SPECS["muse"]["default_cache"]).expanduser())
    parser.add_argument("--qwen4-cache-dir", type=Path, default=Path(MODEL_SPECS["qwen4"]["default_cache"]).expanduser())
    parser.add_argument("--verify-sha256", action="store_true", help="Verify full SHA-256 against SHA256SUMS (slow on 40 GiB files)")
    parser.add_argument("--allow-bound-ports", action="store_true", help="Downgrade in-use ports from fail to warn (useful when checking an already running service)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)

    models = ["muse", "qwen4"] if args.model == "both" else [args.model]
    report = run_doctor(
        models=models,
        gpu_id=args.gpu,
        image=args.image,
        data_port=args.data_port,
        admin_port=args.admin_port,
        disk_kv_gib=args.disk_kv_gib,
        model_dirs={"muse": args.muse_model_dir, "qwen4": args.qwen4_model_dir},
        cache_dirs={"muse": args.muse_cache_dir, "qwen4": args.qwen4_cache_dir},
        verify_sha256=args.verify_sha256,
        allow_bound_ports=args.allow_bound_ports,
        version=version,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_human(report))
    if report["overall"] == "blocked":
        return 1
    if report["overall"] == "warnings":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
