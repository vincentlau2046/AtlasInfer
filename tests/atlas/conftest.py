"""Pytest fixtures for AtlasInfer containerized integration & contract tests."""

from __future__ import annotations

import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

import pytest

IMAGE = os.environ.get("ATLASINFER_IMAGE", "atlasinfer:qwen4-35b-0.2.14-sm120a")
MODEL_DIR = os.environ.get(
    "ATLASINFER_MODEL_DIR", os.path.expanduser("~/models/qwen4-35b-a3b-ninfer")
)
CACHE_DIR = os.environ.get(
    "ATLASINFER_CACHE_DIR", os.path.expanduser("~/projects/AtlasInfer/runs/smoke-cache")
)
DATA_PORT = int(os.environ.get("ATLASINFER_TEST_DATA_PORT", "18090"))
ADMIN_PORT = int(os.environ.get("ATLASINFER_TEST_ADMIN_PORT", "18091"))
MODEL_FILE = "/models/qwen4-35b-a3b-nvfp4.ninfer"
NGRAM_FILE = "/models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"


def http_get(url: str, timeout: float = 5.0) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        return err.code, body, (time.perf_counter() - t0) * 1000.0


def http_post_json(
    url: str, payload: dict, timeout: float = 30.0, headers: dict[str, str] | None = None
) -> tuple[int, str, float]:
    import json

    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        return err.code, body, (time.perf_counter() - t0) * 1000.0


def wait_ready(admin_port: int, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        try:
            code, body, _ = http_get(f"http://127.0.0.1:{admin_port}/health", timeout=2.0)
            if code == 200:
                return
            last_err = f"status={code} body={body[:120]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"AtlasInfer container did not become ready in {timeout_s}s: {last_err}")


def launch_serve_container(
    name: str,
    extra_serve_args: list[str] | None = None,
    extra_docker_args: list[str] | None = None,
    data_port: int = DATA_PORT,
    admin_port: int = ADMIN_PORT,
) -> str:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "-d", "--rm",
        "--name", name,
        "--gpus", "device=0",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--ulimit", "memlock=-1:-1",
        "--shm-size=1g",
        "-v", f"{MODEL_DIR}:/models:ro",
        "-v", f"{CACHE_DIR}:/cache:rw",
        "-p", f"127.0.0.1:{data_port}:8080",
        "-p", f"127.0.0.1:{admin_port}:8081",
    ]
    if extra_docker_args:
        cmd.extend(extra_docker_args)
    cmd.extend([
        IMAGE,
        "atlasinfer-serve", MODEL_FILE,
        "--ngram-table", NGRAM_FILE,
        "--ngram-residency", "disk",
        "--ngram-io", "direct",
        "--host-weight-policy=evict",
        "--kv-dtype", "nvfp4",
        "--max-context", "4096",
        "--spec", "none",
    ])
    if extra_serve_args:
        cmd.extend(extra_serve_args)
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    wait_ready(admin_port)
    return name


def stop_container(name: str) -> None:
    subprocess.run(["docker", "stop", "-t", "5", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@pytest.fixture(scope="module")
def serve_container() -> Iterator[dict]:
    name = "atlasinfer-test-contract"
    launch_serve_container(
        name,
        extra_serve_args=["--max-concurrency", "1", "--max-pending-requests", "0"],
    )
    try:
        yield {
            "name": name,
            "data_url": f"http://127.0.0.1:{DATA_PORT}",
            "admin_url": f"http://127.0.0.1:{ADMIN_PORT}",
        }
    finally:
        stop_container(name)
