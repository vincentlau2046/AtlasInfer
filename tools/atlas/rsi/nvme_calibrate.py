"""Class C NVMe pSLC write-rate knee calibrator for AtlasInfer RSI.

Measures concurrent random-read tail latency (simulating Qwen4 O_DIRECT PLE reads)
under stepped paced background writes on the target cache directory, identifying the
highest write bandwidth tier whose read P99 stays within the healthy budget (<= 15 ms).
Never touches model artifacts or live .img cache files; always unlinks probe files.
"""

from __future__ import annotations

import datetime as dt
import mmap
import os
import random
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from .preempt import PreemptionGuard

DEFAULT_TIERS_MIB_S = (64, 128, 256, 512)
READ_P99_BUDGET_MS = 15.0
CHUNK_BYTES = 1024 * 1024  # 1 MiB (matches adaptive PLE spill chunk size)
READ_BLOCK_BYTES = 4096


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def _open_read_probe(path: Path) -> tuple[int, bool]:
    """Opens read probe with O_DIRECT on Linux if supported, falling back cleanly."""
    flags = os.O_RDONLY
    direct_flag = getattr(os, "O_DIRECT", 0)
    if direct_flag:
        try:
            fd = os.open(str(path), flags | direct_flag)
            return fd, True
        except OSError:
            pass
    return os.open(str(path), flags), False


def _prepare_read_probe_file(path: Path, size_mib: int) -> None:
    total_bytes = max(4, size_mib) * CHUNK_BYTES
    block = os.urandom(CHUNK_BYTES)
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        for _ in range(total_bytes // CHUNK_BYTES):
            os.write(fd, block)
        os.fsync(fd)
        _fadvise_dontneed(fd, 0, total_bytes)
    finally:
        os.close(fd)


def calibrate_nvme_knee(
    cache_dir: Path,
    tiers_mib_s: tuple[int, ...] = DEFAULT_TIERS_MIB_S,
    probe_mib_per_tier: int = 128,
    read_file_mib: int = 32,
    read_samples_per_tier: int = 48,
    p99_budget_ms: float = READ_P99_BUDGET_MS,
    preempt_guard: PreemptionGuard | None = None,
) -> dict[str, Any]:
    """Runs stepped paced-write + concurrent random-read tail-latency calibration."""
    work_dir = Path(cache_dir) / "rsi"
    work_dir.mkdir(parents=True, exist_ok=True)
    read_probe = work_dir / f".nvme_read_probe_{os.getpid()}.bin"
    write_probe = work_dir / f".nvme_write_probe_{os.getpid()}.bin"

    t_start = time.monotonic()
    tiers_sorted = tuple(sorted(set(int(t) for t in tiers_mib_s if int(t) > 0)))
    if not tiers_sorted:
        tiers_sorted = DEFAULT_TIERS_MIB_S
    chunks_per_tier = max(4, int(probe_mib_per_tier))
    read_mib = max(4, int(read_file_mib))
    max_read_blocks = (read_mib * CHUNK_BYTES) // READ_BLOCK_BYTES

    tier_results: list[dict[str, Any]] = []
    direct_io_used = False
    preempted = False

    try:
        if preempt_guard:
            preempt_guard.check_or_raise()
        _prepare_read_probe_file(read_probe, read_mib)

        # Page-aligned read buffer for O_DIRECT compatibility on Linux
        read_buf = mmap.mmap(-1, READ_BLOCK_BYTES)
        write_payload = b"\xa5" * CHUNK_BYTES
        rng = random.Random(42)

        try:
            rfd, direct_io_used = _open_read_probe(read_probe)
            try:
                # 1. Measure baseline idle random read latency (0 MiB/s write load)
                idle_lat_ms: list[float] = []
                for _ in range(max(16, read_samples_per_tier)):
                    if preempt_guard:
                        preempt_guard.check_or_raise()
                    off = rng.randrange(0, max_read_blocks) * READ_BLOCK_BYTES
                    if not direct_io_used:
                        _fadvise_dontneed(rfd, off, READ_BLOCK_BYTES)
                    rt0 = time.monotonic()
                    os.lseek(rfd, off, os.SEEK_SET)
                    _ = os.read(rfd, READ_BLOCK_BYTES) if not direct_io_used else os.readv(rfd, [read_buf])
                    idle_lat_ms.append((time.monotonic() - rt0) * 1000.0)

                baseline_read = {
                    "samples": len(idle_lat_ms),
                    "p50_ms": _percentile(idle_lat_ms, 50.0),
                    "p95_ms": _percentile(idle_lat_ms, 95.0),
                    "p99_ms": _percentile(idle_lat_ms, 99.0),
                    "max_ms": round(max(idle_lat_ms) if idle_lat_ms else 0.0, 3),
                }

                # 2. Step through paced write tiers while sampling concurrent random reads
                for tier in tiers_sorted:
                    if preempt_guard:
                        preempt_guard.check_or_raise()

                    stop_reads = threading.Event()
                    read_lat_ms: list[float] = []
                    read_err: list[str] = []

                    def _reader_worker() -> None:
                        local_rng = random.Random(1000 + tier)
                        local_buf = mmap.mmap(-1, READ_BLOCK_BYTES)
                        try:
                            while not stop_reads.is_set() and len(read_lat_ms) < max(read_samples_per_tier, 256):
                                if preempt_guard and preempt_guard.is_preempted():
                                    break
                                off = local_rng.randrange(0, max_read_blocks) * READ_BLOCK_BYTES
                                if not direct_io_used:
                                    _fadvise_dontneed(rfd, off, READ_BLOCK_BYTES)
                                rt0 = time.monotonic()
                                try:
                                    if direct_io_used:
                                        os.preadv(rfd, [local_buf], off)
                                    else:
                                        os.pread(rfd, READ_BLOCK_BYTES, off)
                                except OSError as exc:
                                    read_err.append(str(exc))
                                    break
                                read_lat_ms.append((time.monotonic() - rt0) * 1000.0)
                                time.sleep(0.005)
                        finally:
                            local_buf.close()

                    reader = threading.Thread(target=_reader_worker, daemon=True)
                    reader.start()
                    wfd = os.open(str(write_probe), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                    tier_t0 = time.monotonic()
                    bytes_written = 0
                    try:
                        for idx in range(chunks_per_tier):
                            if preempt_guard and preempt_guard.is_preempted():
                                preempted = True
                                break
                            os.write(wfd, write_payload)
                            bytes_written += CHUNK_BYTES
                            if (idx + 1) % 4 == 0:
                                os.fdatasync(wfd) if hasattr(os, "fdatasync") else os.fsync(wfd)
                                _fadvise_dontneed(wfd, 0, bytes_written)
                            target_elapsed = (bytes_written / (1024.0 * 1024.0)) / float(tier)
                            actual_elapsed = time.monotonic() - tier_t0
                            if target_elapsed > actual_elapsed:
                                time.sleep(min(0.25, target_elapsed - actual_elapsed))
                        if not preempted:
                            os.fdatasync(wfd) if hasattr(os, "fdatasync") else os.fsync(wfd)
                            _fadvise_dontneed(wfd, 0, bytes_written)
                    finally:
                        os.close(wfd)
                        stop_reads.set()
                        reader.join(timeout=2.0)

                    if preempted:
                        preempt_guard.check_or_raise()  # type: ignore[union-attr]

                    tier_s = max(1e-6, time.monotonic() - tier_t0)
                    achieved_mib_s = round((bytes_written / (1024.0 * 1024.0)) / tier_s, 2)
                    p50 = _percentile(read_lat_ms, 50.0)
                    p95 = _percentile(read_lat_ms, 95.0)
                    p99 = _percentile(read_lat_ms, 99.0)
                    rmax = round(max(read_lat_ms) if read_lat_ms else 0.0, 3)
                    healthy = (p99 <= p99_budget_ms) and not read_err
                    tier_results.append({
                        "target_write_mib_s": tier,
                        "achieved_write_mib_s": achieved_mib_s,
                        "bytes_written": bytes_written,
                        "duration_s": round(tier_s, 3),
                        "read_samples": len(read_lat_ms),
                        "read_p50_ms": p50,
                        "read_p95_ms": p95,
                        "read_p99_ms": p99,
                        "read_max_ms": rmax,
                        "within_budget": healthy,
                        "read_errors": read_err[:3],
                    })
            finally:
                os.close(rfd)
        finally:
            read_buf.close()
    finally:
        for p in (read_probe, write_probe):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    healthy_tiers = [t for t in tier_results if t["within_budget"]]
    if healthy_tiers:
        best = max(healthy_tiers, key=lambda t: t["target_write_mib_s"])
        knee_mib_s = int(best["target_write_mib_s"])
        recommended_pause_ms = 25.0 if best["read_p99_ms"] <= 8.0 else 18.0
    else:
        knee_mib_s = min(tiers_sorted)
        recommended_pause_ms = 15.0

    # If the highest tested tier remained comfortably under budget (<= 50% of budget),
    # adaptive PLE throttling (0 = unlimited unless PLE spikes) or high cap is safe.
    max_tier = max(tiers_sorted)
    max_tier_row = next((t for t in tier_results if t["target_write_mib_s"] == max_tier), None)
    if max_tier_row and max_tier_row["within_budget"] and max_tier_row["read_p99_ms"] <= p99_budget_ms * 0.5:
        recommended_write_mib_s = max_tier
    else:
        recommended_write_mib_s = knee_mib_s

    return {
        "schema_version": 1,
        "calibrated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cache_dir": str(Path(cache_dir)),
        "direct_io_used": direct_io_used,
        "p99_budget_ms": p99_budget_ms,
        "probe_mib_per_tier": chunks_per_tier,
        "duration_s": round(time.monotonic() - t_start, 2),
        "baseline_idle_read": baseline_read,
        "tiers": tier_results,
        "recommended_knobs": {
            "disk_kv_write_mib_s": recommended_write_mib_s,
            "ple_backoff_pause_ms": recommended_pause_ms,
        },
        "summary": (
            f"NVMe pSLC knee calibrated at {recommended_write_mib_s} MiB/s "
            f"(O_DIRECT={direct_io_used}, budget P99<={p99_budget_ms:.1f} ms; "
            f"recommended ple_backoff_pause_ms={recommended_pause_ms:.1f} ms)."
        ),
    }
