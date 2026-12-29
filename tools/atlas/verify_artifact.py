#!/usr/bin/env python3
"""Golden NInfer v3 artifact, SHA256SUMS, and artifact_manifest.json verifier.

Validates that a model directory (e.g. ~/models/qwen4-35b-a3b-ninfer) contains:
  - qwen4-35b-a3b-nvfp4.ninfer (NInfer v3 magic, >= 10 GiB unless --allow-small)
  - Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer (NInfer v3 magic, >= 30 GiB unless --allow-small)
  - SHA256SUMS (covering both artifacts; hashes verified unless --fast)
  - artifact_manifest.json (machine-readable provenance & digests pinned by RSI ledger)

Also supports --write-manifest to generate SHA256SUMS and artifact_manifest.json once
artifacts have been converted/downloaded.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

NINFER_V3_MAGIC = b"NINFER\x00\x03"
DEFAULT_MODEL_FILE = "qwen4-35b-a3b-nvfp4.ninfer"
DEFAULT_NGRAM_FILE = "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"
MIN_MODEL_BYTES = 10 * 1024**3
MIN_NGRAM_BYTES = 30 * 1024**3
HASH_CHUNK_BYTES = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_v3_magic(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            header = f.read(len(NINFER_V3_MAGIC))
        return header == NINFER_V3_MAGIC
    except OSError:
        return False


def parse_sha256sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {raw!r}")
        digest, name = parts[0].lower(), parts[1].lstrip("*").strip()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA256 digest in SHA256SUMS: {digest!r}")
        out[name] = digest
    return out


def write_manifest(
    model_dir: Path,
    model_file: str,
    ngram_file: str,
    recipe: str,
    source_model_repo: str,
    source_ngram_repo: str,
) -> dict:
    model_path = model_dir / model_file
    ngram_path = model_dir / ngram_file
    for p in (model_path, ngram_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing artifact for manifest generation: {p}")
        if not check_v3_magic(p):
            raise ValueError(f"Invalid NInfer v3 magic header: {p}")

    model_sha = sha256_file(model_path)
    ngram_sha = sha256_file(ngram_path)

    sums_text = f"{model_sha}  {model_file}\n{ngram_sha}  {ngram_file}\n"
    (model_dir / "SHA256SUMS").write_text(sums_text, encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "recipe": recipe,
        "source_model_repo": source_model_repo,
        "source_ngram_repo": source_ngram_repo,
        "model": {
            "filename": model_file,
            "size_bytes": model_path.stat().st_size,
            "sha256": model_sha,
            "format": "ninfer-v3",
        },
        "ngram_table": {
            "filename": ngram_file,
            "size_bytes": ngram_path.stat().st_size,
            "sha256": ngram_sha,
            "format": "ninfer-v3",
            "dtype": "bf16",
            "residency_recommended": "disk-direct",
        },
    }
    (model_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_dir(
    model_dir: Path,
    model_file: str,
    ngram_file: str,
    fast: bool,
    allow_small: bool,
) -> tuple[bool, dict]:
    errors: list[str] = []
    report: dict = {
        "ok": False,
        "model_dir": str(model_dir),
        "fast": fast,
        "errors": errors,
    }

    if not model_dir.is_dir():
        errors.append(f"model_dir does not exist: {model_dir}")
        return False, report

    model_path = model_dir / model_file
    ngram_path = model_dir / ngram_file
    sums_path = model_dir / "SHA256SUMS"
    manifest_path = model_dir / "artifact_manifest.json"

    for label, path, min_bytes in (
        ("model", model_path, 1 if allow_small else MIN_MODEL_BYTES),
        ("ngram_table", ngram_path, 1 if allow_small else MIN_NGRAM_BYTES),
    ):
        if not path.is_file():
            errors.append(f"missing {label} file: {path.name}")
            continue
        size = path.stat().st_size
        if size < min_bytes:
            errors.append(f"{label} file too small: {size} < {min_bytes} bytes")
        if not check_v3_magic(path):
            errors.append(f"{label} file missing NInfer v3 magic header: {path.name}")

    sums: dict[str, str] = {}
    if not sums_path.is_file():
        errors.append("missing SHA256SUMS")
    else:
        try:
            sums = parse_sha256sums(sums_path)
            for req in (model_file, ngram_file):
                if req not in sums:
                    errors.append(f"SHA256SUMS missing entry for {req}")
        except ValueError as exc:
            errors.append(str(exc))

    manifest: dict | None = None
    if not manifest_path.is_file():
        errors.append("missing artifact_manifest.json")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid artifact_manifest.json: {exc}")

    if manifest is not None and not errors:
        try:
            m_info = manifest["model"]
            n_info = manifest["ngram_table"]
            if m_info.get("filename") != model_file:
                errors.append(f"manifest model filename mismatch: {m_info.get('filename')}")
            if n_info.get("filename") != ngram_file:
                errors.append(f"manifest ngram filename mismatch: {n_info.get('filename')}")
            if m_info.get("size_bytes") != model_path.stat().st_size:
                errors.append("manifest model size_bytes mismatch with disk")
            if n_info.get("size_bytes") != ngram_path.stat().st_size:
                errors.append("manifest ngram size_bytes mismatch with disk")
            if m_info.get("sha256") != sums.get(model_file):
                errors.append("manifest model sha256 mismatch with SHA256SUMS")
            if n_info.get("sha256") != sums.get(ngram_file):
                errors.append("manifest ngram sha256 mismatch with SHA256SUMS")
        except (KeyError, TypeError) as exc:
            errors.append(f"manifest schema missing required key: {exc}")

    if not errors and not fast:
        actual_model_sha = sha256_file(model_path)
        if actual_model_sha != sums[model_file]:
            errors.append(
                f"model sha256 mismatch: disk={actual_model_sha} expected={sums[model_file]}"
            )
        actual_ngram_sha = sha256_file(ngram_path)
        if actual_ngram_sha != sums[ngram_file]:
            errors.append(
                f"ngram sha256 mismatch: disk={actual_ngram_sha} expected={sums[ngram_file]}"
            )

    if manifest is not None:
        report["manifest"] = manifest
    report["ok"] = len(errors) == 0
    return report["ok"], report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or generate AtlasInfer golden artifact manifest.")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model-file", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--ngram-file", default=DEFAULT_NGRAM_FILE)
    parser.add_argument("--fast", action="store_true", help="Skip recomputing 60 GiB SHA256 hashes (check magic, sizes, manifest parity).")
    parser.add_argument("--allow-small", action="store_true", help="Allow small files (unit test fixtures).")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    parser.add_argument("--write-manifest", action="store_true", help="Compute SHA256SUMS and write artifact_manifest.json.")
    parser.add_argument("--recipe", default="qwen3_8_flash_next_nvfp4")
    parser.add_argument("--source-model-repo", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    parser.add_argument("--source-ngram-repo", default="WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3")
    args = parser.parse_args(argv)

    if args.write_manifest:
        manifest = write_manifest(
            args.model_dir,
            args.model_file,
            args.ngram_file,
            args.recipe,
            args.source_model_repo,
            args.source_ngram_repo,
        )
        if args.json:
            print(json.dumps(manifest, indent=2, sort_keys=True))
        else:
            print(f"Wrote SHA256SUMS and artifact_manifest.json in {args.model_dir}")
        return 0

    ok, report = verify_dir(
        args.model_dir,
        args.model_file,
        args.ngram_file,
        fast=args.fast,
        allow_small=args.allow_small,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if ok:
            print(f"OK: verified golden artifacts in {args.model_dir}")
        else:
            print(f"FAIL: artifact verification failed for {args.model_dir}:", file=sys.stderr)
            for err in report["errors"]:
                print(f"  - {err}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
