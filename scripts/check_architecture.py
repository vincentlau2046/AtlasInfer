#!/usr/bin/env python3
"""AtlasInfer Automated Architecture Guardrail (架构守护).

Enforces 7 structural invariants across the product repository:
  1. Model-family isolation: shipped families (muse_glimmer, qwen4_exp) never cross-include
     each other or non-shared peer model families.
  2. Zero model-type hardcoding in SequenceCore: no `std::is_same_v<Instance, MuseGlimmerInstance>`
     or model-specific SpecStitch identifiers inside `src/runtime/engine/sequence_core.cpp`;
     model opt-in must go through `atlas::SpecStitchTraits<Instance>` or capability concepts.
  3. Unified AtlasInfer runtime extension parity: both `sequence_core.cpp` and `qwen4_exp_core.cpp`
     must wire `runtime/engine/atlas/storage_cache_advisor.h` and `context_image_store.h`.
  4. Zero per-chunk fdatasync regression in `context_image_store.h`: Linux spill writer must use
     `sync_file_range` + `POSIX_FADV_DONTNEED`, not per-chunk `::fdatasync()`.
  5. Single-source version & OCI tag consistency: `ORIGIN.json` version matches `0.2.x` and all
     shipped scripts, compose files, README, and test fixtures reference `atlasinfer:{version}-sm120a`.
  6. Zero internal/paper artifact leak: no `SIGMETRICS`, `TetherServe`, `paper/`, or `runs/` paths
     or tokens in product sources/docs/scripts.
  7. Fork-divergence audit report (informational / capped): reports frozen `qwen4_exp` divergence
     when `upstream/master` ref is available locally.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SHARED_MODEL_MODULES = frozenset({"qwen3_5", "dflash", "dflash2", "dspine", "eagle3"})
SHIPPED_FAMILIES = ("muse_glimmer", "qwen4_exp")
INCLUDE_MODEL_RE = re.compile(r'#\s*include\s+"models/([^/]+)/')


def check_family_isolation() -> list[str]:
    violations: list[str] = []
    for fam in SHIPPED_FAMILIES:
        fam_dir = ROOT / "src/models" / fam
        if not fam_dir.is_dir():
            violations.append(f"[G1] Missing shipped model directory: {fam_dir}")
            continue
        for p in fam_dir.rglob("*"):
            if p.suffix not in (".cpp", ".cu", ".h", ".cuh"):
                continue
            for lineno, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                m = INCLUDE_MODEL_RE.search(line)
                if not m:
                    continue
                target = m.group(1)
                if target != fam and target not in SHARED_MODEL_MODULES:
                    rel = p.relative_to(ROOT)
                    violations.append(
                        f"[G1] Forbidden cross-family include in {rel}:{lineno}: "
                        f"'{fam}' -> '{target}' ({line.strip()})"
                    )
    return violations


def check_sequence_core_no_model_hardcoding() -> list[str]:
    violations: list[str] = []
    sc_path = ROOT / "src/runtime/engine/sequence_core.cpp"
    text = sc_path.read_text(errors="ignore")
    for lineno, line in enumerate(text.splitlines(), 1):
        if "is_same_v<Instance, MuseGlimmerInstance>" in line:
            violations.append(
                f"[G2] Model hardcoding in sequence_core.cpp:{lineno}: {line.strip()} "
                "(use atlas::SpecStitchTraits<Instance> or capability concept)"
            )
        if "MuseSpecStitch" in line or "muse_stitch_" in line or "step_muse_specstitch" in line:
            violations.append(
                f"[G2] Model-named SpecStitch identifier in sequence_core.cpp:{lineno}: {line.strip()}"
            )
    if "atlas::SpecStitchTraits<Instance>" not in text:
        violations.append("[G2] sequence_core.cpp must dispatch SpecStitch via atlas::SpecStitchTraits<Instance>")
    muse_hdr = (ROOT / "src/runtime/engine/muse_glimmer_core.h").read_text(errors="ignore")
    if "struct SpecStitchTraits<MuseGlimmerInstance>" not in muse_hdr:
        violations.append("[G2] muse_glimmer_core.h must own SpecStitchTraits<MuseGlimmerInstance>")
    return violations


def check_atlas_extension_parity() -> list[str]:
    violations: list[str] = []
    required_headers = (
        "src/runtime/engine/atlas/concurrency_policy.h",
        "src/runtime/engine/atlas/specstitch_traits.h",
        "src/runtime/engine/atlas/storage_cache_advisor.h",
    )
    for rel in required_headers:
        if not (ROOT / rel).is_file():
            violations.append(f"[G3] Missing Atlas extension header: {rel}")

    for core_rel in (
        "src/runtime/engine/sequence_core.cpp",
        "src/runtime/engine/qwen4_exp_core.cpp",
    ):
        txt = (ROOT / core_rel).read_text(errors="ignore")
        if 'runtime/engine/atlas/storage_cache_advisor.h' not in txt:
            violations.append(f"[G3] {core_rel} missing include for atlas/storage_cache_advisor.h")
        if "atlas::publish_host_cache_advisory(" not in txt:
            violations.append(f"[G3] {core_rel} does not call atlas::publish_host_cache_advisory()")
        if 'runtime/engine/atlas/concurrency_policy.h' not in txt:
            violations.append(f"[G3] {core_rel} missing include for atlas/concurrency_policy.h")
        if "atlas::admission_pacing_limit(" not in txt:
            violations.append(f"[G3] {core_rel} does not call atlas::admission_pacing_limit()")
        if "atlas::should_store_superseded_endpoint(" not in txt:
            violations.append(f"[G3] {core_rel} does not call atlas::should_store_superseded_endpoint()")
        if "options.tier_planner" not in txt:
            violations.append(f"[G3] {core_rel} does not wire Quartet-GDS options.tier_planner")
    sc_txt = (ROOT / "src/runtime/engine/sequence_core.cpp").read_text(errors="ignore")
    if "atlas::allow_prefill_peer_pack(" not in sc_txt:
        violations.append("[G3] sequence_core.cpp does not call atlas::allow_prefill_peer_pack()")
    cis_txt = (ROOT / "src/runtime/engine/context_image_store.h").read_text(errors="ignore")
    if "current_adaptive_spill_write_profile(" not in cis_txt:
        violations.append("[G3] context_image_store.h does not call current_adaptive_spill_write_profile()")
    return violations


def check_no_per_chunk_fdatasync() -> list[str]:
    violations: list[str] = []
    cis = (ROOT / "src/runtime/engine/context_image_store.h").read_text(errors="ignore")
    start = cis.find("static std::optional<bool> write_page(")
    end = cis.find("gives_way(", start)
    if start < 0 or end < 0:
        return ["[G4] Unable to locate Writer::write_page() in context_image_store.h"]
    body = cis[start:end]
    if "::fdatasync(" in body:
        violations.append(
            "[G4] context_image_store.h Writer::write_page() reintroduces ::fdatasync(); "
            "use non-blocking sync_file_range(SYNC_FILE_RANGE_WRITE) + POSIX_FADV_DONTNEED"
        )
    if "sync_file_range(" not in body or "POSIX_FADV_DONTNEED" not in body:
        violations.append(
            "[G4] context_image_store.h Writer::write_page() must use sync_file_range + POSIX_FADV_DONTNEED"
        )
    return violations


def check_version_and_oci_consistency() -> list[str]:
    violations: list[str] = []
    origin = json.loads((ROOT / "ORIGIN.json").read_text())
    version = origin.get("version", "")
    if not re.match(r"^0\.2\.\d+$", version):
        violations.append(f"[G5] ORIGIN.json version {version!r} violates 0.2.x policy")
    tag = f"atlasinfer:{version}-sm120a"
    targets = (
        "scripts/build-image.sh",
        "scripts/run-container.sh",
        "scripts/qwen4-35b.sh",
        "scripts/muse-glimmer-1.5.sh",
        "compose.yaml",
        "compose.muse-glimmer.yaml",
        "README.md",
        "tests/atlas/conftest.py",
    )
    for rel in targets:
        p = ROOT / rel
        if not p.is_file():
            violations.append(f"[G5] Missing release file: {rel}")
            continue
        if tag not in p.read_text(errors="ignore"):
            violations.append(f"[G5] {rel} missing expected unified image tag '{tag}'")
    return violations


def check_zero_leaks() -> list[str]:
    violations: list[str] = []
    for forbidden_dir in ("SIGMETRICS", "paper", "runs"):
        if (ROOT / forbidden_dir).exists():
            violations.append(f"[G6] Forbidden non-product directory present: {forbidden_dir}/")
    token_re = re.compile(r"\b(TetherServe|SIGMETRICS)\b", re.IGNORECASE)
    scan_roots = ("docs", "scripts", "include", "src", "tests/atlas")
    for rel in scan_roots:
        base = ROOT / rel
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.name == "check_architecture.py":
                continue
            if p.suffix not in (".md", ".py", ".sh", ".h", ".cpp", ".cu", ".yaml", ".json", ".cmake"):
                continue
            txt = p.read_text(errors="ignore")
            m = token_re.search(txt)
            if m:
                violations.append(f"[G6] Forbidden internal token '{m.group(0)}' in {p.relative_to(ROOT)}")
    return violations


def report_fork_divergence() -> dict:
    try:
        subprocess.run(
            ["git", "rev-parse", "--verify", "upstream/master"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        out = subprocess.check_output(
            ["git", "diff", "--shortstat", "upstream/master", "--",
             "src/models/qwen4_exp/executor.h",
             "src/models/qwen4_exp/executor.cpp",
             "src/runtime/engine/qwen4_exp_core.cpp"],
            cwd=ROOT, text=True,
        ).strip()
        return {"upstream_ref": "upstream/master", "qwen4_frozen_delta": out}
    except Exception:
        return {"upstream_ref": "unavailable"}


def main() -> int:
    checks = [
        ("G1_family_isolation", check_family_isolation),
        ("G2_sequence_core_traits", check_sequence_core_no_model_hardcoding),
        ("G3_atlas_extension_parity", check_atlas_extension_parity),
        ("G4_zero_fdatasync_regression", check_no_per_chunk_fdatasync),
        ("G5_version_oci_consistency", check_version_and_oci_consistency),
        ("G6_zero_internal_leaks", check_zero_leaks),
    ]
    all_violations: list[str] = []
    for name, fn in checks:
        v = fn()
        status = "PASS" if not v else f"FAIL ({len(v)})"
        print(f"[ARCH-GUARD] {name}: {status}")
        all_violations.extend(v)
    fork_info = report_fork_divergence()
    print(f"[ARCH-GUARD] G7_fork_divergence_info: {json.dumps(fork_info)}")
    if all_violations:
        print("\nArchitecture guardrail violations:", file=sys.stderr)
        for item in all_violations:
            print("  -", item, file=sys.stderr)
        return 1
    print("PASS: all AtlasInfer architecture guardrails satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
