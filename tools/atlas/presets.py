"""AtlasInfer per-model preset catalog, 3-tier RAM/VRAM/SSD planner, and AtlasFabric exporter.

Pure-stdlib Python 3.9+ module serving as the single source of truth for:
  - Loading and strictly validating `configs/atlasinfer/presets/catalog.json` and per-model `.conf` files
  - Enforcing per-model architectural capability boundaries (Muse Glimmer 1.5 vs Qwen4-35B-A3B)
  - Computing safe 3-tier edge memory allocations (VRAM KV : Host RAM Hot-KV : NVMe SSD Persistent KV)
  - Writing 0600 non-symlink Layer-2 `tuning.conf` files for `ATLASINFER_SECRET_CONFIG`
  - Constructing AtlasFabric 0.1.78+ managed engine specs (`PUT /admin/engines`)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = REPO_ROOT / "configs" / "atlasinfer" / "presets" / "catalog.json"

_PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*$")
_ENGINE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class PresetError(ValueError):
    """Raised when a preset catalog, tuning file, or sizing plan fails validation."""


def load_catalog(path: Path | None = None) -> dict[str, Any]:
    catalog_path = Path(path) if path is not None else DEFAULT_CATALOG_PATH
    try:
        raw = catalog_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise PresetError(f"failed to load preset catalog {catalog_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PresetError("preset catalog root must be a JSON object")
    return data


def parse_ini_tuning(text: str) -> dict[str, Any]:
    """Parse flat `key = value` INI tuning file with strict duplicate & syntax checks."""
    out: dict[str, Any] = {}
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if "=" not in line:
            raise PresetError(f"line {lineno}: expected `key = value`, got {line!r}")
        key_raw, val_raw = line.split("=", 1)
        key = key_raw.strip().lower()
        val_s = val_raw.strip()
        if not key:
            raise PresetError(f"line {lineno}: empty key")
        if key in out:
            raise PresetError(f"line {lineno}: duplicate key {key!r}")
        if len(val_s) >= 2 and val_s[0] == val_s[-1] and val_s[0] in ("'", '"'):
            val_s = val_s[1:-1]
        low = val_s.lower()
        if low == "true":
            val: Any = True
        elif low == "false":
            val = False
        elif re.fullmatch(r"-?[0-9]+", val_s):
            val = int(val_s)
        else:
            val = val_s
        out[key] = val
    return out


def format_ini_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    text = str(value)
    if "\n" in text or "\r" in text:
        raise PresetError(f"multiline INI value rejected: {text!r}")
    return text


def render_tuning_conf(tuning: dict[str, Any], *, header_lines: list[str] | None = None) -> str:
    lines: list[str] = []
    if header_lines:
        for h in header_lines:
            clean = h.replace("\r", " ").replace("\n", " ").strip()
            lines.append(f"# {clean}")
    for key, value in tuning.items():
        if "\n" in str(key) or "\r" in str(key):
            raise PresetError(f"multiline INI key rejected: {key!r}")
        lines.append(f"{key} = {format_ini_value(value)}")
    return "\n".join(lines) + "\n"


def validate_tuning_for_model(
    tuning: dict[str, Any],
    model_meta: dict[str, Any],
    *,
    allowed_keys: set[str],
    forbidden_keys: set[str],
    context_label: str = "tuning",
) -> list[str]:
    """Validate a tuning map against whitelist, denylist, and model capability constraints."""
    errors: list[str] = []
    if not isinstance(tuning, dict) or not tuning:
        return [f"{context_label}: tuning must be a non-empty object"]

    caps = model_meta.get("capabilities") or {}
    for key, value in tuning.items():
        if not isinstance(key, str) or key != key.lower() or "\n" in key or "\r" in key:
            errors.append(f"{context_label}: invalid tuning key {key!r}")
            continue
        if key in forbidden_keys:
            errors.append(f"{context_label}: forbidden key {key!r} (owned by AtlasFabric serve.conf)")
            continue
        if key not in allowed_keys:
            errors.append(f"{context_label}: unknown or unapproved tuning key {key!r}")
            continue
        if isinstance(value, str) and ("\n" in value or "\r" in value):
            errors.append(f"{context_label}: key {key!r} contains newline")

    # Model-family architectural capability enforcement (Muse vs Qwen4 must never mix!)
    if "kv-page-budget" in tuning and not caps.get("supports_kv_page_budget", False):
        errors.append(
            f"{context_label}: key 'kv-page-budget' is unsupported by {model_meta.get('architecture')}"
        )
    if "kv-resident" in tuning and not caps.get("supports_kv_resident_streaming", False):
        errors.append(
            f"{context_label}: key 'kv-resident' is unsupported by {model_meta.get('architecture')}"
        )
    if "qsa-indexer-dtype" in tuning and not caps.get("supports_qsa_indexer_dtype", False):
        errors.append(
            f"{context_label}: key 'qsa-indexer-dtype' is unsupported by {model_meta.get('architecture')}"
        )
    if tuning.get("nvfp4-w4a16") and not caps.get("supports_nvfp4_w4a16", False):
        errors.append(
            f"{context_label}: key 'nvfp4-w4a16' is unsupported by {model_meta.get('architecture')}"
        )
    if tuning.get("draft-gemv-order") and not caps.get("supports_dflash2", False):
        errors.append(
            f"{context_label}: key 'draft-gemv-order' requires DFlash2 support"
        )
    if tuning.get("qwen4-fixed-rows") and not caps.get("supports_qwen4_fixed_rows", False):
        errors.append(
            f"{context_label}: key 'qwen4-fixed-rows' is unsupported by {model_meta.get('architecture')}"
        )
    builtin_components = set(model_meta.get("builtin_components") or [])
    if "vision" in tuning and not isinstance(tuning["vision"], bool):
        errors.append(f"{context_label}: key 'vision' must be bool")
    if "vision-residency" in tuning:
        vr = tuning["vision-residency"]
        if vr not in ("auto", "resident", "overlay", "cpu"):
            errors.append(
                f"{context_label}: invalid vision-residency={vr!r} (expected auto|resident|overlay|cpu)"
            )
    if tuning.get("vision") is True or "vision-residency" in tuning:
        if "vision" not in builtin_components:
            errors.append(
                f"{context_label}: vision is unsupported by {model_meta.get('architecture')} "
                f"(artifact builtin_components={sorted(builtin_components)})"
            )
    if "kv-dtype" in tuning:
        certified = caps.get("certified_kv_dtypes") or []
        if certified and tuning["kv-dtype"] not in certified:
            errors.append(
                f"{context_label}: kv-dtype={tuning['kv-dtype']!r} not in certified list {certified}"
            )
    if tuning.get("draft-gemv-order") and tuning.get("max-concurrency", 1) != 1:
        errors.append(f"{context_label}: draft-gemv-order requires max-concurrency = 1")
    dflash2_cap = caps.get("dflash2_max_concurrency")
    if (
        caps.get("supports_dflash2")
        and isinstance(dflash2_cap, int)
        and isinstance(tuning.get("max-concurrency"), int)
        and tuning["max-concurrency"] > dflash2_cap
        and tuning.get("spec") != "none"
    ):
        errors.append(
            f"{context_label}: max-concurrency={tuning['max-concurrency']} exceeds DFlash2 limit "
            f"({dflash2_cap}); must set spec = none"
        )

    # Numeric sanity checks
    if "max-concurrency" in tuning:
        mc = tuning["max-concurrency"]
        if isinstance(mc, bool) or not isinstance(mc, int) or not (1 <= mc <= 64):
            errors.append(f"{context_label}: max-concurrency must be int in [1, 64]")
    if "max-context" in tuning:
        mctx = tuning["max-context"]
        if isinstance(mctx, bool) or not isinstance(mctx, int) or mctx < 256:
            errors.append(f"{context_label}: max-context must be int >= 256")
    if "prefill-chunk" in tuning:
        pc = tuning["prefill-chunk"]
        if isinstance(pc, bool) or not isinstance(pc, int) or pc < 128 or (pc % 128) != 0:
            errors.append(f"{context_label}: prefill-chunk must be a positive multiple of 128")
    if "host-cache-mib" in tuning:
        hcm = tuning["host-cache-mib"]
        if hcm != "auto" and (isinstance(hcm, bool) or not isinstance(hcm, int) or hcm < 0):
            errors.append(f"{context_label}: host-cache-mib must be 'auto' or non-negative int")
    if "disk-kv-gib" in tuning:
        dkg = tuning["disk-kv-gib"]
        if isinstance(dkg, bool) or not isinstance(dkg, int) or dkg < 0:
            errors.append(f"{context_label}: disk-kv-gib must be non-negative int")
    if "disk-kv-path" in tuning:
        dkp = str(tuning["disk-kv-path"])
        if not dkp.startswith("/cache"):
            errors.append(f"{context_label}: disk-kv-path must live under /cache, got {dkp!r}")

    return errors


def validate_catalog(catalog: dict[str, Any], *, base_dir: Path | None = None) -> list[str]:
    """Return a list of validation errors (empty list == valid)."""
    errors: list[str] = []
    if catalog.get("schema_version") != 1:
        errors.append(f"unsupported schema_version: {catalog.get('schema_version')!r}")

    allowed_list = catalog.get("allowed_tuning_keys")
    forbidden_list = catalog.get("forbidden_keys")
    if not isinstance(allowed_list, list) or not allowed_list:
        errors.append("allowed_tuning_keys must be a non-empty list")
        allowed_keys: set[str] = set()
    else:
        allowed_keys = set(allowed_list)
    if not isinstance(forbidden_list, list) or not forbidden_list:
        errors.append("forbidden_keys must be a non-empty list")
        forbidden_keys: set[str] = set()
    else:
        forbidden_keys = set(forbidden_list)
    overlap = allowed_keys & forbidden_keys
    if overlap:
        errors.append(f"allowed_tuning_keys overlaps forbidden_keys: {sorted(overlap)}")

    models = catalog.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("models must be a non-empty object")
        return errors

    presets = catalog.get("presets")
    if not isinstance(presets, list) or not presets:
        errors.append("presets must be a non-empty list")
        return errors

    seen_ids: set[str] = set()
    recommended_per_model: dict[str, list[str]] = {mid: [] for mid in models}
    min_builtin_ctx = int(catalog.get("min_builtin_context_tokens", 262144))

    for mid, mmeta in models.items():
        if not isinstance(mmeta.get("scenarios"), dict) or not mmeta["scenarios"]:
            errors.append(f"model {mid}: must define its own independent non-empty 'scenarios' map")

    for idx, preset in enumerate(presets):
        if not isinstance(preset, dict):
            errors.append(f"presets[{idx}] must be an object")
            continue
        pid = preset.get("preset_id")
        mid = preset.get("model_id")
        if not isinstance(pid, str) or not _PRESET_ID_RE.match(pid):
            errors.append(f"presets[{idx}]: invalid preset_id {pid!r}")
            continue
        if pid in seen_ids:
            errors.append(f"duplicate preset_id {pid!r}")
        seen_ids.add(pid)
        if mid not in models:
            errors.append(f"{pid}: unknown model_id {mid!r}")
            continue
        if not pid.startswith(f"{mid}/"):
            errors.append(f"{pid}: preset_id must be prefixed with '{mid}/'")
        if preset.get("recommended") is True:
            recommended_per_model[mid].append(pid)

        # Each preset's scenario must belong to its own model's independent scenarios map.
        scenario = preset.get("scenario")
        model_scenarios = models[mid].get("scenarios") or {}
        if not isinstance(scenario, str) or scenario not in model_scenarios:
            errors.append(
                f"{pid}: scenario {scenario!r} is not defined in models[{mid!r}].scenarios "
                f"({sorted(model_scenarios)})"
            )

        tuning = preset.get("tuning")
        if isinstance(tuning, dict):
            mctx = tuning.get("max-context")
            if isinstance(mctx, int) and mctx < min_builtin_ctx:
                errors.append(
                    f"{pid}: max-context={mctx} below long-context floor {min_builtin_ctx}"
                )
        errors.extend(
            validate_tuning_for_model(
                tuning,
                models[mid],
                allowed_keys=allowed_keys,
                forbidden_keys=forbidden_keys,
                context_label=pid,
            )
        )

        # Verify on-disk .conf file exact parity when base_dir is supplied.
        conf_rel = preset.get("conf_file")
        if base_dir is not None:
            if not isinstance(conf_rel, str) or not conf_rel:
                errors.append(f"{pid}: missing conf_file")
            else:
                conf_path = (base_dir / conf_rel).resolve()
                try:
                    conf_path.relative_to(base_dir.resolve())
                except ValueError:
                    errors.append(f"{pid}: conf_file escapes catalog directory: {conf_rel}")
                    continue
                if not conf_path.is_file():
                    errors.append(f"{pid}: missing conf file on disk: {conf_path}")
                else:
                    try:
                        parsed = parse_ini_tuning(conf_path.read_text(encoding="utf-8"))
                    except PresetError as exc:
                        errors.append(f"{pid}: failed to parse {conf_rel}: {exc}")
                    else:
                        if parsed != tuning:
                            errors.append(
                                f"{pid}: {conf_rel} diverges from catalog.json tuning "
                                f"(conf={parsed!r} vs catalog={tuning!r})"
                            )

    for mid, mmeta in models.items():
        default_pid = mmeta.get("default_preset_id")
        if default_pid not in seen_ids:
            errors.append(f"model {mid}: default_preset_id {default_pid!r} not found in presets")
        if len(recommended_per_model.get(mid, [])) != 1:
            errors.append(
                f"model {mid}: expected exactly 1 recommended preset, got {recommended_per_model.get(mid)}"
            )

    return errors


def list_presets(catalog: dict[str, Any], *, model_id: str | None = None) -> list[dict[str, Any]]:
    presets = catalog.get("presets") or []
    if model_id:
        return [p for p in presets if p.get("model_id") == model_id]
    return list(presets)


def get_preset(catalog: dict[str, Any], preset_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    models = catalog.get("models") or {}
    # Allow shorthand model_id -> default_preset_id resolution
    if preset_id in models:
        preset_id = models[preset_id]["default_preset_id"]
    for preset in catalog.get("presets") or []:
        if preset.get("preset_id") == preset_id:
            return preset, models[preset["model_id"]]
    raise PresetError(f"unknown preset_id: {preset_id!r}")


def detect_host_ram_gib() -> int | None:
    """Best-effort physical RAM detection (Linux /proc/meminfo or POSIX sysconf)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return max(1, kb // (1024 * 1024))
        except (OSError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            return max(1, (pages * page_size) // (1024 ** 3))
    except (AttributeError, ValueError, OSError):
        pass
    return None


def plan_preset(
    catalog: dict[str, Any],
    preset_id: str,
    *,
    host_ram_gib: int | None = None,
    gpu_vram_gib: int = 32,
    disk_kv_gib: int | None = None,
    max_concurrency: int | None = None,
    max_context: int | None = None,
    vision: bool = False,
    vision_residency: str = "overlay",
) -> dict[str, Any]:
    """Compute a hardware-aware, zero-swap resource & tuning plan for a preset."""
    preset, model_meta = get_preset(catalog, preset_id)
    policy = catalog["ram_sizing_policy"]
    res = preset["resources"]
    tuning = dict(preset["tuning"])
    warnings: list[str] = []
    blocking_errors: list[str] = []
    vision_vram_overhead_mib = 0

    if vision:
        if vision_residency not in ("auto", "resident", "overlay", "cpu"):
            blocking_errors.append(
                f"invalid vision_residency={vision_residency!r} (expected auto|resident|overlay|cpu)"
            )
        else:
            tuning["vision"] = True
            tuning["vision-residency"] = vision_residency
            # RTX 5090 D verified Muse 1.5 50L ViT-G/14 overlay overhead (+media IO/workspace):
            # measured +344 MiB on monorepo-1m-c2 and +402 MiB on workstation-512k-c6.
            vision_vram_overhead_mib = {"overlay": 400, "auto": 400, "resident": 900, "cpu": 0}[
                vision_residency
            ]

    if max_concurrency is not None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or not (1 <= max_concurrency <= 64):
            blocking_errors.append(f"invalid max_concurrency={max_concurrency!r} (must be 1..64)")
        elif tuning.get("draft-gemv-order") and max_concurrency != 1:
            blocking_errors.append("exact preset with draft-gemv-order requires max-concurrency = 1")
        else:
            tuning["max-concurrency"] = max_concurrency

    if max_context is not None:
        if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 256:
            blocking_errors.append(f"invalid max_context={max_context!r} (must be >= 256)")
        else:
            tuning["max-context"] = max_context

    if gpu_vram_gib < res["min_vram_gib"]:
        blocking_errors.append(
            f"GPU VRAM {gpu_vram_gib} GiB is below preset minimum {res['min_vram_gib']} GiB"
        )

    effective_ram_gib = host_ram_gib if host_ram_gib is not None else res["recommended_host_ram_gib"]
    ram_total_mib = int(effective_ram_gib) * 1024
    ram_os_mib = int(policy["ram_os_desktop_mib"])
    ram_headroom_mib = int(policy["ram_runtime_headroom_mib"])
    ram_streamed_mib = int(res["ram_streamed_kv_mib"])
    safety_factor = float(policy["safety_factor"])
    step_mib = int(policy["step_mib"])
    min_hot_mib = int(policy["min_host_cache_mib"])
    max_hot_mib = int(res["max_host_cache_mib"])

    # 3-Tier Edge RAM Hot-KV Sizing Formula:
    #   R_safe_ceiling = floor((RAM_total - RAM_os_desktop - RAM_streamed_kv - RAM_runtime_headroom) * 0.85 / step) * step
    #   R_workload_demand = round_to_step(vram_kv_mib * scenario_multiplier)
    #   R_hot_kv = clamp(min(R_safe_ceiling, R_workload_demand), min_hot_mib, max_hot_mib)
    raw_available_mib = ram_total_mib - ram_os_mib - ram_streamed_mib - ram_headroom_mib
    safe_ceiling_mib = int(math.floor((raw_available_mib * safety_factor) / step_mib) * step_mib)

    scenario = preset["scenario"]
    model_scenarios = model_meta.get("scenarios") or {}
    scenario_cfg = model_scenarios.get(scenario) or {}
    mult = float(scenario_cfg.get("vram_kv_multiplier", 2.5))
    vram_kv_mib = int(res["vram_kv_mib"])
    workload_demand_mib = int(math.floor((vram_kv_mib * mult) / step_mib) * step_mib)
    workload_demand_mib = max(workload_demand_mib, min_hot_mib)

    if safe_ceiling_mib < min_hot_mib:
        blocking_errors.append(
            f"host RAM {effective_ram_gib} GiB insufficient for {preset['preset_id']}: "
            f"safe ceiling {safe_ceiling_mib} MiB < minimum {min_hot_mib} MiB "
            f"(streamed_kv={ram_streamed_mib} MiB, os_desktop={ram_os_mib} MiB, "
            f"runtime_headroom={ram_headroom_mib} MiB; need >= {res['min_host_ram_gib']} GiB RAM)"
        )
        planned_host_cache_mib = min_hot_mib
        binding_constraint = "insufficient_ram"
    else:
        if safe_ceiling_mib < workload_demand_mib:
            binding_constraint = "ram_safe_ceiling"
            planned_host_cache_mib = min(safe_ceiling_mib, max_hot_mib)
        else:
            binding_constraint = "workload_demand"
            planned_host_cache_mib = min(workload_demand_mib, max_hot_mib)
        planned_host_cache_mib = max(min_hot_mib, (planned_host_cache_mib // step_mib) * step_mib)

        # Keep curated preset baseline when operating at the preset's nominal recommended host RAM
        # and no hardware downscale is required (e.g. 64 GiB -> 16 GiB Muse / 8 GiB Qwen4).
        if (
            host_ram_gib is None
            or (
                effective_ram_gib == res["recommended_host_ram_gib"]
                and res["recommended_host_cache_mib"] <= safe_ceiling_mib
            )
        ):
            planned_host_cache_mib = int(res["recommended_host_cache_mib"])
        elif planned_host_cache_mib < int(res["recommended_host_cache_mib"]):
            warnings.append(
                f"host-cache-mib scaled down from {res['recommended_host_cache_mib']} MiB "
                f"to {planned_host_cache_mib} MiB to preserve zero-swap margin on {effective_ram_gib} GiB RAM"
            )

    tuning["host-cache-mib"] = planned_host_cache_mib

    # Disk KV tier sizing
    if disk_kv_gib is not None:
        if isinstance(disk_kv_gib, bool) or not isinstance(disk_kv_gib, int) or disk_kv_gib < 0:
            blocking_errors.append(f"invalid disk_kv_gib={disk_kv_gib!r} (must be int >= 0)")
        elif disk_kv_gib == 0:
            for k in ("disk-kv-path", "disk-kv-gib", "disk-kv-restore", "disk-kv-async"):
                tuning.pop(k, None)
        else:
            tuning["disk-kv-path"] = "/cache/spill"
            tuning["disk-kv-gib"] = disk_kv_gib
            tuning["disk-kv-restore"] = True
            tuning["disk-kv-async"] = True

    planned_disk_gib = int(tuning.get("disk-kv-gib", 0))
    if planned_disk_gib > 0 and planned_disk_gib * 1024 < planned_host_cache_mib * 2:
        warnings.append(
            f"disk-kv-gib ({planned_disk_gib} GiB) is less than 2x host-cache-mib "
            f"({planned_host_cache_mib / 1024:.1f} GiB); consider >= {max(32, (planned_host_cache_mib * 4) // 1024)} GiB SSD"
        )

    estimated_peak_rss_mib = ram_streamed_mib + planned_host_cache_mib + 1800
    pyramid_vram = round(vram_kv_mib / 1024.0, 2)
    pyramid_ram = round(planned_host_cache_mib / 1024.0, 2)
    pyramid_ssd = float(planned_disk_gib)

    # Validate final resolved tuning map against capability boundaries
    tuning_errors = validate_tuning_for_model(
        tuning,
        model_meta,
        allowed_keys=set(catalog["allowed_tuning_keys"]),
        forbidden_keys=set(catalog["forbidden_keys"]),
        context_label=preset["preset_id"],
    )
    blocking_errors.extend(tuning_errors)

    return {
        "ok": len(blocking_errors) == 0,
        "preset_id": preset["preset_id"],
        "model_id": preset["model_id"],
        "architecture": model_meta["architecture"],
        "scenario": scenario,
        "host_ram_gib": effective_ram_gib,
        "gpu_vram_gib": gpu_vram_gib,
        "sizing": {
            "ram_total_mib": ram_total_mib,
            "ram_os_desktop_mib": ram_os_mib,
            "ram_streamed_kv_mib": ram_streamed_mib,
            "ram_runtime_headroom_mib": ram_headroom_mib,
            "ram_safe_ceiling_mib": safe_ceiling_mib,
            "ram_workload_demand_mib": workload_demand_mib,
            "binding_constraint": binding_constraint,
            "planned_host_cache_mib": planned_host_cache_mib,
            "planned_disk_kv_gib": planned_disk_gib,
            "vision_enabled": bool(tuning.get("vision", False)),
            "vision_residency": tuning.get("vision-residency"),
            "vision_vram_overhead_mib": vision_vram_overhead_mib,
            "estimated_vram_mib": int(res["estimated_vram_mib"]) + vision_vram_overhead_mib,
            "estimated_peak_rss_mib": estimated_peak_rss_mib,
            "pyramid_gib": {
                "vram_kv": pyramid_vram,
                "ram_hot_kv": pyramid_ram,
                "ssd_persistent_kv": pyramid_ssd,
            },
        },
        "tuning": tuning,
        "warnings": warnings,
        "blocking_errors": blocking_errors,
    }


def write_tuning_conf_0600(dest: Path, content: str) -> dict[str, Any]:
    """Atomically write a 0600 non-symlink Layer-2 tuning.conf file."""
    target = Path(dest)
    if target.is_symlink():
        raise PresetError(f"refusing to write through symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    if tmp.is_symlink():
        tmp.unlink()
    data = content.encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp), str(target))
    os.chmod(str(target), 0o600)
    st = os.lstat(str(target))
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o600:
        raise PresetError(f"failed 0600 regular-file verification for {target}")
    return {
        "path": str(target),
        "realpath": os.path.realpath(str(target)),
        "mode": "0600",
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


def build_atlasfabric_engine_spec(
    catalog: dict[str, Any],
    plan: dict[str, Any],
    *,
    engine_id: str,
    model_path: str,
    tuning_conf_host_path: str,
    cache_dir: str,
    gpu_uuid: str,
    data_port: int,
    admin_port: int,
    image_ref: str | None = None,
    model_sha256: str | None = None,
    allow_desktop_gui: bool = True,
    max_desktop_process_mib: int = 2048,
) -> dict[str, Any]:
    """Build a complete AtlasFabric 0.1.78+ managed engine declaration for PUT /admin/engines."""
    if not _ENGINE_ID_RE.match(engine_id):
        raise PresetError(f"invalid engine_id: {engine_id!r}")
    if not plan.get("ok"):
        raise PresetError(f"cannot export engine spec from failing plan: {plan.get('blocking_errors')}")
    if data_port == admin_port or not (1 <= data_port <= 65535) or not (1 <= admin_port <= 65535):
        raise PresetError(f"data_port ({data_port}) and admin_port ({admin_port}) must be distinct valid TCP ports")
    for label, p in (("model_path", model_path), ("tuning_conf_host_path", tuning_conf_host_path), ("cache_dir", cache_dir)):
        if not os.path.isabs(p):
            raise PresetError(f"{label} must be an absolute path: {p!r}")

    preset, model_meta = get_preset(catalog, plan["preset_id"])
    af = preset["atlasfabric"]
    tuning = plan["tuning"]
    resolved_sha = model_sha256 or model_meta.get("artifact_sha256")
    resolved_image = image_ref or catalog["default_image"]

    volumes: list[dict[str, Any]] = [
        {
            "host": tuning_conf_host_path,
            "container": af["tuning_mount_target"],
            "ro": True,
        }
    ]
    if int(tuning.get("disk-kv-gib", 0)) > 0:
        volumes.append(
            {
                "host": cache_dir,
                "container": af["cache_mount_target"],
                "ro": False,
            }
        )

    device_obj: dict[str, Any]
    if gpu_uuid.startswith("GPU-"):
        device_obj = {"uuid": gpu_uuid}
    elif re.fullmatch(r"[0-9]+", gpu_uuid):
        device_obj = {"index": int(gpu_uuid)}
    else:
        raise PresetError(f"device must be canonical GPU-... UUID or integer index, got {gpu_uuid!r}")

    spec = {
        "type": "docker",
        "managed_adapter": af["managed_adapter"],
        "image": resolved_image,
        "pull_policy": af["pull_policy"],
        "port": data_port,
        "container_port": af["container_port"],
        "admin_port": admin_port,
        "admin_container_port": af["admin_container_port"],
        "health_url": af["health_url"],
        "models": [model_meta["default_preset_id"].split("/", 1)[0]],
        "openai_native": af["openai_native"],
        "anthropic_native": af["anthropic_native"],
        "verify_served_model": af["verify_served_model"],
        "gpu_role": af["gpu_role"],
        "device": device_obj,
        "occupancy_policy": {
            "allow_desktop_gui": bool(allow_desktop_gui),
            "max_desktop_process_mib": int(max_desktop_process_mib),
        },
        "assets": {
            "model": {
                "path": model_path,
                "sha256": resolved_sha,
            }
        },
        "params": {
            "ctx_size": int(tuning["max-context"]),
        },
        "volumes": volumes,
        "env": {
            "ATLASINFER_SECRET_CONFIG": af["tuning_mount_target"],
        },
        "preset_meta": {
            "preset_id": preset["preset_id"],
            "catalog_schema_version": catalog["schema_version"],
            "engine_version": catalog["engine_version"],
        },
    }
    return {"engine_id": engine_id, "spec": spec}
