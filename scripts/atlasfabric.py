"""Bootstrap, qualify, or import per-model presets into AtlasFabric (0.1.69+ legacy or 0.1.74+ managed)."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.atlas import presets as preset_lib  # noqa: E402

MODEL = "qwen4-35b-a3b-nvfp4"
SUPPORTED_MODELS = (
    "qwen4-35b-a3b-nvfp4",
    "muse-glimmer-1.5-30b-nvfp4",
)
ATLASFABRIC_RSI_DIAG_FIELDS = (
    "deployment_id",
    "runtime_generation",
    "observed_at",
    "collection_state",
    "reason_code",
    "engine_version",
    "runtime_state",
    "served_model",
    "queue_depth",
)


def request(port, path, body=None, key=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        conn.request("POST" if body else "GET", path, json.dumps(body) if body else None, headers)
        response = conn.getresponse()
        payload = response.read()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}")
        if body and body.get("stream"):
            if "text/event-stream" not in response.getheader("Content-Type", ""):
                raise RuntimeError("missing SSE content type")
            return [line[5:].strip() for line in payload.splitlines() if line.startswith(b"data:")]
        return json.loads(payload)
    finally:
        conn.close()


def detect_served_model(port):
    if request(port, "/readyz").get("status") != "ready":
        raise RuntimeError("AtlasInfer is not ready")
    ids = [m["id"] for m in request(port, "/v1/models").get("data", []) if "id" in m]
    if not ids:
        raise RuntimeError("AtlasInfer did not advertise any model on /v1/models")
    return ids[0]


def verify_server(port, model=MODEL):
    if request(port, "/readyz").get("status") != "ready":
        raise RuntimeError("AtlasInfer is not ready")
    served = [m["id"] for m in request(port, "/v1/models")["data"]]
    if model not in served:
        raise RuntimeError(f"{model} is not served on this port (served={served})")


def verify_admin_status(admin_port, model=MODEL):
    status = request(admin_port, "/v1/status")
    if status.get("state") != "L0_ACTIVE":
        raise RuntimeError(f"unexpected residency state: {status.get('state')!r}")
    if status.get("model_id") != model:
        raise RuntimeError(f"unexpected model_id on admin port: {status.get('model_id')!r}")
    swap_mib = float(status.get("swap_delta_mib", 0.0))
    if swap_mib != 0.0:
        raise RuntimeError(f"non-zero swap_delta_mib: {swap_mib}")
    shadow_mib = float(status.get("host_weight_shadow_mib", 0.0))
    if shadow_mib >= 64.0:
        raise RuntimeError(f"host_weight_shadow_mib too high: {shadow_mib}")
    overlaps = int(status.get("restore_write_overlaps", 0))
    if overlaps != 0:
        raise RuntimeError(f"non-zero restore_write_overlaps: {overlaps}")
    io_status = status.get("storage_io_status", "ok")
    ple_p99 = float(status.get("ple_read_p99_ms", 0.0))
    cache_mib = float(status.get("host_cache_budget_mib", 0.0))
    print(
        f"PASS /v1/status model={model} state={status['state']} kv={status.get('kv_dtype')} "
        f"planner={status.get('tier_planner')} host_cache={cache_mib:.0f}MiB "
        f"shadow={shadow_mib:.3f}MiB swap={swap_mib:.1f}MiB "
        f"ple_p99={ple_p99:.2f}ms io={io_status}"
    )
    return status


def initialize(root, port, model=MODEL):
    if root.exists():
        raise FileExistsError(f"refusing to overwrite {root}")
    if model == MODEL:
        verify_server(port)
    else:
        verify_server(port, model)
    # AtlasFabric 0.1.69 stores external upstreams with the 'cloud' profile kind.
    endpoint = f"http://127.0.0.1:{port}"
    profile = dict(kind="cloud", source="user", enabled=True, default_route=True,
                   models=[model], ingress=dict(openai=True, anthropic=True),
                   credential_ref=None, note="AtlasInfer local container")
    binding = dict(openai_base_url=endpoint, anthropic_base_url=endpoint,
                   host_scope="this-host")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    config = root / "config"
    config.mkdir(mode=0o700)
    secret = root / "secrets/keys/local"
    secret.parent.mkdir(mode=0o700, parents=True)
    key = "sk-" + secrets.token_hex(24)
    with os.fdopen(os.open(secret, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        out.write(key)
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    for name, value in (
        ("profiles", {"atlasinfer": profile}),
        ("bindings", {"atlasinfer": binding}),
        ("keys", [dict(id="local", enabled=True, ref="keys/local", key_digest=digest)]),
    ):
        path = config / (name + ".json")
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump({"revision": 1, name: value}, out)
    print(f"Created {root} for model {model}. Keep secrets/keys/local private.")


def smoke(port, key, model=MODEL):
    for anthropic in (False, True):
        path = "/v1/messages" if anthropic else "/v1/chat/completions"
        body = dict(model=model, max_tokens=48, temperature=0,
                    messages=[dict(role="user", content="Return only this number: 34271")])
        if anthropic:
            body["thinking"] = dict(type="disabled")
        else:
            body["chat_template_kwargs"] = dict(enable_thinking=False)
        for streaming in (False, True):
            body["stream"] = streaming
            result = request(port, path, body, key)
            if streaming:
                frames = [json.loads(row) for row in result if row != b"[DONE]"]
                if not frames or any("error" in f for f in frames):
                    raise RuntimeError("invalid SSE frames")
                if anthropic:
                    done = frames[-1].get("type") == "message_stop"
                    text = "".join(f.get("delta", {}).get("text", "") for f in frames)
                else:
                    done = result[-1] == b"[DONE]"
                    text = "".join(c["delta"].get("content") or "" for f in frames for c in f["choices"])
            else:
                done = True
                if anthropic:
                    text = "".join(b.get("text", "") for b in result["content"])
                else:
                    text = result["choices"][0]["message"]["content"]
            if not done or "34271" not in text:
                raise RuntimeError(f"{path}: incomplete or incorrect response")
            print(f"PASS {path} model={model} stream={streaming}")


def verify_managed_rsi_diagnostics(gateway_port, deployment_id, model=None):
    """Verify AtlasFabric 0.1.74+ P4 strict 9-field GET /admin/diagnostics/rsi/<id> contract."""
    payload = request(gateway_port, f"/admin/diagnostics/rsi/{deployment_id}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected RSI diagnostics payload type: {type(payload).__name__}")
    actual_keys = tuple(payload.keys())
    if set(actual_keys) != set(ATLASFABRIC_RSI_DIAG_FIELDS) or len(actual_keys) != len(ATLASFABRIC_RSI_DIAG_FIELDS):
        raise RuntimeError(
            f"RSI diagnostics violated strict 9-field whitelist: got {sorted(actual_keys)}"
        )
    if payload.get("deployment_id") != deployment_id:
        raise RuntimeError(f"deployment_id mismatch: {payload.get('deployment_id')!r}")
    if payload.get("collection_state") != "ok":
        raise RuntimeError(
            f"RSI diagnostics not healthy: state={payload.get('collection_state')!r} "
            f"reason={payload.get('reason_code')!r}"
        )
    if payload.get("runtime_state") != "L0_ACTIVE":
        raise RuntimeError(f"unexpected runtime_state: {payload.get('runtime_state')!r}")
    if not payload.get("engine_version") or "untagged" in str(payload.get("engine_version")):
        raise RuntimeError(f"invalid engine_version: {payload.get('engine_version')!r}")
    if model and payload.get("served_model") != model:
        raise RuntimeError(f"served_model mismatch: got {payload.get('served_model')!r}, expected {model!r}")
    print(
        f"PASS /admin/diagnostics/rsi/{deployment_id} (9/9 fields) "
        f"version={payload['engine_version']} state={payload['runtime_state']} "
        f"model={payload['served_model']} queue={payload['queue_depth']}"
    )
    return payload


def request_method(port, method, path, body=None, key=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        conn.request(method, path, json.dumps(body) if body is not None else None, headers)
        response = conn.getresponse()
        payload = response.read()
        if response.status not in (200, 201, 202):
            raise RuntimeError(f"{method} {path}: HTTP {response.status} {payload.decode('utf-8', 'replace')[:240]}")
        return json.loads(payload) if payload else {}
    finally:
        conn.close()


def _parse_optional_ram_gib(raw: str | None) -> int | None:
    if raw is None or raw.strip().lower() == "auto":
        return preset_lib.detect_host_ram_gib()
    return int(raw)


def _run_preset_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="atlasfabric.py preset",
        description="Inspect, validate, size-plan, render, and import AtlasInfer per-model presets.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=preset_lib.DEFAULT_CATALOG_PATH,
        help="Path to presets catalog.json (default: configs/atlasinfer/presets/catalog.json)",
    )
    sub = parser.add_subparsers(dest="sub", required=True)

    p_list = sub.add_parser("list", help="List available built-in per-model presets")
    p_list.add_argument("--model", default=None, help="Filter by model_id")
    p_list.add_argument("--json", action="store_true", dest="as_json")

    p_show = sub.add_parser("show", help="Show complete details of a preset (or model default)")
    p_show.add_argument("preset_id", help="preset_id (<model>/<preset>) or shorthand model_id")
    p_show.add_argument("--json", action="store_true", dest="as_json")

    p_val = sub.add_parser("validate", help="Validate preset catalog & on-disk .conf parity")
    p_val.add_argument("--json", action="store_true", dest="as_json")

    p_plan = sub.add_parser("plan", help="Compute 3-tier VRAM/RAM/SSD sizing plan for a preset")
    p_plan.add_argument("preset_id", help="preset_id (<model>/<preset>) or shorthand model_id")
    p_plan.add_argument("--ram-gib", default="auto", help="Host physical RAM in GiB, or 'auto'")
    p_plan.add_argument("--vram-gib", type=int, default=32, help="Target GPU VRAM in GiB (default: 32)")
    p_plan.add_argument("--ssd-gib", type=int, default=None, help="Override persistent SSD KV quota (GiB)")
    p_plan.add_argument("--concurrency", type=int, default=None, help="Override max-concurrency")
    p_plan.add_argument("--max-context", type=int, default=None, help="Override max-context")
    p_plan.add_argument("--vision", action="store_true", help="Enable built-in VL tower (fail-closed if artifact lacks vision)")
    p_plan.add_argument(
        "--vision-residency",
        choices=("overlay", "resident", "auto", "cpu"),
        default="overlay",
        help="Vision tower residency when --vision is set (default: overlay)",
    )
    p_plan.add_argument("--json", action="store_true", dest="as_json")

    p_ren = sub.add_parser("render", help="Render & write a 0600 non-symlink Layer-2 tuning.conf")
    p_ren.add_argument("preset_id", help="preset_id (<model>/<preset>) or shorthand model_id")
    p_ren.add_argument("--out", type=Path, default=None, help="Write 0600 tuning.conf to path (default: stdout)")
    p_ren.add_argument("--ram-gib", default="auto")
    p_ren.add_argument("--vram-gib", type=int, default=32)
    p_ren.add_argument("--ssd-gib", type=int, default=None)
    p_ren.add_argument("--concurrency", type=int, default=None)
    p_ren.add_argument("--max-context", type=int, default=None)
    p_ren.add_argument("--vision", action="store_true", help="Enable built-in VL tower (fail-closed if artifact lacks vision)")
    p_ren.add_argument(
        "--vision-residency",
        choices=("overlay", "resident", "auto", "cpu"),
        default="overlay",
    )

    p_imp = sub.add_parser(
        "import",
        help="Render 0600 tuning.conf and preview or apply an AtlasFabric 0.1.78+ PUT /admin/engines entry",
    )
    p_imp.add_argument("preset_id", help="preset_id (<model>/<preset>) or shorthand model_id")
    p_imp.add_argument("--engine-id", required=True, help="Target AtlasFabric engine_id (e.g. atlasinfer-muse)")
    p_imp.add_argument("--model-path", required=True, help="Absolute host path to .ninfer artifact")
    p_imp.add_argument("--model-sha256", default=None, help="Override expected model SHA-256")
    p_imp.add_argument("--cache-dir", required=True, help="Absolute host path for persistent SSD /cache")
    p_imp.add_argument("--tuning-out", required=True, help="Absolute host path for 0600 Layer-2 tuning.conf")
    p_imp.add_argument("--device", required=True, help="Canonical NVIDIA GPU UUID (GPU-...) or integer index")
    p_imp.add_argument("--data-port", type=int, required=True)
    p_imp.add_argument("--admin-port", type=int, required=True)
    p_imp.add_argument("--image", default=None, help="Override local OCI image tag")
    p_imp.add_argument("--gateway-port", type=int, default=9200)
    p_imp.add_argument("--ram-gib", default="auto")
    p_imp.add_argument("--vram-gib", type=int, default=32)
    p_imp.add_argument("--ssd-gib", type=int, default=None)
    p_imp.add_argument("--concurrency", type=int, default=None)
    p_imp.add_argument("--max-context", type=int, default=None)
    p_imp.add_argument("--vision", action="store_true", help="Enable built-in VL tower (fail-closed if artifact lacks vision)")
    p_imp.add_argument(
        "--vision-residency",
        choices=("overlay", "resident", "auto", "cpu"),
        default="overlay",
    )
    p_imp.add_argument("--apply", action="store_true", help="Write 0600 tuning.conf and CAS-PUT to AtlasFabric")
    p_imp.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    catalog = preset_lib.load_catalog(args.catalog)

    if args.sub == "validate":
        errors = preset_lib.validate_catalog(catalog, base_dir=args.catalog.parent)
        out = {
            "ok": not errors,
            "catalog": str(args.catalog),
            "models": sorted((catalog.get("models") or {}).keys()),
            "presets_count": len(catalog.get("presets") or []),
            "errors": errors,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if not errors else 1

    if args.sub == "list":
        rows = preset_lib.list_presets(catalog, model_id=args.model)
        if args.as_json:
            print(json.dumps({"schema_version": catalog["schema_version"], "presets": rows}, ensure_ascii=False, indent=2))
        else:
            for p in rows:
                mark = "*" if p.get("recommended") else " "
                t = p["tuning"]
                print(
                    f"[{mark}] {p['preset_id']}  kv={t.get('kv-dtype')}  C={t.get('max-concurrency')}  "
                    f"ctx={t.get('max-context')}  ram={t.get('host-cache-mib')}MiB  ssd={t.get('disk-kv-gib', 0)}GiB"
                )
        return 0

    if args.sub == "show":
        preset, model_meta = preset_lib.get_preset(catalog, args.preset_id)
        out = {"model": model_meta, "preset": preset}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.sub == "plan":
        plan = preset_lib.plan_preset(
            catalog,
            args.preset_id,
            host_ram_gib=_parse_optional_ram_gib(args.ram_gib),
            gpu_vram_gib=args.vram_gib,
            disk_kv_gib=args.ssd_gib,
            max_concurrency=args.concurrency,
            max_context=args.max_context,
            vision=args.vision,
            vision_residency=args.vision_residency,
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0 if plan["ok"] else 2

    if args.sub == "render":
        plan = preset_lib.plan_preset(
            catalog,
            args.preset_id,
            host_ram_gib=_parse_optional_ram_gib(args.ram_gib),
            gpu_vram_gib=args.vram_gib,
            disk_kv_gib=args.ssd_gib,
            max_concurrency=args.concurrency,
            max_context=args.max_context,
            vision=args.vision,
            vision_residency=args.vision_residency,
        )
        if not plan["ok"]:
            print(json.dumps(plan, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        content = preset_lib.render_tuning_conf(
            plan["tuning"],
            header_lines=[
                f"AtlasInfer Preset: {plan['preset_id']} ({plan['architecture']})",
                f"Sized for {plan['host_ram_gib']} GiB RAM / {plan['gpu_vram_gib']} GiB VRAM / {plan['sizing']['planned_disk_kv_gib']} GiB SSD",
            ],
        )
        if args.out is None:
            sys.stdout.write(content)
        else:
            meta = preset_lib.write_tuning_conf_0600(args.out, content)
            print(json.dumps({"ok": True, "written": meta, "plan": plan}, ensure_ascii=False, indent=2))
        return 0

    if args.sub == "import":
        plan = preset_lib.plan_preset(
            catalog,
            args.preset_id,
            host_ram_gib=_parse_optional_ram_gib(args.ram_gib),
            gpu_vram_gib=args.vram_gib,
            disk_kv_gib=args.ssd_gib,
            max_concurrency=args.concurrency,
            max_context=args.max_context,
            vision=args.vision,
            vision_residency=args.vision_residency,
        )
        if not plan["ok"]:
            print(json.dumps(plan, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        exported = preset_lib.build_atlasfabric_engine_spec(
            catalog,
            plan,
            engine_id=args.engine_id,
            model_path=args.model_path,
            model_sha256=args.model_sha256,
            tuning_conf_host_path=args.tuning_out,
            cache_dir=args.cache_dir,
            gpu_uuid=args.device,
            data_port=args.data_port,
            admin_port=args.admin_port,
            image_ref=args.image,
        )
        content = preset_lib.render_tuning_conf(
            plan["tuning"],
            header_lines=[
                f"AtlasInfer Preset: {plan['preset_id']} ({plan['architecture']})",
                f"AtlasFabric engine_id={args.engine_id} | 0600 read-only Layer-2 tuning file",
            ],
        )
        if not args.apply:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "engine_id": args.engine_id,
                        "tuning_out": args.tuning_out,
                        "tuning_conf": content,
                        "plan": plan,
                        "engine_spec": exported["spec"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        # Apply mode: ensure cache dir (0700), atomically write 0600 tuning.conf, CAS-PUT to AtlasFabric.
        if int(plan["tuning"].get("disk-kv-gib", 0)) > 0:
            Path(args.cache_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
        written = preset_lib.write_tuning_conf_0600(Path(args.tuning_out), content)
        current = request(args.gateway_port, "/admin/engines")
        engines = dict(current.get("engines") or {})
        engines[args.engine_id] = exported["spec"]
        put_body = {
            "expected_revision": current.get("revision", 0),
            "engines": engines,
        }
        updated = request_method(args.gateway_port, "PUT", "/admin/engines", body=put_body)
        print(
            json.dumps(
                {
                    "ok": True,
                    "applied": True,
                    "engine_id": args.engine_id,
                    "tuning_file": written,
                    "gateway_revision": updated.get("revision"),
                    "preset_id": plan["preset_id"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preset":
        raise SystemExit(_run_preset_cli(sys.argv[2:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "check", "direct", "verify-managed", "preset"])
    parser.add_argument("--root", type=Path, default=Path.home() / ".atlasfabric-atlasinfer")
    parser.add_argument("--data-port", type=int, default=18090)
    parser.add_argument("--admin-port", type=int, default=18091)
    parser.add_argument("--gateway-port", type=int, default=9200)
    parser.add_argument("--deployment-id", default=None, help="AtlasFabric managed deployment ID (for verify-managed)")
    parser.add_argument(
        "--model",
        default="auto",
        help="Target model ID (e.g. qwen4-35b-a3b-nvfp4 or muse-glimmer-1.5-30b-nvfp4; 'auto' detects from /v1/models)",
    )
    args = parser.parse_args()
    if args.action == "init":
        model = detect_served_model(args.data_port) if args.model == "auto" else args.model
        initialize(args.root, args.data_port, model=model)
    elif args.action == "direct":
        model = detect_served_model(args.data_port) if args.model == "auto" else args.model
        verify_server(args.data_port, model=model)
        if args.admin_port > 0:
            verify_admin_status(args.admin_port, model=model)
        smoke(args.data_port, None, model=model)
    elif args.action == "verify-managed":
        if not args.deployment_id:
            raise SystemExit("verify-managed requires --deployment-id")
        expected_model = None if args.model == "auto" else args.model
        diag = verify_managed_rsi_diagnostics(args.gateway_port, args.deployment_id, model=expected_model)
        if args.admin_port > 0:
            verify_admin_status(args.admin_port, model=diag["served_model"])
    else:
        status = request(args.gateway_port, "/api/status")
        if not status.get("root") or Path(status["root"]).resolve() != args.root.resolve():
            raise RuntimeError("gateway belongs to a different root")
        model = args.model
        if model == "auto":
            profiles = json.loads((args.root / "config/profiles.json").read_text())["profiles"]
            model = profiles["atlasinfer"]["models"][0]
        smoke(args.gateway_port, (args.root / "secrets/keys/local").read_text(), model=model)
