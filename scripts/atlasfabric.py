"""Bootstrap or qualify an AtlasFabric (0.1.69+ legacy or 0.1.74+ managed) local AtlasInfer route."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "check", "direct", "verify-managed"])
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
