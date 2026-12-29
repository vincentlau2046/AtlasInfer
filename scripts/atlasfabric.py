"""Create a dedicated AtlasFabric 0.1.69 root and qualify its local Qwen4 route."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets

MODEL = "qwen4-35b-a3b-nvfp4"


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


def verify_server(port):
    if request(port, "/readyz").get("status") != "ready":
        raise RuntimeError("AtlasInfer is not ready")
    if MODEL not in [m["id"] for m in request(port, "/v1/models")["data"]]:
        raise RuntimeError("Qwen4 is not served on this port")


def initialize(root, port):
    if root.exists():
        raise FileExistsError(f"refusing to overwrite {root}")
    verify_server(port)
    # AtlasFabric 0.1.69 stores external upstreams with the 'cloud' profile kind.
    endpoint = f"http://127.0.0.1:{port}"
    profile = dict(kind="cloud", source="user", enabled=True, default_route=True,
                   models=[MODEL], ingress=dict(openai=True, anthropic=True),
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
    print(f"Created {root}. Keep secrets/keys/local private.")


def smoke(port, key):
    for anthropic in (False, True):
        path = "/v1/messages" if anthropic else "/v1/chat/completions"
        body = dict(model=MODEL, max_tokens=48, temperature=0,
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
            print(f"PASS {path} stream={streaming}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "check", "direct"])
    parser.add_argument("--root", type=Path, default=Path.home() / ".atlasfabric-atlasinfer")
    parser.add_argument("--data-port", type=int, default=18090)
    parser.add_argument("--gateway-port", type=int, default=9200)
    args = parser.parse_args()
    if args.action == "init":
        initialize(args.root, args.data_port)
    elif args.action == "direct":
        verify_server(args.data_port)
        smoke(args.data_port, None)
    else:
        status = request(args.gateway_port, "/api/status")
        if not status.get("root") or Path(status["root"]).resolve() != args.root.resolve():
            raise RuntimeError("gateway belongs to a different root")
        smoke(args.gateway_port, (args.root / "secrets/keys/local").read_text())
