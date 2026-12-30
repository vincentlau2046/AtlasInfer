"""Unit tests for the real AtlasFabric multi-tool E2E qualification harness."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from bench.atlas.e2e_atlasfabric_multitool import (
    parse_prometheus_metrics,
    run_phase_a_specstitch,
    run_phase_b_concurrent_multitool,
    verify_gateway_auth_and_root,
)


class _MockState:
    def __init__(self, root: Path, key: str, model: str) -> None:
        self.root = root
        self.key = key
        self.model = model
        self.lock = threading.Lock()
        self.inflight = 0
        self.specstitch_queued = 0
        self.specstitch_completed = 0
        self.specstitch_hits = 0
        self.specstitch_preempted = 0
        self.openai_reqs = 0
        self.anthropic_reqs = 0


def _start_mock_servers(state: _MockState):
    class GatewayHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/api/status":
                body = json.dumps({"root": str(state.root), "status": "running"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            auth = self.headers.get("Authorization")
            if auth != f"Bearer {state.key}":
                err_body = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return
            req = json.loads(raw_body.decode())
            with state.lock:
                state.inflight += 1
                concurrent_now = state.inflight
            try:
                if self.path == "/v1/chat/completions":
                    with state.lock:
                        state.openai_reqs += 1
                        if concurrent_now <= 2 and req.get("tools"):
                            state.specstitch_queued += 1
                            state.specstitch_completed += 1
                            if len(req.get("messages", [])) > 2:
                                state.specstitch_hits += 1
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    user_text = req["messages"][-1]["content"]
                    if "GATEWAY_OK_7419" in str(user_text):
                        frames = [
                            {"choices": [{"delta": {"content": "GATEWAY_OK_7419"}}]},
                            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 4}},
                        ]
                    elif req.get("tools"):
                        frames = [
                            {"choices": [{"delta": {"reasoning_content": "checking symbol"}}]},
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_mock_1",
                                                    "function": {
                                                        "name": "run_grep",
                                                        "arguments": '{"pattern":"detached","path":"src"}',
                                                    },
                                                }
                                            ]
                                        }
                                    }
                                ]
                            },
                            {
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 1000,
                                    "completion_tokens": 24,
                                    "prompt_tokens_details": {"cached_tokens": 900},
                                },
                            },
                        ]
                    else:
                        frames = [
                            {"choices": [{"delta": {"content": "Summary complete."}}]},
                            {
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 1200,
                                    "completion_tokens": 12,
                                    "prompt_tokens_details": {"cached_tokens": 1150},
                                },
                            },
                        ]
                    for fr in frames:
                        self.wfile.write(("data: " + json.dumps(fr) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                if self.path == "/v1/messages":
                    with state.lock:
                        state.anthropic_reqs += 1
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    events = [
                        {
                            "type": "message_start",
                            "message": {
                                "usage": {
                                    "input_tokens": 100,
                                    "cache_read_input_tokens": 800,
                                    "cache_creation_input_tokens": None,
                                }
                            },
                        },
                        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
                        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "inspecting"}},
                    ]
                    if req.get("tools"):
                        events.extend(
                            [
                                {
                                    "type": "content_block_start",
                                    "index": 1,
                                    "content_block": {"type": "tool_use", "id": "toolu_1", "name": "run_grep"},
                                },
                                {
                                    "type": "content_block_delta",
                                    "index": 1,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": '{"pattern":"Spill","path":"src"}',
                                    },
                                },
                            ]
                        )
                    else:
                        events.extend(
                            [
                                {"type": "content_block_start", "index": 1, "content_block": {"type": "text"}},
                                {
                                    "type": "content_block_delta",
                                    "index": 1,
                                    "delta": {"type": "text_delta", "text": "Session finished."},
                                },
                            ]
                        )
                    events.extend(
                        [
                            {"type": "message_delta", "usage": {"output_tokens": 18}},
                            {"type": "message_stop"},
                        ]
                    )
                    for ev in events:
                        self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
                    self.wfile.flush()
                    return
                self.send_response(404)
                self.end_headers()
            finally:
                with state.lock:
                    state.inflight -= 1

    class AdminHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/metrics":
                body = (
                    f"atlas_specstitch_queued_total {state.specstitch_queued}\n"
                    f"atlas_specstitch_completed_total {state.specstitch_completed}\n"
                    f"atlas_specstitch_hits_total {state.specstitch_hits}\n"
                    f"atlas_specstitch_preempted_total {state.specstitch_preempted}\n"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/status":
                body = json.dumps(
                    {
                        "state": "L0_ACTIVE",
                        "model_id": state.model,
                        "kv_dtype": "int8",
                        "think_stitch": "tool-gap-spec",
                        "peak_cgroup_anon_mib": 4096.0,
                        "host_weight_shadow_mib": 0.0,
                        "swap_delta_mib": 0.0,
                        "spill_async_count": 2,
                        "spill_sync_count": 0,
                        "restore_write_overlaps": 0,
                        "ple_read_p99_ms": 0.0,
                        "storage_io_status": "ok",
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    gw = ThreadingHTTPServer(("127.0.0.1", 0), GatewayHandler)
    adm = ThreadingHTTPServer(("127.0.0.1", 0), AdminHandler)
    for srv in (gw, adm):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    return gw, adm


class AtlasFabricMultitoolE2ETest(unittest.TestCase):
    def test_prometheus_parser(self):
        parsed = parse_prometheus_metrics(
            '# HELP a test\natlas_specstitch_hits_total 3\natlas_specstitch_miss_total{reason="evicted"} 0\n'
        )
        self.assertEqual(parsed["atlas_specstitch_hits_total"], 3.0)
        self.assertEqual(parsed['atlas_specstitch_miss_total{reason="evicted"}'], 0.0)

    def test_full_mock_gateway_e2e_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "af-root"
            root.mkdir()
            state = _MockState(root, "sk-test-key", "muse-glimmer-1.5-30b-nvfp4")
            gw, adm = _start_mock_servers(state)
            try:
                auth = verify_gateway_auth_and_root(
                    gw.server_port, root, state.key, state.model
                )
                self.assertEqual(auth["unauth_status"], 401)

                phase_a = run_phase_a_specstitch(
                    gw.server_port, adm.server_port, state.key, state.model,
                    turns=4, tool_gap_s=0.0,
                )
                self.assertTrue(phase_a["expect_specstitch"])
                self.assertGreater(phase_a["specstitch_delta"]["hits"], 0)
                self.assertGreater(phase_a["total_valid_tool_calls"], 0)

                phase_b = run_phase_b_concurrent_multitool(
                    gw.server_port, adm.server_port, state.key, state.model,
                    sessions=6, turns=3,
                )
                self.assertEqual(phase_b["requests_ok"], 18)
                self.assertEqual(phase_b["openai_sessions"], 3)
                self.assertEqual(phase_b["anthropic_sessions"], 3)
                self.assertGreater(phase_b["valid_tool_calls"], 0)
                self.assertEqual(phase_b["end_status"]["spill_sync_count"], 0)
                self.assertEqual(phase_b["end_status"]["restore_write_overlaps"], 0)
            finally:
                gw.shutdown()
                adm.shutdown()
                gw.server_close()
                adm.server_close()


if __name__ == "__main__":
    unittest.main()
