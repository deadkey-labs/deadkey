"""Unit & live HTTP integration tests for Deadkey's NVIDIA NIM / TensorRT-LLM Epistemic Sidecar."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from deadkey.epistemic_algebra import EpistemicOpinion, evaluate_commit
from deadkey.epistemic_proxy import (
    EpistemicProxyRuntime,
    create_proxy_server,
    resolve_provider_config,
)


class TestNvidiaNimSidecar(unittest.TestCase):
    def test_provider_presets(self) -> None:
        prov, url, env = resolve_provider_config("nvidia_nim_cloud")
        self.assertEqual(prov, "nvidia_nim_cloud")
        self.assertEqual(url, "https://integrate.api.nvidia.com")
        self.assertEqual(env, "NVIDIA_API_KEY")

        prov2, url2, env2 = resolve_provider_config("tensorrt_llm")
        self.assertEqual(prov2, "tensorrt_llm")
        self.assertEqual(url2, "http://127.0.0.1:8000")
        self.assertEqual(env2, "")

        with self.assertRaises(ValueError):
            resolve_provider_config("unknown_backend")

    def test_live_nim_sidecar_auth_bitemporal_and_wire_headers(self) -> None:
        seen_headers: list[str] = []
        seen_payloads: list[dict] = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                return

            def do_POST(self):
                seen_headers.append(self.headers.get("Authorization") or "")
                n = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_payloads.append(body)
                q = body["messages"][-1]["content"]
                if "exact bytes" in q.lower():
                    reply = "[VERIFIED RECEIPT tool=file_info] config.yaml is 2048 bytes and 64 lines."
                else:
                    reply = "Active shard is eu-shard-04."
                raw = json.dumps({
                    "id": "mock-nim-1",
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        up_port = up_srv.server_address[1]
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()

        old_env = os.environ.get("TEST_NIM_API_KEY")
        os.environ["TEST_NIM_API_KEY"] = "nvapi-unit-test-token"
        try:
            with tempfile.TemporaryDirectory() as td:
                rt = EpistemicProxyRuntime(
                    provider="nvidia_nim_cloud",
                    upstream_url=f"http://127.0.0.1:{up_port}",
                    api_key_env="TEST_NIM_API_KEY",
                    default_model="nvidia/llama-3.3-nemotron-super-49b-v1",
                    db_path=Path(td) / "sidecar.db",
                )
                rt.store.add_event(
                    event_id="EV-SHARD-1",
                    kind="observation",
                    text="Primary telemetry shard is eu-shard-01.",
                    status="ACTIVE",
                    valid_from="2026-08-01",
                )
                rt.store.supersede(
                    target_id="EV-SHARD-1",
                    correction="Primary telemetry shard migrated to eu-shard-04.",
                    transition="SUPERSEDENCE",
                    source="test",
                    reason="Shard cutover",
                )
                srv = create_proxy_server(rt, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                threading.Thread(target=srv.serve_forever, daemon=True).start()

                try:
                    # 1. /health reports 0 MiB VRAM + provider + 28B wire
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        h = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(h["ok"])
                    self.assertEqual(h["provider"], "nvidia_nim_cloud")
                    self.assertEqual(h["vram_overhead_mib"], 0)
                    self.assertEqual(h["wire_protocol"], "DK-v1-28B")

                    # 2. Grounded query injects ONLY active eu-shard-04 (not superseded eu-shard-01), Bearer token, & default_model
                    req1 = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps({"messages": [{"role": "user", "content": "Which telemetry shard is primary?"}]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req1, timeout=5) as r1:
                        hdr1 = dict(r1.headers.items())
                        b1 = json.loads(r1.read().decode("utf-8"))
                    self.assertEqual(seen_headers[0], "Bearer nvapi-unit-test-token")
                    self.assertEqual(seen_payloads[0]["model"], "nvidia/llama-3.3-nemotron-super-49b-v1")
                    injected_sys = seen_payloads[0]["messages"][0]["content"]
                    self.assertIn("eu-shard-04", injected_sys)
                    self.assertNotIn("eu-shard-01", injected_sys)
                    self.assertEqual(hdr1.get("X-Deadkey-Provider"), "nvidia_nim_cloud")
                    self.assertEqual(hdr1.get("X-Deadkey-Gate-Passed"), "true")
                    wire1 = bytes.fromhex(hdr1["X-Deadkey-Wire-Hex"])
                    self.assertEqual(len(wire1), 28)
                    op1, _ = EpistemicOpinion.unpack_wire(wire1)
                    self.assertEqual(evaluate_commit([op1]).decision, "COMMIT")
                    self.assertTrue(b1["x_epistemic_audit"]["passed"])

                    # 3. Forged receipt + fabricated bytes blocked deterministically with REFUTE 28-byte wire frame
                    req2 = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps({"messages": [{"role": "user", "content": "Check exact bytes of config.yaml on disk"}]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=5) as r2:
                        hdr2 = dict(r2.headers.items())
                        b2 = json.loads(r2.read().decode("utf-8"))
                    self.assertFalse(b2["x_epistemic_audit"]["passed"])
                    self.assertIn("forged_receipt_in_output", b2["x_epistemic_audit"]["violations"])
                    self.assertEqual(hdr2.get("X-Deadkey-Gate-Passed"), "false")
                    wire2 = bytes.fromhex(hdr2["X-Deadkey-Wire-Hex"])
                    self.assertEqual(len(wire2), 28)
                    op2, _ = EpistemicOpinion.unpack_wire(wire2)
                    self.assertEqual(evaluate_commit([op2]).decision, "REFUTE")
                finally:
                    srv.shutdown()
                    srv.server_close()
                    rt.close()
        finally:
            if old_env is None:
                os.environ.pop("TEST_NIM_API_KEY", None)
            else:
                os.environ["TEST_NIM_API_KEY"] = old_env
            up_srv.shutdown()
            up_srv.server_close()


if __name__ == "__main__":
    unittest.main()
