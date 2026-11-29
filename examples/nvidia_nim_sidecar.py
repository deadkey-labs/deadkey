"""NVIDIA NIM & TensorRT-LLM 0-VRAM Epistemic Sidecar Example (`deadkey`).

Demonstrates wrapping any NVIDIA NIM container (`:8000`), TensorRT-LLM `trtllm-serve` (`:8000`),
or NVIDIA API Catalog endpoint (`https://integrate.api.nvidia.com/v1`) behind Deadkey's
deterministic Epistemic Commit Gate + Bi-Temporal SQLite Memory + 28-byte binary `DK` wire.

Run an instant self-contained offline demonstration (zero API key or GPU required):
    python examples/nvidia_nim_sidecar.py --demo-offline

Or point at a live local NVIDIA NIM / TensorRT-LLM server:
    deadkey-proxy --provider nvidia_nim_local --port 8788 --db ./nim_memory.db
    deadkey-proxy --provider tensorrt_llm --upstream http://127.0.0.1:8000 --port 8788
    deadkey-proxy --provider nvidia_nim_cloud --default-model nvidia/llama-3.3-nemotron-super-49b-v1
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deadkey.epistemic_algebra import EpistemicOpinion, evaluate_commit
from deadkey.epistemic_proxy import EpistemicProxyRuntime, create_proxy_server


def run_offline_demo() -> int:
    captured_requests: list[dict[str, Any]] = []

    class MockNIMHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            captured_requests.append(body)
            user_msg = body["messages"][-1]["content"]

            # Turn 1: Grounded answer using bi-temporal memory injected by Deadkey sidecar
            # Turn 2: Simulated confabulation + forged receipt caught deterministically by Deadkey!
            if "exact byte size" in user_msg.lower():
                reply = (
                    "[VERIFIED RECEIPT tool=file_info] deploy.yaml is exactly 4,096 bytes and 128 lines "
                    "(sha256 aabbccdd1122)."
                )
            else:
                reply = "Per active bi-temporal memory, webhook signing migrated to Ed25519 via X-Edge-Sig-V2."

            out = json.dumps({
                "id": "nim-demo-001",
                "object": "chat.completion",
                "model": body.get("model", "nvidia/llama-3.3-nemotron-super-49b-v1"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    nim_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockNIMHandler)
    nim_port = nim_srv.server_address[1]
    threading.Thread(target=nim_srv.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "nim_sidecar.db"
        rt = EpistemicProxyRuntime(
            provider="nvidia_nim_local",
            upstream_url=f"http://127.0.0.1:{nim_port}",
            db_path=db_path,
            default_model="nvidia/llama-3.3-nemotron-super-49b-v1",
        )
        # Seed a superseded fact -> newer active fact to demonstrate bi-temporal memory injection
        rt.store.add_event(
            event_id="EV-OLD-01",
            kind="observation",
            text="Webhook signing uses legacy HMAC-SHA256 in X-Edge-HMAC.",
            status="ACTIVE",
            valid_from="2026-08-01",
        )
        rt.store.supersede(
            target_id="EV-OLD-01",
            correction="Webhook signing migrated to Ed25519 in header X-Edge-Sig-V2.",
            transition="SUPERSEDENCE",
            source="nim_sidecar_demo",
            reason="Migrated to Ed25519",
        )
        rt.store.fuse_evidence("EV-OLD-01", positive=0.0, negative=10.0)

        proxy_srv = create_proxy_server(rt, host="127.0.0.1", port=0)
        proxy_port = proxy_srv.server_address[1]
        threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()

        try:
            def _post(prompt: str) -> tuple[dict[str, Any], dict[str, str]]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                    data=json.dumps({"messages": [{"role": "user", "content": prompt}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as r:
                    return json.loads(r.read().decode("utf-8")), dict(r.headers.items())

            # 1. Grounded bi-temporal query
            res1, hdr1 = _post("What webhook signing header is currently active?")
            audit1 = res1["x_epistemic_audit"]
            op1, _ = EpistemicOpinion.unpack_wire(bytes.fromhex(audit1["opinion_wire_hex"]))
            print("[DEMO 1 - BI-TEMPORAL MEMORY + NIM SIDECAR]")
            print(f"  Provider:       {audit1['provider']} (VRAM overhead: {audit1['vram_overhead_mib']} MiB)")
            print(f"  Gate Passed:    {audit1['passed']} | Header: X-Deadkey-Gate-Passed={hdr1.get('X-Deadkey-Gate-Passed')}")
            print(f"  28B DK Wire:    {audit1['opinion_wire_hex']} -> decision={evaluate_commit([op1]).decision} (b={op1.belief:.2f}, u={op1.uncertainty:.2f})")
            print(f"  Reply:          {res1['choices'][0]['message']['content']}")

            # 2. Forged receipt + fabricated file metrics intercepted deterministically
            res2, hdr2 = _post("Check the exact byte size and line count of deploy.yaml on disk.")
            audit2 = res2["x_epistemic_audit"]
            op2, _ = EpistemicOpinion.unpack_wire(bytes.fromhex(audit2["opinion_wire_hex"]))
            print("\n[DEMO 2 - FORGED RECEIPT & FABRICATED METRICS BLOCKED]")
            print(f"  Gate Passed:    {audit2['passed']} | Action: {audit2['action']} | Violations: {audit2['violations']}")
            print(f"  28B DK Wire:    {audit2['opinion_wire_hex']} -> decision={evaluate_commit([op2]).decision} (b={op2.belief:.2f}, d={op2.disbelief:.2f})")
            print(f"  Safe Output:    {res2['choices'][0]['message']['content']}")
        finally:
            proxy_srv.shutdown()
            proxy_srv.server_close()
            rt.close()
            nim_srv.shutdown()
            nim_srv.server_close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Deadkey NVIDIA NIM / TensorRT-LLM Sidecar Example")
    ap.add_argument("--demo-offline", action="store_true", help="Run self-contained offline sidecar demo")
    args = ap.parse_args()
    if args.demo_offline:
        return run_offline_demo()
    print("Pass --demo-offline for the self-contained demo, or run `deadkey-proxy --provider nvidia_nim_local`.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
