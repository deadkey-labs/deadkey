"""Unit tests for v2.3.0 Dynamo/vLLM/SGLang DK-KV Sealed KV Integrity Guard + Proxy Ed25519 Audit Sink."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from deadkey import (
    CommitLedger,
    DynamoVllmKvGuard,
    Ed25519Keypair,
    MemoryStore,
)
from deadkey.epistemic_proxy import EpistemicProxyRuntime, create_proxy_server


class TestDynamoVllmKvGuardAndProxyAudit(unittest.TestCase):
    def test_01_seal_verify_epoch_invalidation_and_live_flush_callback(self) -> None:
        flush_hits: list[str] = []

        class MockEngine(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                flush_hits.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                body = b'{"status":"flushed"}'
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockEngine)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                cache_dir = td_p / "kv_offload"
                cache_dir.mkdir()
                shard1 = cache_dir / "prefix_0001.kv"
                shard2 = cache_dir / "prefix_0002.safetensors"
                shard1.write_bytes(b"KVSHARD1" * 16384)
                shard2.write_bytes(b"KVSHARD2" * 16384)

                store = MemoryStore(td_p / "mem.db")
                try:
                    rid = store.add_semantic_fact("policy_v1 active", category="policy")
                    kp = Ed25519Keypair.generate()
                    ledger = CommitLedger(td_p / "kv_audit.jsonl")
                    skey = b"dynamo-vllm-sglang-test-secret!!"

                    guard = DynamoVllmKvGuard(
                        engine="sglang",
                        server_url=f"http://127.0.0.1:{port}",
                        store=store,
                        secret_key=skey,
                        chunk_size=65536,
                        audit_ledger=ledger,
                        audit_keypair=kp,
                    )

                    # 1. Seal all shards + verify clean pass (no flush!)
                    s_res = guard.seal_directory(cache_dir, model_id="Qwen/Qwen3-8B-AWQ")
                    self.assertTrue(s_res["ok"])
                    self.assertEqual(s_res["shards_sealed"], 2)
                    self.assertIsNotNone(s_res["audit_entry_hash"])

                    v_ok = guard.verify_directory(cache_dir, expected_model_id="Qwen/Qwen3-8B-AWQ")
                    self.assertTrue(v_ok.ok)
                    self.assertEqual(v_ok.shards_verified, 2)
                    self.assertEqual(v_ok.total_bytes_checked, shard1.stat().st_size + shard2.stat().st_size)
                    self.assertEqual(len(flush_hits), 0)

                    # 2. Supersede policy in MemoryStore -> epoch advances -> fail-closed + live POST /flush_cache!
                    store.supersede(target_id=rid, correction="policy_v2 active")
                    v_stale = guard.verify_directory(cache_dir, expected_model_id="Qwen/Qwen3-8B-AWQ")
                    self.assertFalse(v_stale.ok)
                    self.assertEqual(v_stale.shards_failed, 2)
                    self.assertIsNotNone(v_stale.flush_result)
                    self.assertTrue(v_stale.flush_result.flushed)
                    self.assertEqual(flush_hits, ["/flush_cache"])

                    # 3. Re-seal under new epoch, then flip 1 bit inside shard2 -> fail-closed + second flush!
                    guard.seal_directory(cache_dir, model_id="Qwen/Qwen3-8B-AWQ")
                    raw = bytearray(shard2.read_bytes())
                    raw[4096] ^= 0x01
                    shard2.write_bytes(bytes(raw))
                    v_tam = guard.verify_directory(cache_dir, expected_model_id="Qwen/Qwen3-8B-AWQ")
                    self.assertFalse(v_tam.ok)
                    self.assertEqual(v_tam.shards_verified, 1)
                    self.assertEqual(v_tam.shards_failed, 1)
                    self.assertEqual(len(flush_hits), 2)

                    # 4. Verify Ed25519 signed ledger recorded all 5 seal/verify operations intact!
                    led_audit = ledger.verify(trusted_pubkeys=[kp.public_key])
                    self.assertTrue(led_audit.ok, led_audit.errors)
                    self.assertEqual(led_audit.entries_checked, 5)
                finally:
                    store.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_02_epistemic_proxy_appends_ed25519_signed_audit_ledger(self) -> None:
        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0") or 0)
                _ = self.rfile.read(n)
                resp = {
                    "id": "chatcmpl-test",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from verified upstream."}}],
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        up = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        up_port = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                led_p = td_p / "proxy_audit.jsonl"
                key_p = td_p / "proxy_signer.key.json"
                rt = EpistemicProxyRuntime(
                    upstream_url=f"http://127.0.0.1:{up_port}",
                    db_path=td_p / "mem.db",
                    provider="vllm",
                    audit_ledger_path=led_p,
                    audit_key_path=key_p,
                )
                px = create_proxy_server(rt, host="127.0.0.1", port=0)
                px_port = px.server_address[1]
                threading.Thread(target=px.serve_forever, daemon=True).start()
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{px_port}/v1/chat/completions",
                        data=json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "Hi!"}]}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        audit_hdr = r.headers.get("X-Deadkey-Audit-Hash")
                        body = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(audit_hdr and len(audit_hdr) == 64)
                    self.assertEqual(body["x_epistemic_audit"]["ed25519_ledger"]["entry_hash"], audit_hdr)

                    pub_p = td_p / "proxy_signer.pub.json"
                    self.assertTrue(pub_p.is_file())
                    v = CommitLedger(led_p).verify(trusted_pubkeys=[pub_p])
                    self.assertTrue(v.ok, v.errors)
                    self.assertEqual(v.entries_checked, 1)
                finally:
                    px.shutdown()
                    px.server_close()
                    rt.close()
        finally:
            up.shutdown()
            up.server_close()


if __name__ == "__main__":
    unittest.main()
