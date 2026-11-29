"""Deadkey Sealed KV (`DK-KV`) Zero-GPU Demo.

Demonstrates:
  1. Sealing a synthetic `llama.cpp` `qsgg` KV slot file with a `192 + 16*N`-byte `.dkkv` Merkle
     sidecar + shared-key BLAKE2s-128 MAC + bi-temporal `MemoryStore` epoch binding.
  2. Fail-closed rejection on wrong shared key and on memory-epoch drift after `MemoryStore.supersede(...)`.
  3. Safe default (`lazy_overlap=False`): rejects a 1-bit interior KV tamper BEFORE VRAM is touched.
  4. Opt-in overlapped mode (`lazy_overlap=True`): post-restore recovery catches the 1-bit interior
     tamper and automatically fires `POST /slots/0?action=erase`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deadkey import (
    MemoryStore,
    memory_epoch_fingerprint,
    restore_sealed_slot,
    seal_kv_file,
    verify_kv_lazy,
)


def main() -> int:
    chunk_sz = 1024 * 1024  # 1 MiB chunks (8 MiB synthetic fixture)
    shared_key = b"demo-tenant-shared-key-32-bytes!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        kv_p = td_p / "slot0_prefix.bin"
        blob = bytearray(8 * chunk_sz)
        blob[0:12] = b"qsgg\x04\x00\x00\x00\x00\x10\x00\x00"  # 4,096 tokens
        for c in range(8):
            blob[c * chunk_sz + 32 : c * chunk_sz + 64] = hashlib.sha256(f"blk-{c}".encode()).digest()
        kv_p.write_bytes(blob)

        store = MemoryStore(td_p / "demo_memory.db")
        try:
            fid = store.add_semantic_fact("Queue drainer listens on port 6379.", source="demo")
            ep1 = memory_epoch_fingerprint(store, secret_key=shared_key)

            seal = seal_kv_file(
                kv_p,
                chunk_size=chunk_sz,
                slot_id=0,
                model_id="gemma-4-31b-it",
                memory_epoch_fp=ep1,
                cvec_scale=1.8,
                tenant_id="tenant-alpha",
                secret_key=shared_key,
            )
            print(f"[1] Sealed 8 MiB qsgg KV -> {seal['sidecar_bytes']} B .dkkv ({seal['integrity_model']}, {seal['elapsed_ms']:.2f} ms)")

            ok_lazy = verify_kv_lazy(
                kv_p,
                expected_model_id="gemma-4-31b-it",
                expected_memory_epoch_fp=ep1,
                expected_cvec_scale=1.8,
                secret_key=shared_key,
                spot_chunks=4,
            )
            print(
                f"[2] Tier A Pre-Gate: ok={ok_lazy['ok']} ({ok_lazy['elapsed_ms']:.2f} ms, "
                f"interior 1-chunk catch p={ok_lazy['interior_single_chunk_catch_prob']}, "
                f"verified_bytes={ok_lazy['verified_byte_fraction']})"
            )

            bad_key = verify_kv_lazy(kv_p, secret_key=b"wrong-shared-key-32-bytes-000000")
            print(f"[3] Wrong Shared-Key MAC: ok={bad_key['ok']} status={bad_key['status']}")

            store.supersede(target_id=fid, correction="Queue drainer moved to port 7443 with mTLS.", reason="policy")
            ep2 = memory_epoch_fingerprint(store, secret_key=shared_key)
            stale = verify_kv_lazy(kv_p, expected_memory_epoch_fp=ep2, secret_key=shared_key)
            print(f"[4] Stale Memory-Epoch Reject: ok={stale['ok']} status={stale['status']} ({stale['elapsed_ms']:.2f} ms)")

            # Flip 1 bit in interior chunk #4 (outside spot_chunks=2)
            tamper_off = 4 * chunk_sz + 777
            with kv_p.open("r+b") as fh:
                fh.seek(tamper_off)
                b0 = fh.read(1)
                fh.seek(tamper_off)
                fh.write(bytes([b0[0] ^ 0x01]))

            calls: list[str] = []

            class _MockLlama(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0") or 0)
                    _ = self.rfile.read(n)
                    calls.append(self.path)
                    raw = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLlama)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Safe default (lazy_overlap=False): blocks BEFORE touching VRAM!
                sync_rest = restore_sealed_slot(
                    f"http://127.0.0.1:{port}",
                    td_p,
                    kv_p.name,
                    slot_id=0,
                    expected_model_id="gemma-4-31b-it",
                    expected_memory_epoch_fp=ep1,
                    expected_cvec_scale=1.8,
                    secret_key=shared_key,
                )
                print(f"[5] Safe Default (Verify-Before-Restore): ok={sync_rest['ok']} phase={sync_rest['phase']} vram_touched={sync_rest['vram_touched']} calls={calls}")
                assert not sync_rest["ok"] and not sync_rest["vram_touched"] and calls == []

                # Opt-in overlapped recovery (lazy_overlap=True): restores then auto-erases on tamper
                ov_rest = restore_sealed_slot(
                    f"http://127.0.0.1:{port}",
                    td_p,
                    kv_p.name,
                    slot_id=0,
                    expected_model_id="gemma-4-31b-it",
                    expected_memory_epoch_fp=ep1,
                    expected_cvec_scale=1.8,
                    secret_key=shared_key,
                    spot_chunks=2,
                    lazy_overlap=True,
                    auto_evict_on_tamper=True,
                )
                print(
                    f"[6] Opt-In Overlap Post-Restore Recovery: ok={ov_rest['ok']} phase={ov_rest['phase']} "
                    f"evicted={ov_rest['evicted']} bad_chunk={ov_rest['tier_b']['first_bad_chunk']} calls={calls}"
                )
                assert not ov_rest["ok"] and ov_rest["evicted"] and ov_rest["tier_b"]["first_bad_chunk"] == 4
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            store.close()
    print("[PASS] Sealed KV Demo Complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
