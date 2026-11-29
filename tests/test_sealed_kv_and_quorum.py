"""Comprehensive unit tests for Deadkey v2.0.0: Sealed KV (`DK-KV`) & [Experimental] Epistemic Quorum."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from deadkey.epistemic_algebra import EpistemicOpinion, cumulative_fuse
from deadkey.epistemic_ir_v2 import FLAG_CONFLICT, FLAG_MERKLE_LOCKED, blake2s_128, build_frame_v2, slot_fingerprint
from deadkey.epistemic_quorum import (
    FLAG_QUORUM,
    QuorumSession,
    QuorumWitnessLedger,
    averaging_fuse,
    compute_witness_pin_mac,
    correlated_fuse,
    fuse_quorum_frames,
)
from deadkey.memory_store import MemoryStore
from deadkey.sealed_kv import (
    DKKV_ERR_BAD_MAGIC,
    DKKV_ERR_CHUNK_TAMPER,
    DKKV_ERR_CVEC_MISMATCH,
    DKKV_ERR_EPOCH_STALE,
    DKKV_ERR_HEADER_FP,
    DKKV_ERR_HEADER_MAC,
    DKKV_ERR_INVALID_ARG,
    DKKV_ERR_MERKLE_ROOT,
    DKKV_ERR_MODEL_MISMATCH,
    DKKV_ERR_SIZE_MISMATCH,
    DKKV_ERR_STALE_SEAL,
    DKKV_ERR_TRUNCATED,
    DKKV_HEADER_PREFIX_STRUCT,
    DKKV_HEADER_STRUCT,
    main as sealed_kv_cli_main,
    memory_epoch_fingerprint,
    read_kv_header,
    restore_sealed_slot,
    save_sealed_slot,
    seal_kv_file,
    sidecar_path_for,
    tier_a_interior_detection_prob,
    verify_kv_full,
    verify_kv_lazy,
)


def _make_mock_slot_server(*, fail_erase: bool = False, save_target: Path | None = None, slow_restore_s: float = 0.0):
    calls: list[str] = []

    class _MockSlot(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            _ = self.rfile.read(n)
            calls.append(self.path)
            if "action=save" in self.path and save_target is not None:
                blob = bytearray(512 * 1024)
                blob[0:12] = b"qsgg\x04\x00\x00\x00\x00\x08\x00\x00"  # 2,048 tokens
                save_target.write_bytes(blob)
                raw = json.dumps({"id_slot": 0, "n_saved": 2048}).encode("utf-8")
            elif "action=erase" in self.path and fail_erase:
                self.send_response(500)
                self.end_headers()
                return
            else:
                if "action=restore" in self.path and slow_restore_s > 0:
                    time.sleep(slow_restore_s)
                raw = json.dumps({"id_slot": 0, "ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockSlot)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port, calls


class TestSealedKVAndQuorum(unittest.TestCase):
    def test_01_golden_192b_header_layout_and_tier_a_math(self):
        # Golden deterministic 192-byte header layout vector (verifies exact field packing without external files)
        self.assertEqual(DKKV_HEADER_PREFIX_STRUCT.size, 112)
        self.assertEqual(DKKV_HEADER_STRUCT.size, 192)
        prefix = DKKV_HEADER_PREFIX_STRUCT.pack(
            b"DKKV", 1, 4194304, 382, 1600215032, 1795700000000,
            0, 6045, 1.8, 14400.0,
            b"\x11" * 16, b"\x22" * 16, b"\x33" * 16, b"\x44" * 16,
        )
        self.assertEqual(len(prefix), 112)
        self.assertEqual(prefix[:4], b"DKKV")
        # Exact hypergeometric catch probability for K=4 of 382 chunks: 2/380 ~= 0.005263
        self.assertAlmostEqual(tier_a_interior_detection_prob(382, 4, 1), 2.0 / 380.0, places=5)
        self.assertEqual(tier_a_interior_detection_prob(4, 4, 1), 1.0)
        self.assertEqual(tier_a_interior_detection_prob(382, 2, 1), 0.0)

    def test_02_sealed_kv_shared_key_mac_and_all_reject_codes(self):
        chunk_sz = 128 * 1024
        skey = b"shared-cluster-key-32-bytes-ok!!"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            kv_p = td_p / "slot0.bin"
            blob = bytearray(6 * chunk_sz)
            blob[0:12] = b"qsgg\x04\x00\x00\x00\x9d\x17\x00\x00"  # 6,045 tokens
            for c in range(6):
                blob[c * chunk_sz + 16 : c * chunk_sz + 48] = hashlib.sha256(f"c{c}".encode()).digest()
            kv_p.write_bytes(blob)

            # Short or empty secret_key MUST fail closed (never silently downgrade to unkeyed!)
            self.assertEqual(seal_kv_file(kv_p, secret_key=b"")["status_code"], DKKV_ERR_INVALID_ARG)
            self.assertEqual(seal_kv_file(kv_p, secret_key=b"too-short")["status_code"], DKKV_ERR_INVALID_ARG)
            # NaN cvec_scale MUST fail closed
            self.assertEqual(seal_kv_file(kv_p, cvec_scale=float("nan"))["status_code"], DKKV_ERR_INVALID_ARG)
            # Explicit all-zero memory_epoch_fp MUST fail closed
            self.assertEqual(seal_kv_file(kv_p, memory_epoch_fp=b"\x00" * 16)["status_code"], DKKV_ERR_INVALID_ARG)

            st = MemoryStore(td_p / "mem.db")
            try:
                fid = st.add_semantic_fact("TLS uses port 7443.", source="test")
                ep1 = memory_epoch_fingerprint(st, secret_key=skey)
                seal = seal_kv_file(
                    kv_p,
                    chunk_size=chunk_sz,
                    slot_id=0,
                    model_id="gemma-4-31b",
                    memory_epoch_fp=ep1,
                    cvec_scale=1.8,
                    tenant_id="tenant-a",
                    secret_key=skey,
                )
                self.assertTrue(seal["ok"])
                self.assertEqual(seal["sidecar_bytes"], 192 + 6 * 16)
                self.assertTrue(seal["epoch_bound"])

                sc_p = sidecar_path_for(kv_p)
                orig_sc = sc_p.read_bytes()

                # Valid header & checks
                hdr = read_kv_header(sc_p, secret_key=skey)
                self.assertTrue(hdr["ok"] and hdr["keyed_mac"] and hdr["token_count"] == 6045)
                lazy = verify_kv_lazy(kv_p, expected_model_id="gemma-4-31b", expected_memory_epoch_fp=ep1, expected_cvec_scale=1.8, secret_key=skey, spot_chunks=2)
                full = verify_kv_full(kv_p, expected_model_id="gemma-4-31b", expected_memory_epoch_fp=ep1, expected_cvec_scale=1.8, secret_key=skey)
                self.assertTrue(lazy["ok"] and full["ok"])
                self.assertGreater(lazy["opinion"]["u"], full["opinion"]["u"])
                self.assertIn("verified_byte_fraction", lazy)

                # Wrong / missing shared key -> header_mac_tamper (and pre-MAC failure zeroes slot_fp!)
                bad_mac = verify_kv_lazy(kv_p, secret_key=b"wrong-key-32-bytes-0000000000000")
                self.assertEqual(bad_mac["status_code"], DKKV_ERR_HEADER_MAC)
                self.assertEqual(bytes.fromhex(bad_mac["frame_hex"])[32:48], b"\x00" * 16)

                # Model, cvec_scale, stale age, and explicit zero epoch rejects
                self.assertEqual(verify_kv_lazy(kv_p, expected_model_id="other", secret_key=skey)["status_code"], DKKV_ERR_MODEL_MISMATCH)
                self.assertEqual(verify_kv_lazy(kv_p, expected_cvec_scale=0.0, secret_key=skey)["status_code"], DKKV_ERR_CVEC_MISMATCH)
                self.assertEqual(verify_kv_lazy(kv_p, expected_memory_epoch_fp=b"\x00" * 16, secret_key=skey)["status_code"], DKKV_ERR_INVALID_ARG)
                future_ms = hdr["created_ms"] + 60_000
                self.assertEqual(verify_kv_lazy(kv_p, max_age_s=10.0, now_ms=future_ms, secret_key=skey)["status_code"], DKKV_ERR_STALE_SEAL)

                # Bad magic, truncated sidecar, tampered leaf table (merkle_root_tamper)
                sc_p.write_bytes(b"XXXX" + orig_sc[4:])
                self.assertEqual(verify_kv_lazy(kv_p, secret_key=skey)["status_code"], DKKV_ERR_BAD_MAGIC)
                sc_p.write_bytes(orig_sc[:100])
                self.assertEqual(verify_kv_lazy(kv_p, secret_key=skey)["status_code"], DKKV_ERR_TRUNCATED)
                bad_leaf_sc = bytearray(orig_sc)
                bad_leaf_sc[192] ^= 0xFF
                sc_p.write_bytes(bad_leaf_sc)
                self.assertEqual(verify_kv_lazy(kv_p, secret_key=skey)["status_code"], DKKV_ERR_MERKLE_ROOT)
                sc_p.write_bytes(orig_sc)

                # Size mismatch & 4 KiB qsgg header_fp tamper
                kv_p.write_bytes(blob + b"\x00")
                self.assertEqual(verify_kv_lazy(kv_p, secret_key=skey)["status_code"], DKKV_ERR_SIZE_MISMATCH)
                bad_head = bytearray(blob)
                bad_head[100] ^= 0x01
                kv_p.write_bytes(bad_head)
                self.assertEqual(verify_kv_lazy(kv_p, secret_key=skey)["status_code"], DKKV_ERR_HEADER_FP)
                kv_p.write_bytes(blob)

                # Supersede past row 512 (600+ rows!) MUST still advance epoch!
                last_id = fid
                for i in range(595):
                    last_id = st.add_semantic_fact(f"Fact row #{i}", source="bulk")
                ep_600 = memory_epoch_fingerprint(st, secret_key=skey)
                self.assertNotEqual(ep1, ep_600)
                st.supersede(target_id=last_id, correction="Fact row #594 superseded.", reason="audit")
                ep_600_after = memory_epoch_fingerprint(st, secret_key=skey)
                self.assertNotEqual(ep_600, ep_600_after)
                self.assertEqual(verify_kv_lazy(kv_p, expected_memory_epoch_fp=ep_600_after, secret_key=skey)["status_code"], DKKV_ERR_EPOCH_STALE)
            finally:
                st.close()

    def test_03_epoch_fingerprint_fails_closed_on_missing_tables(self):
        with tempfile.TemporaryDirectory() as td:
            conn = sqlite3.connect(str(Path(td) / "empty.db"))
            try:
                class _BadStore:
                    pass
                bs = _BadStore()
                bs.conn = conn
                with self.assertRaises(RuntimeError):
                    memory_epoch_fingerprint(bs)
            finally:
                conn.close()

    def test_04_save_sealed_slot_path_traversal_and_sync_default_restore(self):
        skey = b"slot-save-restore-key-32-bytes!!"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            kv_p = td_p / "slot0.bin"
            srv, port, calls = _make_mock_slot_server(save_target=kv_p)
            try:
                # Path traversal MUST be rejected before contacting llama-server
                trav = save_sealed_slot(f"http://127.0.0.1:{port}", td_p, "../escape.bin")
                self.assertFalse(trav["ok"])
                self.assertEqual(calls, [])

                # save_sealed_slot saves & seals cleanly
                sv = save_sealed_slot(
                    f"http://127.0.0.1:{port}", td_p, "slot0.bin",
                    chunk_size=128 * 1024, model_id="gemma-4-31b", secret_key=skey,
                )
                self.assertTrue(sv["ok"] and sv["seal"]["token_count"] == 2048)

                # Safe default (lazy_overlap=False) restores valid file cleanly
                ok_r = restore_sealed_slot(
                    f"http://127.0.0.1:{port}", td_p, "slot0.bin",
                    expected_model_id="gemma-4-31b", secret_key=skey,
                )
                self.assertTrue(ok_r["ok"] and ok_r["verified"] and not ok_r["lazy_overlap"])

                # Flip 1 interior bit -> safe default blocks BEFORE touching VRAM!
                calls.clear()
                with kv_p.open("r+b") as fh:
                    fh.seek(2 * 128 * 1024 + 55)
                    b0 = fh.read(1)
                    fh.seek(2 * 128 * 1024 + 55)
                    fh.write(bytes([b0[0] ^ 0x01]))
                blk = restore_sealed_slot(
                    f"http://127.0.0.1:{port}", td_p, "slot0.bin",
                    expected_model_id="gemma-4-31b", secret_key=skey,
                )
                self.assertFalse(blk["ok"] or blk["verified"] or blk["vram_touched"])
                self.assertEqual(blk["phase"], "tier_b_sync_rejected")
                self.assertEqual(calls, [])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_05_overlap_fail_closed_on_unfinished_timeout_exception_and_erase_error(self):
        chunk_sz = 128 * 1024
        skey = b"overlap-fail-closed-key-32bytes!"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            kv_p = td_p / "slot0.bin"
            blob = bytearray(6 * chunk_sz)
            blob[0:12] = b"qsgg\x04\x00\x00\x00\x00\x08\x00\x00"
            kv_p.write_bytes(blob)
            seal_kv_file(kv_p, chunk_size=chunk_sz, model_id="gemma-4-31b", secret_key=skey)

            # Flip 1 bit in interior chunk 3 (outside spot_chunks=2)
            with kv_p.open("r+b") as fh:
                fh.seek(3 * chunk_sz + 99)
                fh.write(b"\xFF")

            # (A) wait_for_full_check=False MUST NOT return ok=True AND background thread MUST still erase!
            srv, port, calls = _make_mock_slot_server()
            try:
                res = restore_sealed_slot(
                    f"http://127.0.0.1:{port}", td_p, kv_p.name,
                    expected_model_id="gemma-4-31b", secret_key=skey,
                    spot_chunks=2, lazy_overlap=True, wait_for_full_check=False, auto_evict_on_tamper=True,
                )
                self.assertFalse(res["ok"])
                self.assertFalse(res["verified"])
                # Give background thread a brief moment to complete erase
                for _ in range(40):
                    if any("action=erase" in c for c in calls):
                        break
                    time.sleep(0.025)
                self.assertTrue(any("action=erase" in c for c in calls))
            finally:
                srv.shutdown()
                srv.server_close()

            # (B) Tier B exception MUST fail closed (never ok=True!)
            srv2, port2, calls2 = _make_mock_slot_server()
            try:
                with mock.patch("deadkey.sealed_kv.verify_kv_full", side_effect=OSError("disk disappeared")):
                    res_exc = restore_sealed_slot(
                        f"http://127.0.0.1:{port2}", td_p, kv_p.name,
                        expected_model_id="gemma-4-31b", secret_key=skey,
                        spot_chunks=2, lazy_overlap=True, wait_for_full_check=True,
                    )
                self.assertFalse(res_exc["ok"])
                self.assertFalse(res_exc["verified"])
                self.assertTrue(res_exc["evicted"])
                self.assertTrue(any("action=erase" in c for c in calls2))
            finally:
                srv2.shutdown()
                srv2.server_close()

            # (C) Erase HTTP 500 failure MUST report evicted=False cleanly without raising
            srv3, port3, _calls3 = _make_mock_slot_server(fail_erase=True)
            try:
                res_er = restore_sealed_slot(
                    f"http://127.0.0.1:{port3}", td_p, kv_p.name,
                    expected_model_id="gemma-4-31b", secret_key=skey,
                    spot_chunks=2, lazy_overlap=True, wait_for_full_check=True,
                )
                self.assertFalse(res_er["ok"])
                self.assertFalse(res_er["evicted"])
                self.assertFalse(res_er["eviction"]["ok"])
            finally:
                srv3.shutdown()
                srv3.server_close()

    def test_06_cli_main_end_to_end_with_store_db_and_secret_key(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            kv_p = td_p / "cli_slot.bin"
            kv_p.write_bytes(b"qsgg\x04\x00\x00\x00\x20\x00\x00\x00" + b"\x00" * 16384)
            db_p = td_p / "cli_mem.db"
            st = MemoryStore(db_p)
            fid = st.add_semantic_fact("CLI epoch fact v1.", source="cli")
            st.close()

            env_name = "DEADKEY_TEST_CLI_KEY"
            os.environ[env_name] = "cli-shared-secret-key-32-bytes!!"
            try:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = sealed_kv_cli_main([
                        "seal", str(kv_p), "--model-id", "gemma-4-31b",
                        "--store-db", str(db_p), "--secret-key-env", env_name,
                    ])
                self.assertEqual(rc, 0)
                self.assertTrue(json.loads(buf.getvalue())["epoch_bound"])

                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = sealed_kv_cli_main([
                        "verify-full", str(kv_p), "--model-id", "gemma-4-31b",
                        "--store-db", str(db_p), "--max-age-s", "3600", "--secret-key-env", env_name,
                    ])
                self.assertEqual(rc2, 0)

                # Mutate DB -> CLI verify-full MUST exit 1 with memory_epoch_stale!
                st2 = MemoryStore(db_p)
                st2.supersede(target_id=fid, correction="CLI epoch fact v2.", reason="cli")
                st2.close()
                buf3 = io.StringIO()
                with redirect_stdout(buf3):
                    rc3 = sealed_kv_cli_main([
                        "verify-full", str(kv_p), "--model-id", "gemma-4-31b",
                        "--store-db", str(db_p), "--secret-key-env", env_name,
                    ])
                self.assertEqual(rc3, 1)
                self.assertEqual(json.loads(buf3.getvalue())["status"], "memory_epoch_stale")

                # Nonexistent --store-db MUST fail closed without silently creating an empty DB!
                missing_db = td_p / "does_not_exist.db"
                buf4 = io.StringIO()
                with redirect_stdout(buf4):
                    rc4 = sealed_kv_cli_main(["seal", str(kv_p), "--store-db", str(missing_db)])
                self.assertEqual(rc4, 1)
                self.assertFalse(missing_db.exists())
            finally:
                os.environ.pop(env_name, None)

    def test_07_experimental_quorum_hardened_dedup_root_divergence_and_auth_witness(self):
        # 1. Anti-inflation ordering
        op = EpistemicOpinion(belief=0.75, disbelief=0.0, uncertainty=0.25, base_rate=0.5)
        self.assertAlmostEqual(averaging_fuse(op, op).uncertainty, 0.25, places=6)
        self.assertLess(cumulative_fuse(op, op).uncertainty, correlated_fuse(op, op, rho=0.35).uncertainty)

        # 2. Null slot_fp rejected; per-peer monotonic guard blocks replay + equal-ts nudge
        sfp = slot_fingerprint("demo", "quorum", "slot0", "turn")
        with self.assertRaises(ValueError):
            QuorumSession(slot_fp=b"\x00" * 16)
        sess = QuorumSession(slot_fp=sfp, rho=0.35)
        f1 = build_frame_v2(op, slot_fp=sfp, merkle_root=blake2s_128(b"r1"), has_receipt=True, timestamp_ms=1000)
        self.assertTrue(sess.ingest(f1, peer_id="node-a")["accepted"])
        # Exact replay dropped
        self.assertEqual(sess.ingest(f1, peer_id="node-a")["reason"], "duplicate_replay_dropped")
        # Same-peer older/equal ts dropped
        f_old = build_frame_v2(op, slot_fp=sfp, merkle_root=blake2s_128(b"r2"), has_receipt=True, timestamp_ms=1000)
        self.assertEqual(sess.ingest(f_old, peer_id="node-a")["reason"], "non_monotonic_peer_replay")

        # 3. Divergent locked Merkle roots MUST flag CONFLICT (never synthesize fake locked parent root!)
        f_div = build_frame_v2(op, slot_fp=sfp, merkle_root=blake2s_128(b"other-root"), has_receipt=True, timestamp_ms=1001)
        fused, diag = fuse_quorum_frames(f1, f_div, rho=0.35)
        self.assertTrue(diag["root_diverged"])
        self.assertTrue(diag["conflict_escalated"])
        self.assertEqual(fused.merkle_root, f1.merkle_root)
        self.assertFalse(bool(fused.flags & FLAG_MERKLE_LOCKED))
        self.assertTrue(bool(fused.flags & FLAG_QUORUM))

        # 4. Authenticated persistent QuorumWitnessLedger
        wkey = b"witness-shared-secret-key-32byte"
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "witness.jsonl"
            wl = QuorumWitnessLedger(secret_key=wkey, ledger_path=lp)
            f_pin = build_frame_v2(
                EpistemicOpinion(belief=0.96, disbelief=0.0, uncertainty=0.04, base_rate=0.5),
                slot_fp=sfp, merkle_root=blake2s_128(b"good-root"), timestamp_ms=2000,
            )
            # Unauthenticated pin MUST be rejected!
            self.assertFalse(wl.pin_frame(f_pin)["ok"])
            # Valid MAC pin succeeds
            mac = compute_witness_pin_mac(f_pin, wkey)
            self.assertTrue(wl.pin_frame(f_pin, pin_mac=mac)["ok"])
            # Same-ms conflicting root MUST be rejected even with MAC
            f_same_ms = build_frame_v2(f_pin.opinion, slot_fp=sfp, merkle_root=blake2s_128(b"evil"), timestamp_ms=2000)
            self.assertEqual(
                wl.pin_frame(f_same_ms, pin_mac=compute_witness_pin_mac(f_same_ms, wkey))["reason"],
                "same_timestamp_conflict_rejected",
            )
            # Reload from disk after simulated restart -> pin persists!
            wl2 = QuorumWitnessLedger(secret_key=wkey, ledger_path=lp)
            ok_v, fv_ok, _ = wl2.verify_frame(f_pin)
            self.assertTrue(ok_v and bool(fv_ok.flags & FLAG_MERKLE_LOCKED))
            f_bad = build_frame_v2(f_pin.opinion, slot_fp=sfp, merkle_root=blake2s_128(b"forged"), timestamp_ms=3000)
            ok_f, fv_bad, _ = wl2.verify_frame(f_bad)
            self.assertFalse(ok_f)
            self.assertTrue(bool(fv_bad.flags & FLAG_CONFLICT))


if __name__ == "__main__":
    unittest.main()
