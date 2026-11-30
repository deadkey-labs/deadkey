"""Unit tests verifying optional Rust `_deadkey_core` fast-path & bit-exact pure-Python fallback parity."""
from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from deadkey import (
    BitwiseHDCIndex,
    EpistemicOpinion,
    ProvenanceLattice,
    build_frame_v2,
    fuse_frames_batch_v2,
    native_available,
    native_backend_info,
    seal_kv_file,
    slot_fingerprint,
    verify_kv_full,
    verify_kv_lazy,
)
from deadkey.sealed_kv import (
    DKKV_ERR_CHUNK_TAMPER,
    DKKV_ERR_EPOCH_STALE,
    DKKV_ERR_HEADER_MAC,
    sidecar_path_for,
)


class TestNativeFastpathAndFallback(unittest.TestCase):
    def test_01_backend_info_and_pure_python_override(self) -> None:
        info = native_backend_info()
        self.assertIn(info["backend"], ("rust_pyo3", "pure_python"))
        self.assertEqual(bool(info["available"]), native_available())

        with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
            self.assertFalse(native_available())
            p_info = native_backend_info()
            self.assertEqual(p_info["backend"], "pure_python")
            self.assertTrue(p_info["forced_pure_python"])

    def test_02_merkle_and_batch_fusion_parity(self) -> None:
        lat = ProvenanceLattice()
        for i in range(33):
            lat.add_leaf("receipt", f"item-{i}".encode("utf-8"))
        with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
            root_py = lat.root()
        root_active = lat.root()
        self.assertEqual(root_active, root_py)

        sfp = slot_fingerprint("parity", "node", "gpu-0", "status")
        left_chunks: list[bytes] = []
        right_chunks: list[bytes] = []
        for i in range(64):
            f_l = build_frame_v2(
                EpistemicOpinion.from_evidence(positive=6.0 + (i % 4), negative=0.0),
                slot_fp=sfp,
                merkle_root=hashlib.blake2s(f"L{i}".encode(), digest_size=16).digest(),
                timestamp_ms=1700000000000 + i,
            )
            f_r = build_frame_v2(
                EpistemicOpinion.from_evidence(
                    positive=0.0 if (i % 7 == 0) else 5.0,
                    negative=9.0 if (i % 7 == 0) else 0.0,
                ),
                slot_fp=sfp,
                merkle_root=hashlib.blake2s(f"R{i}".encode(), digest_size=16).digest(),
                timestamp_ms=1700000001000 + i,
            )
            left_chunks.append(f_l.pack())
            right_chunks.append(f_r.pack())
        lbuf = b"".join(left_chunks)
        rbuf = b"".join(right_chunks)

        with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
            out_py = fuse_frames_batch_v2(lbuf, rbuf)
        out_active = fuse_frames_batch_v2(lbuf, rbuf)
        self.assertEqual(len(out_py), 64 * 64)
        self.assertEqual(len(out_active), 64 * 64)
        # Verify exact binary slot_fp, merkle_root, flags, and timestamp parity on every frame
        for i in range(64):
            s = i * 64
            self.assertEqual(out_active[s : s + 4], out_py[s : s + 4])  # magic
            self.assertEqual(out_active[s + 20 : s + 30], out_py[s + 20 : s + 30])  # ts + flags
            self.assertEqual(out_active[s + 32 : s + 64], out_py[s + 32 : s + 64])  # slot_fp + merkle

    def test_03_hdc_crosstalk_parity(self) -> None:
        idx = BitwiseHDCIndex()
        for i in range(60):
            idx.add(f"d{i}", f"service_{i} metrics_exporter latency_ms_p99 shard_{i % 5}")
        idx.add("target", "deadkey/sealed_kv.py verify_kv_lazy merkle_root_tamper epoch_bound")

        with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
            res_py = idx.search_with_crosstalk("sealed_kv merkel_root epch", k=3)
        res_active = idx.search_with_crosstalk("sealed_kv merkel_root epch", k=3)

        self.assertEqual(res_py["backend"], "pure_python")
        self.assertEqual(res_active["hits"][0]["id"], "target")
        self.assertEqual(res_active["hits"], res_py["hits"])
        self.assertAlmostEqual(res_active["crosstalk_uncertainty"], res_py["crosstalk_uncertainty"], places=4)
        self.assertAlmostEqual(res_active["noise_rms"], res_py["noise_rms"], places=4)

    def test_04_sealed_kv_cross_backend_interop_and_parity(self) -> None:
        skey = b"cross-backend-interop-key-32byte"
        ep1 = hashlib.blake2s(b"epoch-1", digest_size=16).digest()
        ep2 = hashlib.blake2s(b"epoch-2", digest_size=16).digest()
        chunk_sz = 64 * 1024

        with tempfile.TemporaryDirectory() as td:
            kv_p = Path(td) / "slot0.bin"
            blob = bytearray(5 * chunk_sz + 137)
            blob[0:12] = b"qsgg\x04\x00\x00\x00\x00\x10\x00\x00"  # 4,096 tokens
            for i in range(5):
                blob[i * chunk_sz + 32 : i * chunk_sz + 64] = hashlib.sha256(f"blk-{i}".encode()).digest()
            kv_p.write_bytes(blob)

            # 1. Seal with pure Python -> verify with active backend (Rust if installed)
            with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
                s_py = seal_kv_file(
                    kv_p,
                    chunk_size=chunk_sz,
                    model_id="gemma-4-31b",
                    memory_epoch_fp=ep1,
                    cvec_scale=1.5,
                    secret_key=skey,
                )
            self.assertTrue(s_py["ok"] and s_py["backend"] == "pure_python")
            self.assertEqual(s_py["token_count"], 4096)

            v_lazy = verify_kv_lazy(
                kv_p,
                expected_model_id="gemma-4-31b",
                expected_memory_epoch_fp=ep1,
                expected_cvec_scale=1.5,
                secret_key=skey,
                spot_chunks=2,
            )
            v_full = verify_kv_full(
                kv_p,
                expected_model_id="gemma-4-31b",
                expected_memory_epoch_fp=ep1,
                expected_cvec_scale=1.5,
                secret_key=skey,
            )
            self.assertTrue(v_lazy["ok"] and v_full["ok"])
            self.assertEqual(v_full["merkle_root_hex"], s_py["merkle_root_hex"])
            self.assertGreater(v_lazy["opinion"]["u"], v_full["opinion"]["u"])

            # 2. Seal with active backend -> verify with forced pure Python!
            sidecar_path_for(kv_p).unlink()
            s_active = seal_kv_file(
                kv_p,
                chunk_size=chunk_sz,
                model_id="gemma-4-31b",
                memory_epoch_fp=ep1,
                cvec_scale=1.5,
                secret_key=skey,
            )
            self.assertTrue(s_active["ok"])
            self.assertEqual(s_active["merkle_root_hex"], s_py["merkle_root_hex"])
            if native_available():
                self.assertEqual(s_active["backend"], "rust_pyo3")

            with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
                v_py = verify_kv_full(
                    kv_p,
                    expected_model_id="gemma-4-31b",
                    expected_memory_epoch_fp=ep1,
                    expected_cvec_scale=1.5,
                    secret_key=skey,
                )
            self.assertTrue(v_py["ok"] and v_py["backend"] == "pure_python")

            # 3. Fail-closed checks match across backends
            self.assertEqual(
                verify_kv_lazy(kv_p, secret_key=b"wrong-key-32-bytes-0000000000000")["status_code"],
                DKKV_ERR_HEADER_MAC,
            )
            self.assertEqual(
                verify_kv_lazy(kv_p, expected_memory_epoch_fp=ep2, secret_key=skey)["status_code"],
                DKKV_ERR_EPOCH_STALE,
            )
            # 1-bit interior tamper -> caught
            with kv_p.open("r+b") as fh:
                fh.seek(2 * chunk_sz + 77)
                b0 = fh.read(1)
                fh.seek(2 * chunk_sz + 77)
                fh.write(bytes([b0[0] ^ 0x01]))
            tam = verify_kv_full(kv_p, expected_memory_epoch_fp=ep1, secret_key=skey)
            self.assertEqual(tam["status_code"], DKKV_ERR_CHUNK_TAMPER)
            self.assertEqual(tam["first_bad_chunk"], 2)


if __name__ == "__main__":
    unittest.main()
