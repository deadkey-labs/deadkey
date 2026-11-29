"""Unit tests for Deadkey 0-VRAM Bitwise Hyperdimensional Computing (HDC) Fuzzy Index."""
from __future__ import annotations

import unittest

from deadkey.hdc_index import (
    HDC_BYTES,
    BitwiseHDCIndex,
    benchmark_hdc_speed,
    bytes_to_hv,
    encode_text_hv,
    hamming_similarity,
    hv_to_bytes,
)


class TestBitwiseHDCIndex(unittest.TestCase):
    def test_4096_bit_roundtrip_and_fuzzy_morphology_rescue(self) -> None:
        hv = encode_text_hv("payments webhook signing_alg Ed25519")
        buf = hv_to_bytes(hv)
        self.assertEqual(len(buf), HDC_BYTES)
        self.assertEqual(bytes_to_hv(buf), hv)

        idx = BitwiseHDCIndex()
        idx.add("c1", "payments/webhook.signing_alg Ed25519")
        idx.add("c2", "deadkey/epistemic_ir_v2.py::uncertainty_to_cvec_scale continuous steering")
        idx.add("c3", "billing/invoice.compute_fee currency USD")
        idx.add("c4", "storage/sqlite_wal.journal_mode WAL")

        # Typo + morphological variant that exact FTS5 would miss!
        hits_typo = idx.search("uncerainty_to_cvec steerng", k=2)
        self.assertTrue(hits_typo)
        self.assertEqual(hits_typo[0]["id"], "c2")
        self.assertGreater(hits_typo[0]["hdc_sim"], 0.15)

        # Paraphrased stem ("signature" -> "signing_alg")
        hits_morph = idx.search("webhook signature alg", k=2)
        self.assertTrue(hits_morph)
        self.assertEqual(hits_morph[0]["id"], "c1")

        # Unrelated docs remain near-orthogonal (~0.0 similarity)
        s_rel = hamming_similarity(encode_text_hv("webhook signature"), encode_text_hv("payments webhook signing_alg"))
        s_unrel = hamming_similarity(encode_text_hv("webhook signature"), encode_text_hv("kubernetes gpu temperature"))
        self.assertGreater(s_rel, s_unrel + 0.15)

    def test_rrf_fusion_and_speed(self) -> None:
        fused = BitwiseHDCIndex.fuse_rrf(
            fts_hits=[{"id": "a", "text": "exact match"}],
            hdc_hits=[{"id": "b", "hdc_sim": 0.42, "text": "fuzzy rescue"}, {"id": "a", "hdc_sim": 0.35, "text": "exact match"}],
            k=2,
        )
        self.assertEqual(fused[0]["id"], "a")
        self.assertEqual(fused[0]["match_source"], "fts5+hdc")
        self.assertEqual(fused[1]["id"], "b")
        self.assertEqual(fused[1]["match_source"], "hdc_fuzzy")

        rep = benchmark_hdc_speed(n_docs=200)
        self.assertEqual(rep["top_hit_id"], "target")
        self.assertLess(rep["query_ms"], 50.0)


if __name__ == "__main__":
    unittest.main()
