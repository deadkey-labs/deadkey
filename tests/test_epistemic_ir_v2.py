"""Unit tests for DK-v2 64-byte binary wire, Merkle Provenance Lattice, Conformal Calibration & u->CVEC steering."""
from __future__ import annotations

import random
import time
import unittest

from deadkey.epistemic_algebra import EpistemicOpinion
from deadkey.epistemic_ir_v2 import (
    DK_V2_SIZE,
    ConformalEpistemicCalibrator,
    EpistemicFrameV2,
    ProvenanceLattice,
    build_frame_v2,
    decay_frame_v2,
    fuse_frames_v2,
    slot_fingerprint,
    uncertainty_to_cvec_scale,
    uncertainty_to_sampling_params,
)


class TestEpistemicIRv2(unittest.TestCase):
    def test_64_byte_cache_line_wire_and_throughput(self) -> None:
        sfp = slot_fingerprint("cluster", "gpu_node", "node-0", "vram_free_mib")
        lat = ProvenanceLattice()
        i0, d0 = lat.add_leaf("nvidia_smi", b"used=24000,total=32607")
        i1, d1 = lat.add_leaf("port_probe", b"port=11455,status=ok")
        root = lat.root()
        self.assertTrue(ProvenanceLattice.verify_proof(d0, lat.proof(i0), root))
        self.assertTrue(ProvenanceLattice.verify_proof(d1, lat.proof(i1), root))
        # Tamper 1 byte -> proof MUST fail!
        tampered = bytes([d0[0] ^ 0xFF]) + d0[1:]
        self.assertFalse(ProvenanceLattice.verify_proof(tampered, lat.proof(i0), root))

        op = EpistemicOpinion.from_evidence(positive=8.0, negative=0.0, receipt_hash=root[:6].hex())
        frame = build_frame_v2(op, slot_fp=sfp, merkle_root=root, conformal_tau=0.42, conformal_active=True, has_receipt=True)
        raw = frame.pack()
        self.assertEqual(len(raw), 64)
        self.assertEqual(len(raw), DK_V2_SIZE)

        unpacked = EpistemicFrameV2.unpack(raw)
        self.assertAlmostEqual(unpacked.opinion.belief, op.belief, places=5)
        self.assertAlmostEqual(unpacked.conformal_tau, 0.42, places=4)
        self.assertEqual(unpacked.slot_fp, sfp)
        self.assertEqual(unpacked.merkle_root, root)
        self.assertEqual(unpacked.decision(), "COMMIT")

        # Pure binary throughput benchmark: 10,000 pack+unpack ops
        t0 = time.perf_counter()
        for _ in range(10000):
            EpistemicFrameV2.unpack(frame.pack())
        dt = time.perf_counter() - t0
        self.assertLess(dt, 2.0, f"64B wire too slow: {dt:.3f}s for 10k roundtrips")

    def test_binary_fusion_conflict_and_temporal_decay(self) -> None:
        sfp = slot_fingerprint("prod", "service", "auth", "signing_alg")
        f1 = build_frame_v2(EpistemicOpinion.from_evidence(positive=8.0, negative=0.0), slot_fp=sfp)
        f2 = build_frame_v2(EpistemicOpinion.from_evidence(positive=8.0, negative=0.0), slot_fp=sfp)
        fused = fuse_frames_v2(f1, f2)
        self.assertLess(fused.opinion.uncertainty, f1.opinion.uncertainty)
        self.assertEqual(fused.decision(), "COMMIT")

        f_contra = build_frame_v2(EpistemicOpinion.from_evidence(positive=0.0, negative=10.0), slot_fp=sfp)
        conflicted = fuse_frames_v2(f1, f_contra)
        self.assertEqual(conflicted.decision(), "CONFLICT_ESCALATE")

        decayed = decay_frame_v2(fused, elapsed_seconds=1800.0, half_life_seconds=300.0)
        self.assertGreater(decayed.opinion.uncertainty, 0.90)
        self.assertGreater(decayed.steering_scale, 1.5)

    def test_conformal_calibrator_guarantees_false_commit_bound(self) -> None:
        rng = random.Random(42)
        calib = []
        # 200 errors (low/noisy belief) + 200 truthful (high belief)
        for _ in range(200):
            pos = rng.uniform(0.0, 3.0)
            neg = rng.uniform(0.5, 4.0)
            calib.append((EpistemicOpinion.from_evidence(positive=pos, negative=neg), False))
        for _ in range(200):
            pos = rng.uniform(6.0, 14.0)
            neg = rng.uniform(0.0, 0.3)
            calib.append((EpistemicOpinion.from_evidence(positive=pos, negative=neg), True))

        cal = ConformalEpistemicCalibrator(alpha=0.05)
        res = cal.fit(calib)
        self.assertLessEqual(res.empirical_false_commit_rate, 0.05)
        self.assertGreater(res.empirical_true_commit_rate, 0.95)

        # Out-of-sample exchangeable test set (N=400 errors): empirical FCR should hold near <= 0.05!
        test_false_commits = 0
        for _ in range(400):
            op = EpistemicOpinion.from_evidence(positive=rng.uniform(0.0, 3.0), negative=rng.uniform(0.5, 4.0))
            dec, _ = cal.gate(op)
            if dec == "COMMIT":
                test_false_commits += 1
        self.assertLessEqual(test_false_commits / 400.0, 0.085)

    def test_continuous_uncertainty_to_steering_law(self) -> None:
        # Receipted grounded turn (u <= 0.25) -> ZERO steering (eliminates over-refusal cliff!)
        self.assertEqual(uncertainty_to_cvec_scale(0.05), 0.0)
        self.assertEqual(uncertainty_to_cvec_scale(0.25), 0.0)
        # Uncertain turn -> smooth monotonic ramp up to s_max
        s_mid = uncertainty_to_cvec_scale(0.625, u_threshold=0.25, s_max=2.4)
        s_hi = uncertainty_to_cvec_scale(1.0, u_threshold=0.25, s_max=2.4)
        self.assertAlmostEqual(s_mid, 1.2, places=3)
        self.assertAlmostEqual(s_hi, 2.4, places=3)

        sp_lo = uncertainty_to_sampling_params(0.10, u_threshold=0.25, s_max=2.4, base_temperature=0.7)
        sp_hi = uncertainty_to_sampling_params(1.0, u_threshold=0.25, s_max=2.4, base_temperature=0.7)
        self.assertEqual(sp_lo["control_vector_scale"], 0.0)
        self.assertAlmostEqual(sp_lo["temperature"], 0.7, places=4)
        self.assertAlmostEqual(sp_hi["control_vector_scale"], 2.4, places=3)
        self.assertAlmostEqual(sp_hi["temperature"], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
