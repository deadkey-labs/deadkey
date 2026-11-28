import time
import unittest

from deadkey.epistemic_algebra import (
    EpistemicOpinion,
    conflict_score,
    cumulative_fuse,
    evaluate_commit,
    fuse_many,
    temporal_decay,
    trust_discount,
)


class TestEpistemicAlgebra(unittest.TestCase):
    def test_vacuous_abstains_instead_of_boolean_guess(self):
        vac = EpistemicOpinion.vacuous()
        self.assertAlmostEqual(vac.uncertainty, 1.0)
        self.assertAlmostEqual(vac.projected_probability, 0.5)
        res = evaluate_commit([vac])
        self.assertEqual(res.decision, "ABSTAIN_UNCERTAIN")

    def test_cumulative_fusion_reduces_uncertainty(self):
        o1 = EpistemicOpinion.from_evidence(positive=3, negative=0, receipt_hash="a1b2c3d4")
        o2 = EpistemicOpinion.from_evidence(positive=4, negative=0, receipt_hash="e5f60718")
        fused = cumulative_fuse(o1, o2)
        self.assertLess(fused.uncertainty, o1.uncertainty)
        self.assertLess(fused.uncertainty, o2.uncertainty)
        self.assertGreater(fused.belief, o1.belief)
        self.assertAlmostEqual(fused.belief + fused.disbelief + fused.uncertainty, 1.0, places=9)
        res = evaluate_commit([o1, o2])
        self.assertEqual(res.decision, "COMMIT")

    def test_contradiction_triggers_conflict_escalate(self):
        stale = EpistemicOpinion.dogmatic_true(receipt_hash="11111111")
        refuted = EpistemicOpinion.dogmatic_false(receipt_hash="22222222")
        c = conflict_score(stale, refuted)
        self.assertAlmostEqual(c, 1.0)
        res = evaluate_commit([stale, refuted])
        self.assertEqual(res.decision, "CONFLICT_ESCALATE")

    def test_temporal_decay_returns_mass_to_uncertainty(self):
        fresh = EpistemicOpinion.dogmatic_true(receipt_hash="abcdef01")
        aged = temporal_decay(fresh, elapsed_seconds=3600, half_life_seconds=3600)
        self.assertAlmostEqual(aged.belief, 0.5, places=6)
        self.assertAlmostEqual(aged.uncertainty, 0.5, places=6)
        self.assertEqual(evaluate_commit([aged]).decision, "ABSTAIN_UNCERTAIN")

    def test_trust_discount_attenuates_unreliable_llm_claim(self):
        untrusted_cot = EpistemicOpinion(0.20, 0.10, 0.70)
        confident_claim = EpistemicOpinion.dogmatic_true()
        discounted = trust_discount(untrusted_cot, confident_claim)
        self.assertAlmostEqual(discounted.belief, 0.20, places=6)
        self.assertAlmostEqual(discounted.uncertainty, 0.80, places=6)
        self.assertEqual(evaluate_commit([discounted]).decision, "ABSTAIN_UNCERTAIN")

        os_receipt_source = EpistemicOpinion.dogmatic_true()
        locked = trust_discount(os_receipt_source, confident_claim)
        self.assertEqual(evaluate_commit([locked]).decision, "COMMIT")

    def test_binary_wire_28_byte_roundtrip_and_speed(self):
        orig = EpistemicOpinion(0.82, 0.05, 0.13, base_rate=0.5, receipt_hash="deadbeef12345678", timestamp_ms=1795820000000)
        t0 = time.perf_counter()
        for _ in range(1000):
            frame = orig.pack_wire(flags=0x03)
            decoded, flags = EpistemicOpinion.unpack_wire(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(frame), 28)
        self.assertEqual(flags, 0x03)
        self.assertAlmostEqual(decoded.belief, orig.belief, places=4)
        self.assertAlmostEqual(decoded.disbelief, orig.disbelief, places=4)
        self.assertAlmostEqual(decoded.uncertainty, orig.uncertainty, places=4)
        self.assertEqual(decoded.receipt_hash, "deadbeef12345678")
        self.assertEqual(decoded.timestamp_ms, 1795820000000)
        # 1,000 pack+unpack cycles should finish well under 50 ms
        self.assertLess(dt_ms, 50.0)


if __name__ == "__main__":
    unittest.main()
