"""Public unit tests for Deadkey v2.5.0 primitives: Tier-1 DKSLOT Fast-Weight Banks, StrongBox ES256 DSSE & Revocation-Aware .dkkv."""
from __future__ import annotations

import base64
import secrets
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - zero-dep CI runner without numpy
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

from deadkey.commit_ledger import Ed25519Keypair
from deadkey.dkslot_fwb import DkSlotFastWeightBank, ShardedDkSlotBank, SurpriseVerdict
from deadkey.dsse_envelope import dsse_pae, sign_dsse
from deadkey.revocation_dkkv import (
    FactDependency,
    KvCompatContract,
    create_revocation_aware_dkkv,
    verify_and_restore_dkkv,
)
from deadkey.strongbox_dsse import verify_dsse_dual


class _StdlibSlotBankStub:
    """Zero-dependency fallback slot bank for bare-Python CI runners without numpy."""

    def __init__(self) -> None:
        self._slots: dict[tuple[str, str], str] = {}

    def write_slot(self, subject: str, predicate: str, value: str) -> None:
        self._slots[(subject.strip().lower(), predicate.strip().lower())] = value.strip().lower()

    def unlearn_slot(self, subject: str, predicate: str) -> bool:
        return self._slots.pop((subject.strip().lower(), predicate.strip().lower()), None) is not None

    def check_surprise(self, subject: str, predicate: str, value: str) -> SurpriseVerdict:
        k = (subject.strip().lower(), predicate.strip().lower())
        if k not in self._slots:
            return SurpriseVerdict(f"DKSLOT:{k[0]}|{k[1]}", "UNKNOWN_OOD", 0.0, 0.0, 1.0, 0.01)
        if self._slots[k] == value.strip().lower():
            return SurpriseVerdict(f"DKSLOT:{k[0]}|{k[1]}", "MATCH", 1.0, 1.0, 0.0, 0.01)
        return SurpriseVerdict(f"DKSLOT:{k[0]}|{k[1]}", "CONTRADICTION", 0.0, 1.0, 1.0, 0.01)


class TestV250Primitives(unittest.TestCase):
    @unittest.skipUnless(_HAS_NUMPY, "numpy optional extra required for DkSlotFastWeightBank")
    def test_dkslot_fast_weight_bank_and_exact_schur_unlearning(self) -> None:
        bank = DkSlotFastWeightBank(dim=512)
        rows = [(f"svc_{i}", "port", f"p_{7000 + i}_mtls") for i in range(64)]
        meta = bank.write_slots_batch(rows)
        self.assertEqual(meta["count"], 64)
        self.assertEqual(bank.check_surprise("svc_12", "port", "p_7012_mtls").status, "MATCH")
        self.assertEqual(bank.check_surprise("svc_12", "port", "p_9999_bad").status, "CONTRADICTION")
        self.assertEqual(bank.check_surprise("absent_svc", "port", "p_7012_mtls").status, "UNKNOWN_OOD")

        self.assertTrue(bank.unlearn_slot("svc_12", "port"))
        self.assertEqual(bank.check_surprise("svc_12", "port", "p_7012_mtls").status, "UNKNOWN_OOD")
        ref = DkSlotFastWeightBank(dim=512)
        ref.write_slots_batch([r for r in rows if r[0] != "svc_12"])
        rel_err = float(np.linalg.norm(bank._W64 - ref._W64) / max(np.linalg.norm(ref._W64), 1e-12))
        self.assertLess(rel_err, 1e-12)

    @unittest.skipUnless(_HAS_NUMPY, "numpy optional extra required for ShardedDkSlotBank")
    def test_sharded_dkslot_bank_scales_past_single_bank_cliff(self) -> None:
        sbank = ShardedDkSlotBank(num_shards=4, dim=512)
        rows = [(f"node_{i}", "cfg", f"val_{i}") for i in range(320)]
        meta = sbank.write_slots_batch(rows)
        self.assertEqual(meta["total_slots"], 320)
        self.assertEqual(sbank.check_surprise("node_200", "cfg", "val_200").status, "MATCH")
        self.assertEqual(sbank.check_surprise("node_200", "cfg", "val_wrong").status, "CONTRADICTION")
        self.assertEqual(sbank.check_surprise("unseen_node", "cfg", "val_200").status, "UNKNOWN_OOD")
        self.assertTrue(sbank.unlearn_slot("node_200", "cfg"))
        self.assertEqual(sbank.check_surprise("node_200", "cfg", "val_200").status, "UNKNOWN_OOD")

    @unittest.skipUnless(_HAS_NUMPY, "numpy optional extra required for ShardedDkSlotBank")
    def test_sharded_dkslot_entity_alias_resolver(self) -> None:
        sbank = ShardedDkSlotBank(num_shards=4, dim=512)
        sbank.write_slot("colossus", "engine", "b12909")
        sbank.register_alias("workstation_primary", "colossus")
        self.assertEqual(sbank.check_surprise("workstation_primary", "engine", "b12909").status, "MATCH")
        self.assertEqual(sbank.check_surprise("colossus-5090", "engine", "b12909").status, "MATCH")
        self.assertEqual(sbank.check_surprise("colossus-5090", "engine", "b99999").status, "CONTRADICTION")
        self.assertEqual(sbank.check_surprise("totally_unrelated_host", "engine", "b12909").status, "UNKNOWN_OOD")

    def test_strongbox_dual_quorum_ed25519_and_p256_openssl(self) -> None:
        kp = Ed25519Keypair.generate()
        stmt = {
            "_type": "https://in-toto.io/Statement/v1",
            "predicateType": "https://deadkey.dev/release/approval/v1",
            "predicate": {"version": "2.5.0", "decision": "APPROVE"},
        }
        env = sign_dsse(kp, stmt)
        res_ed = verify_dsse_dual(env, trusted_ed25519_pubkeys=[kp.public_key])
        self.assertTrue(res_ed["ok"])
        self.assertIn("Ed25519", res_ed["algorithms"])

        ossl = shutil.which("openssl") or (
            r"C:\Program Files\Git\usr\bin\openssl.exe"
            if Path(r"C:\Program Files\Git\usr\bin\openssl.exe").is_file()
            else None
        )
        if ossl is None:
            return

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            priv, pub, pae_f, sig_f = td_p / "k.pem", td_p / "p.pem", td_p / "pae.bin", td_p / "s.der"
            subprocess.run([ossl, "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(priv)], check=True)
            subprocess.run([ossl, "ec", "-in", str(priv), "-pubout", "-out", str(pub)], check=True, stderr=subprocess.DEVNULL)
            pub_pem = pub.read_text(encoding="utf-8")
            pae_bytes = dsse_pae(env["payloadType"], base64.b64decode(env["payload"]))
            pae_f.write_bytes(pae_bytes)
            subprocess.run([ossl, "dgst", "-sha256", "-sign", str(priv), "-out", str(sig_f), str(pae_f)], check=True)
            sig_der = sig_f.read_bytes()

            env_dual = dict(env)
            env_dual["signatures"] = list(env["signatures"]) + [
                {"keyid": "hardware-strongbox-p256", "sig": base64.b64encode(sig_der).decode("ascii")}
            ]
            res_dual = verify_dsse_dual(
                env_dual,
                trusted_ed25519_pubkeys=[kp.public_key],
                trusted_p256_pubkeys=[pub_pem],
            )
            self.assertTrue(res_dual["ok"])
            self.assertEqual(set(res_dual["algorithms"]), {"Ed25519", "ES256-P256"})

            bad_sig = bytearray(sig_der)
            bad_sig[-1] ^= 0x01
            env_bad = {
                "payloadType": env["payloadType"],
                "payload": env["payload"],
                "signatures": [{"keyid": "hardware-strongbox-p256", "sig": base64.b64encode(bytes(bad_sig)).decode("ascii")}],
            }
            self.assertFalse(verify_dsse_dual(env_bad, trusted_p256_pubkeys=[pub_pem])["ok"])

    def test_revocation_aware_dkkv_blocks_deleted_fact_resurrection(self) -> None:
        kp = Ed25519Keypair.generate()
        aead_key = secrets.token_bytes(32)
        bank = ShardedDkSlotBank(num_shards=4, dim=512) if _HAS_NUMPY else _StdlibSlotBankStub()
        bank.write_slot("node_a", "engine", "b12909")
        bank.write_slot("node_b", "status", "ok")

        compat = KvCompatContract(model_sha256="a" * 64, quant="Q4_K_M")
        deps = [FactDependency("node_a", "engine", "b12909")]
        blob = b"KV_TENSOR_DATA" * 4096
        snap = create_revocation_aware_dkkv(
            blob,
            compat=compat,
            contributing_facts=deps,
            ledger_epoch=7,
            signing_priv_seed=kp.seed,
            chunk_size=16384,
            aead_key=aead_key,
        )
        ok = verify_and_restore_dkkv(
            snap, expected_compat=compat, slot_bank=bank, trusted_ed25519_pubkeys=[kp.public_key], aead_key=aead_key
        )
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["verdict"], "REUSE_OK")
        self.assertEqual(ok["kv_payload"], blob)

        bank.unlearn_slot("node_b", "status")
        ok2 = verify_and_restore_dkkv(
            snap, expected_compat=compat, slot_bank=bank, trusted_ed25519_pubkeys=[kp.public_key], aead_key=aead_key
        )
        self.assertTrue(ok2["ok"])
        self.assertEqual(ok2["verdict"], "REUSE_OK")

        bank.unlearn_slot("node_a", "engine")
        rev = verify_and_restore_dkkv(
            snap, expected_compat=compat, slot_bank=bank, trusted_ed25519_pubkeys=[kp.public_key], aead_key=aead_key
        )
        self.assertFalse(rev["ok"])
        self.assertEqual(rev["verdict"], "REJECT_REVOKED_DEPENDENCY")


if __name__ == "__main__":
    unittest.main()
