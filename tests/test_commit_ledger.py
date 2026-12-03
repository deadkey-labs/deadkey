"""Unit tests for v2.3.0 RFC 8032 Ed25519 Signed Commit Ledger & `deadkey-audit` CLI."""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from deadkey import (
    CommitLedger,
    Ed25519Keypair,
    EpistemicOpinion,
    __version__,
    build_frame_v2,
    create_detached_receipt,
    ed25519_backend,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
    ed25519_verify_batch,
    native_available,
    slot_fingerprint,
    verify_detached_receipt,
)
from deadkey.commit_ledger import _L, main as audit_cli_main


# Official RFC 8032 Section 7.1 test vectors
RFC8032_VECTORS = [
    (
        "TEST 1 (empty)",
        bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),
        bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
        b"",
        bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        ),
    ),
    (
        "TEST 2 (0x72)",
        bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"),
        bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
        b"\x72",
        bytes.fromhex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        ),
    ),
    (
        "TEST 3 (0xaf82)",
        bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7"),
        bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
        b"\xaf\x82",
        bytes.fromhex(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        ),
    ),
    (
        "TEST SHA(abc)",
        bytes.fromhex("833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42"),
        bytes.fromhex("ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf"),
        bytes.fromhex(
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
            "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        ),
        bytes.fromhex(
            "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b589"
            "09351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704"
        ),
    ),
]


class TestEd25519CommitLedger(unittest.TestCase):
    def test_00_version_250(self) -> None:
        self.assertEqual(__version__, "2.5.0")

    def test_01_rfc8032_vectors_dual_backend_parity(self) -> None:
        for name, seed, expected_pk, msg, expected_sig in RFC8032_VECTORS:
            # Active backend (Rust if installed)
            pk_act = ed25519_public_key(seed)
            sig_act = ed25519_sign(seed, msg)
            self.assertEqual(pk_act, expected_pk, f"{name} active pk")
            self.assertEqual(sig_act, expected_sig, f"{name} active sig")
            self.assertTrue(ed25519_verify(expected_pk, msg, expected_sig), f"{name} active verify")
            self.assertFalse(ed25519_verify(expected_pk, msg + b"\x00", expected_sig))

            # Forced pure-Python stdlib backend
            with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
                self.assertEqual(ed25519_backend(), "pure_python")
                pk_py = ed25519_public_key(seed)
                sig_py = ed25519_sign(seed, msg)
                self.assertEqual(pk_py, expected_pk, f"{name} py pk")
                self.assertEqual(sig_py, expected_sig, f"{name} py sig")
                self.assertTrue(ed25519_verify(expected_pk, msg, expected_sig), f"{name} py verify")
                self.assertFalse(ed25519_verify(expected_pk, msg + b"\x00", expected_sig))

    def test_02_strict_malleability_and_small_order_rejection(self) -> None:
        _, seed, pk, msg, sig = RFC8032_VECTORS[0]
        # Construct malleable S' = S + L (still < 2^256)
        r_bytes = sig[:32]
        s_val = int.from_bytes(sig[32:], "little")
        malleable_sig = r_bytes + (s_val + _L).to_bytes(32, "little")
        # Small-order identity point (y=1, x=0) encoded as 0x01 || 0x00*31
        identity_pk = b"\x01" + b"\x00" * 31
        # Tampered 1-bit signature
        flipped_sig = bytes([sig[0] ^ 0x01]) + sig[1:]

        for forced in (False, True):
            env = {"DEADKEY_PURE_PYTHON": "1"} if forced else {}
            with mock.patch.dict(os.environ, env):
                self.assertFalse(ed25519_verify(pk, msg, malleable_sig))
                self.assertFalse(ed25519_verify(identity_pk, msg, sig))
                self.assertFalse(ed25519_verify(pk, msg, flipped_sig))
                self.assertFalse(ed25519_verify(b"short", msg, sig))
                batch = ed25519_verify_batch(
                    [
                        (pk, msg, sig),
                        (pk, msg, malleable_sig),
                        (identity_pk, msg, sig),
                        (pk, msg, flipped_sig),
                    ]
                )
                self.assertEqual(batch, [True, False, False, False])

    def test_03_hash_chained_ledger_cross_backend_and_tamper_detection(self) -> None:
        kp1 = Ed25519Keypair.from_seed(RFC8032_VECTORS[0][1])
        kp2 = Ed25519Keypair.from_seed(RFC8032_VECTORS[1][1])
        sfp = slot_fingerprint("ci", "sql", "migration_042", "apply")
        frame64 = build_frame_v2(
            EpistemicOpinion.from_evidence(positive=9.0, negative=0.0),
            slot_fp=sfp,
            merkle_root=hashlib.blake2s(b"sql-042", digest_size=16).digest(),
        ).pack()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sql_file = td_p / "042_add_ledger_idx.sql"
            sql_file.write_text("CREATE INDEX idx_audit ON commits(seq);\n", encoding="utf-8")
            tf_file = td_p / "plan.tfplan.json"
            tf_file.write_text('{"resource_changes": [{"action": "update"}]}\n', encoding="utf-8")
            ledger_p = td_p / "commit_ledger.jsonl"
            ledger = CommitLedger(ledger_p)

            # Mix pure-Python and active (Rust) signing + key rotation
            with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
                e0 = ledger.append(
                    kp1,
                    action="sql_migration",
                    target="prod-db/042_add_ledger_idx.sql",
                    decision="COMMIT",
                    opinion={"b": 0.94, "d": 0.0, "u": 0.06, "a": 0.5},
                    frame64=frame64,
                    artifact_paths=[sql_file],
                    metadata={"ci_run": "gh-1001"},
                )
            e1 = ledger.append(
                kp1,
                action="terraform_apply",
                target="aws/vpc-prod",
                decision="REFUSE",
                opinion={"b": 0.05, "d": 0.85, "u": 0.10, "a": 0.5},
                artifact_paths=[tf_file],
                metadata={"reason": "budget_overflow"},
            )
            e2 = ledger.append(
                kp2,
                action="kv_restore",
                target="slot-0/gemma4-31b",
                decision="COMMIT",
                receipt_hashes=["blake2s:deadbeef"],
                metadata={"epoch": "ep-9"},
            )
            self.assertEqual(e0["seq"], 0)
            self.assertEqual(e1["prev_hash"], e0["entry_hash"])
            self.assertEqual(e2["prev_hash"], e1["entry_hash"])

            # Verify valid chain in BOTH active (Rust) and pure-Python backends
            res_act = ledger.verify(trusted_pubkeys=[kp1.public_key, kp2.public_key])
            self.assertTrue(res_act.ok, res_act.errors)
            self.assertEqual(res_act.entries_checked, 3)
            self.assertEqual(res_act.valid_signatures, 3)
            self.assertEqual(res_act.chain_head_hash, e2["entry_hash"])
            if native_available():
                self.assertEqual(res_act.backend, "rust_pyo3")

            with mock.patch.dict(os.environ, {"DEADKEY_PURE_PYTHON": "1"}):
                res_py = ledger.verify(trusted_pubkeys=[kp1.public_key, kp2.public_key])
            self.assertTrue(res_py.ok, res_py.errors)
            self.assertEqual(res_py.backend, "pure_python")
            self.assertEqual(res_py.chain_head_hash, res_act.chain_head_hash)

            # Untrusted signer keypin must fail closed
            res_untrusted = ledger.verify(trusted_pubkeys=[kp1.public_key])
            self.assertFalse(res_untrusted.ok)
            self.assertEqual(res_untrusted.first_bad_seq, 2)

            # Tamper test A: modify decision on seq=1 ("REFUSE" -> "COMMIT")
            raw_lines = ledger_p.read_text(encoding="utf-8").splitlines()
            tampered_p = td_p / "tampered_payload.jsonl"
            mod_lines = list(raw_lines)
            mod_lines[1] = mod_lines[1].replace('"REFUSE"', '"COMMIT"')
            tampered_p.write_text("\n".join(mod_lines) + "\n", encoding="utf-8")
            res_tam = CommitLedger(tampered_p).verify()
            self.assertFalse(res_tam.ok)
            self.assertEqual(res_tam.first_bad_seq, 1)

            # Tamper test B: delete middle entry seq=1 (chain truncation/splice)
            spliced_p = td_p / "spliced.jsonl"
            spliced_p.write_text(raw_lines[0] + "\n" + raw_lines[2] + "\n", encoding="utf-8")
            res_splice = CommitLedger(spliced_p).verify()
            self.assertFalse(res_splice.ok)
            self.assertEqual(res_splice.first_bad_seq, 1)

    def test_04_detached_receipt_and_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            key_prefix = str(td_p / "release_signer")
            ledger_p = td_p / "audit.jsonl"
            receipt_p = td_p / "migration.dkreceipt.json"
            artifact_p = td_p / "schema.sql"
            artifact_p.write_text("ALTER TABLE users ADD COLUMN verified BOOLEAN;\n", encoding="utf-8")

            # 1. keygen
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit_cli_main(["keygen", "--out", key_prefix, "--json"])
            self.assertEqual(rc, 0)
            kg = json.loads(buf.getvalue())
            self.assertTrue(kg["ok"])

            # 2. record + detached receipt
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit_cli_main(
                    [
                        "record",
                        "--ledger",
                        str(ledger_p),
                        "--key",
                        f"{key_prefix}.key.json",
                        "--action",
                        "sql_migration",
                        "--target",
                        "schema.sql",
                        "--decision",
                        "COMMIT",
                        "--artifact",
                        str(artifact_p),
                        "--meta",
                        "env=staging",
                        "--detached-out",
                        str(receipt_p),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)

            # 3. verify ledger with pinned pubkey
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit_cli_main(
                    ["verify", "--ledger", str(ledger_p), "--pubkey", f"{key_prefix}.pub.json", "--json"]
                )
            self.assertEqual(rc, 0)
            v_led = json.loads(buf.getvalue())
            self.assertTrue(v_led["ok"])
            self.assertEqual(v_led["entries_checked"], 1)

            # 4. verify detached receipt + disk artifact
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit_cli_main(
                    [
                        "verify-receipt",
                        "--receipt",
                        str(receipt_p),
                        "--pubkey",
                        f"{key_prefix}.pub.json",
                        "--artifact",
                        str(artifact_p),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            v_rec = json.loads(buf.getvalue())
            self.assertTrue(v_rec["ok"])
            self.assertEqual(v_rec["artifacts_checked"], 1)

            # 5. Tamper disk artifact -> verify-receipt MUST fail closed with exit code 1
            artifact_p.write_text("DROP TABLE users;\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit_cli_main(
                    [
                        "verify-receipt",
                        "--receipt",
                        str(receipt_p),
                        "--pubkey",
                        f"{key_prefix}.pub.json",
                        "--artifact",
                        str(artifact_p),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 1)
            v_bad = json.loads(buf.getvalue())
            self.assertFalse(v_bad["ok"])
            self.assertTrue(any("SHA-256 mismatch" in e for e in v_bad["errors"]))

            # 6. Direct API verify_detached_receipt rejects forged receipt
            kp = Ed25519Keypair.generate()
            r_obj = create_detached_receipt(kp, action="ci_deploy", target="v2.3.0")
            self.assertTrue(verify_detached_receipt(r_obj, trusted_pubkeys=[kp.public_key])["ok"])
            r_obj["target"] = "v2.3.0-evil"
            self.assertFalse(verify_detached_receipt(r_obj, trusted_pubkeys=[kp.public_key])["ok"])


if __name__ == "__main__":
    unittest.main()
