"""Unit tests for Deadkey Universal Repo Compiler (`deadkey-compile`) — AST, config, incremental superseding & DK-v2 Merkle root."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from deadkey.epistemic_ir_v2 import DK_V2_SIZE, EpistemicFrameV2
from deadkey.memory_store import MemoryStore
from deadkey.repo_compiler import compile_repo, query_repo_hybrid


class TestRepoCompiler(unittest.TestCase):
    def test_compile_incremental_corroborate_and_supersede(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "demo_repo"
            repo.mkdir()
            (repo / "app.py").write_text(
                '"""Payments microservice."""\n'
                "class PaymentRouter:\n"
                "    def charge(self, amount: int) -> bool:\n"
                "        return True\n\n"
                "def compute_fee(amount: int, rate: float = 0.02) -> float:\n"
                "    return amount * rate\n",
                encoding="utf-8",
            )
            (repo / "pyproject.toml").write_text(
                '[project]\nname = "demo_repo"\nversion = "0.1.0"\ndependencies = []\n',
                encoding="utf-8",
            )
            dbp = Path(td) / "world.db"

            # First compile: inserts AST + config + 64B DK-v2 Merkle frame
            r1 = compile_repo(repo, dbp, namespace="demo")
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["counts"]["py_modules"], 1)
            self.assertEqual(r1["counts"]["py_classes"], 1)
            self.assertEqual(r1["counts"]["py_functions"], 1)
            self.assertEqual(r1["dk_v2_frame_bytes"], DK_V2_SIZE)
            frame = EpistemicFrameV2.unpack(bytes.fromhex(r1["dk_v2_frame_hex"]))
            self.assertEqual(frame.merkle_root.hex(), r1["merkle_root_hex"])

            # Second compile unchanged -> corroborates via Subjective Logic!
            r2 = compile_repo(repo, dbp, namespace="demo")
            self.assertEqual(r2["claims"]["superseded"], 0)
            self.assertGreater(r2["claims"]["corroborated"], 0)

            # Mutate function signature -> MUST automatically supersede old signature!
            (repo / "app.py").write_text(
                '"""Payments microservice."""\n'
                "class PaymentRouter:\n"
                "    def charge(self, amount: int) -> bool:\n"
                "        return True\n\n"
                "def compute_fee(amount: int, currency: str = 'USD') -> float:\n"
                "    return float(amount)\n",
                encoding="utf-8",
            )
            r3 = compile_repo(repo, dbp, namespace="demo")
            self.assertGreater(r3["claims"]["superseded"], 0)
            self.assertNotEqual(r3["merkle_root_hex"], r1["merkle_root_hex"])

            st = MemoryStore(dbp)
            try:
                hyb = st.recall_hybrid("compute_fee signature", namespace="demo", k_claims=4, k_text=2)
                ctx = hyb["formatted_context"]
                self.assertIn("currency: str", ctx)
                self.assertNotIn("rate: float", ctx)
            finally:
                st.close()

            # Fuzzy / typo query that exact FTS5 misses MUST be rescued by 4,096-bit Bitwise HDC!
            fuzzy = query_repo_hybrid(dbp, "comput_fe currncy", namespace="demo", k=3, use_hdc=True)
            self.assertTrue(fuzzy["hits"])
            self.assertIn("compute_fee", fuzzy["formatted_context"])
            self.assertIn("hdc_fuzzy", fuzzy["formatted_context"])


if __name__ == "__main__":
    unittest.main()
