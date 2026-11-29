"""Tests for Deadkey Schema v2: Typed Bi-Temporal Entity Claims, Subjective Logic Fusion & Turn-0 Hybrid Recall."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from deadkey.epistemic_algebra import EpistemicOpinion
from deadkey.mcp_server import EpistemicMemoryMCPServer
from deadkey.memory_store import MemoryStore


class TestSchemaV2EntityClaims(unittest.TestCase):
    def test_corroboration_superseding_conflict_and_hybrid_recall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "schema_v2.db"
            store = MemoryStore(db)
            try:
                # 1. Insert initial structured claim
                r1 = store.upsert_claim(
                    entity_type="service",
                    entity_key="harbor/webhook",
                    predicate="signing_alg",
                    value="HMAC-SHA256",
                    evidence_weight=4.0,
                    receipt_hash="aaaa111122223333",
                    source="audit_1",
                )
                self.assertEqual(r1["action"], "inserted")
                self.assertEqual(r1["obs_count"], 1)
                u1 = r1["opinion"]["u"]
                # Verify 28-byte wire frame round-trip
                op_decoded, _flags = EpistemicOpinion.unpack_wire(bytes.fromhex(r1["wire_hex"]))
                self.assertAlmostEqual(op_decoded.belief, r1["opinion"]["b"], places=3)

                # 2. Corroborate identical value -> Cumulative Fusion shrinks uncertainty u -> 0
                r2 = store.upsert_claim(
                    entity_type="service",
                    entity_key="harbor/webhook",
                    predicate="signing_alg",
                    value="HMAC-SHA256",
                    evidence_weight=4.0,
                    source="audit_2",
                )
                self.assertEqual(r2["action"], "corroborated")
                self.assertEqual(r2["id"], r1["id"])
                self.assertEqual(r2["obs_count"], 2)
                self.assertLess(r2["opinion"]["u"], u1)
                self.assertGreater(r2["opinion"]["b"], r1["opinion"]["b"])

                # 3. State transition -> automatic bi-temporal superseding (old HMAC never leaks!)
                r3 = store.upsert_claim(
                    entity_type="service",
                    entity_key="harbor/webhook",
                    predicate="signing_alg",
                    value="Ed25519",
                    evidence_weight=8.0,
                    receipt_hash="bbbb444455556666",
                    source="security_cutover",
                )
                self.assertEqual(r3["action"], "superseded")
                self.assertEqual(r3["retired_id"], r1["id"])
                self.assertGreater(r3["conflict_kappa"], 0.3)

                # Active query returns ONLY Ed25519
                hits = store.query_claims("harbor webhook signing", k=5, include_inactive=False)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["value"], "Ed25519")
                self.assertEqual(hits[0]["status"], "ACTIVE")

                # 4. Strict conflict mode flags CONFLICT_ESCALATE without silently overwriting
                r4 = store.upsert_claim(
                    entity_type="service",
                    entity_key="harbor/webhook",
                    predicate="signing_alg",
                    value="RSA-PSS",
                    mode="conflict",
                    evidence_weight=6.0,
                    source="stale_peer",
                )
                self.assertEqual(r4["action"], "conflict_flagged")
                self.assertEqual(r4["status"], "CONFLICT")
                self.assertEqual(r4["decision"], "CONFLICT_ESCALATE")

                # 5. Add a structured UI dropdown claim & inspect full entity + Turn-0 Hybrid Preload
                store.upsert_claim(
                    entity_type="dropdown",
                    entity_key="servicenow/incidents",
                    predicate="filters_options",
                    value=["-- None --", "Incident Mobile", "Incident Portal", "My Open Incidents"],
                    evidence_weight=10.0,
                    source="ast_compiler",
                )
                store.add_semantic_fact("Harbor webhook cutover completed on 2026-11-29.", category="ops")

                ent = store.inspect_entity("harbor/webhook", include_history=True)
                self.assertEqual(ent["active_slots"]["signing_alg"], "Ed25519")
                self.assertEqual(ent["conflict_count"], 1)
                self.assertGreaterEqual(len(ent["claims"]), 3)

                hyb = store.recall_hybrid("harbor webhook signing cutover", k_claims=5, k_text=5)
                self.assertTrue(hyb["ok"])
                self.assertIn("Ed25519", hyb["formatted_context"])
                self.assertIn("cutover completed", hyb["formatted_context"])
                self.assertNotIn("HMAC-SHA256", hyb["formatted_context"])
                self.assertLess(hyb["elapsed_ms"], 50.0)

                st = store.stats()
                self.assertGreaterEqual(st["entity_claims_active"], 2)
                self.assertGreaterEqual(st["entity_claims_superseded"], 2)
            finally:
                store.close()

    def test_mcp_claim_tools_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srv = EpistemicMemoryMCPServer(Path(td) / "mcp_v2.db", {"root": Path(td)})
            try:
                lst = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                tool_names = [t["name"] for t in lst["result"]["tools"]]
                self.assertIn("claim_upsert", tool_names)
                self.assertIn("claim_query", tool_names)
                self.assertEqual(len(tool_names), 11)
                self.assertIn("repo_compile", tool_names)
                self.assertIn("repo_query", tool_names)

                u1 = srv.call_tool("claim_upsert", {
                    "entity_type": "table",
                    "entity_key": "catalog_items",
                    "predicate": "columns_ordered",
                    "value": ["Name", "Category", "Price", "Class", "Delivery time"],
                })
                self.assertTrue(u1["ok"])
                self.assertEqual(u1["action"], "inserted")

                q1 = srv.call_tool("claim_query", {
                    "action": "inspect_entity",
                    "entity_key": "catalog_items",
                })
                self.assertEqual(q1["active_slots"]["columns_ordered"][3], "Class")

                q2 = srv.call_tool("claim_query", {
                    "action": "hybrid",
                    "query": "catalog_items Price Delivery time",
                })
                self.assertTrue(q2["ok"])
                self.assertIn("Class", q2["formatted_context"])
            finally:
                srv.close()


if __name__ == "__main__":
    unittest.main()
