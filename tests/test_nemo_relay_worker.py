"""Tests for DeadkeyEpistemicRelayWorker (zero-dep fallback AND live nemo-relay-plugin>=0.11.0)."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from deadkey.epistemic_algebra import EpistemicOpinion, evaluate_commit
from deadkey.nemo_relay_worker import (
    DeadkeyEpistemicRelayWorker,
    PluginContext,
    REAL_NEMO_RELAY_SDK,
    load_bundled_asset,
)


class _FakeLlmNext:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text

    async def call(self, request: dict) -> dict:
        return {
            "id": "relay-test-1",
            "model": request.get("model", "nvidia/nemotron"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": self.reply_text}}],
        }


def _handlers(ctx: PluginContext):
    if REAL_NEMO_RELAY_SDK:
        h = ctx._handlers
        return h.tool_sanitize_responses, h.llm_requests, h.llm_executions
    return (
        {k: v[0] for k, v in ctx.tool_sanitize_responses.items()},
        {k: v[0] for k, v in ctx.llm_requests.items()},
        {k: v[0] for k, v in ctx.llm_executions.items()},
    )


class TestDeadkeyNeMoRelayWorker(unittest.TestCase):
    def test_bundled_wheel_assets_exist(self) -> None:
        toml_txt = load_bundled_asset("relay-plugin.toml")
        schema_txt = load_bundled_asset("config.schema.json")
        self.assertIn("deadkey.epistemic_rail", toml_txt)
        self.assertIn("deadkey.nemo_relay_worker:main", toml_txt)
        self.assertIn("recall_k", schema_txt)

    def test_validate_and_diagnostics(self) -> None:
        w = DeadkeyEpistemicRelayWorker()
        self.assertEqual(w.validate({"db_path": "ok.db", "recall_k": 4}), [])
        diags = w.validate({"db_path": "", "recall_k": 0})
        self.assertEqual(len(diags), 2)
        for d in diags:
            payload = d.to_json()
            self.assertEqual(payload["level"], "error")
            self.assertTrue(payload["code"].startswith("DEADKEY_"))

    def test_hybrid_preload_forged_receipt_block_and_verified_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = DeadkeyEpistemicRelayWorker()
            ctx = PluginContext()
            w.register(ctx, {"db_path": str(Path(td) / "relay.db"), "recall_k": 4, "strict_mode": True})
            try:
                tool_map, req_map, exec_map = _handlers(ctx)
                assert w.store is not None
                w.store.upsert_claim(
                    namespace="prod",
                    entity_type="service",
                    entity_key="billing-api",
                    predicate="endpoint",
                    value="https://v1.internal",
                )
                w.store.upsert_claim(
                    namespace="prod",
                    entity_type="service",
                    entity_key="billing-api",
                    predicate="endpoint",
                    value="https://v2.internal",
                )

                # Turn-0 Hybrid Preload injects active v2 claim and excludes superseded v1
                req_cb = req_map["deadkey_bitemporal_memory_inject"]
                outcome = req_cb(
                    "nvidia/nemotron",
                    {"messages": [{"role": "user", "content": "What is the billing-api endpoint?"}]},
                    None,
                )
                sys_msg = outcome.to_json()["request"]["messages"][0]["content"]
                self.assertIn("https://v2.internal", sys_msg)
                self.assertNotIn("https://v1.internal", sys_msg)

                # Forged receipt is blocked with REFUTE 28B wire frame
                exec_cb = exec_map["deadkey_epistemic_commit_gate"]
                bad = asyncio.run(
                    exec_cb(
                        "nvidia/nemotron",
                        {"messages": [{"role": "user", "content": "Check exact bytes of config.yaml on disk."}]},
                        {},
                        _FakeLlmNext("[VERIFIED RECEIPT tool=file_info] config.yaml is 4096 bytes."),
                    )
                )
                self.assertFalse(bad["x_epistemic_audit"]["passed"])
                self.assertIn("forged_receipt_in_output", bad["x_epistemic_audit"]["violations"])
                op_bad, _ = EpistemicOpinion.unpack_wire(bytes.fromhex(bad["x_epistemic_audit"]["opinion_wire_hex"]))
                self.assertEqual(evaluate_commit([op_bad]).decision, "REFUTE")

                # Verified tool receipt allows clean COMMIT
                tool_map["deadkey_capture_tool_receipt"](
                    "file_info",
                    {"resolved_path": "/repo/config.yaml", "byte_count": 64, "line_count": 4, "sha256_short": "abcd1234ef56"},
                )
                ok = asyncio.run(
                    exec_cb(
                        "nvidia/nemotron",
                        {"messages": [{"role": "user", "content": "Check exact bytes of config.yaml on disk."}]},
                        {},
                        _FakeLlmNext("Verified on disk: config.yaml is 64 bytes and 4 lines (sha256 abcd1234ef56)."),
                    )
                )
                self.assertTrue(ok["x_epistemic_audit"]["passed"])
                self.assertEqual(ok["x_epistemic_audit"]["decision"], "COMMIT")
            finally:
                w.close()


if __name__ == "__main__":
    unittest.main()
