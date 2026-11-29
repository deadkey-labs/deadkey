"""Deadkey 0-VRAM Epistemic Rail — NVIDIA NeMo Relay (`grpc-v1` / `worker.v1`) Worker Plugin.

Verified live over gRPC against `nemo-relay-plugin==0.11.2`:
  - `WorkerPlugin.validate(config)` -> `list[ConfigDiagnostic]`
  - `WorkerPlugin.register(ctx, config)` -> binds:
      1. `ctx.register_tool_sanitize_response_guardrail` -> captures verified tool receipts
      2. `ctx.register_llm_request_intercept` -> injects Schema v2 Turn-0 Hybrid Preload
         (`entity_claims` + bi-temporal memories, 0 MiB GPU VRAM)
      3. `ctx.register_llm_execution_intercept` -> calls `await next_call.call(request)`,
         runs Deadkey's 0.01 ms EpistemicCommitGate, blocks forged receipts, and attaches
         `x_epistemic_audit` + 28-byte binary `DK` Subjective Logic wire hex.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .epistemic_algebra import EpistemicOpinion, evaluate_commit
from .epistemic_gate import EpistemicCommitGate, EvidenceReceipt
from .memory_store import MemoryStore
from .tool_router import EVIDENCE_GATE_RX, TurnLane

try:
    from nemo_relay_plugin import (  # type: ignore[import-not-found]
        ConfigDiagnostic,
        DiagnosticLevel,
        LlmRequestInterceptOutcome,
        PluginContext,
        WorkerPlugin,
        serve_plugin,
    )
    REAL_NEMO_RELAY_SDK = True
except ImportError:
    REAL_NEMO_RELAY_SDK = False

    class DiagnosticLevel(str, Enum):  # type: ignore[no-redef]
        WARNING = "warning"
        ERROR = "error"

    @dataclass
    class ConfigDiagnostic:  # type: ignore[no-redef]
        level: DiagnosticLevel | str
        code: str
        message: str
        component: str | None = None
        field: str | None = None

        def to_json(self) -> dict[str, Any]:
            out: dict[str, Any] = {
                "level": self.level.value if isinstance(self.level, Enum) else str(self.level),
                "code": self.code,
                "message": self.message,
            }
            if self.component is not None:
                out["component"] = self.component
            if self.field is not None:
                out["field"] = self.field
            return out

    @dataclass
    class LlmRequestInterceptOutcome:  # type: ignore[no-redef]
        request: dict[str, Any]
        annotated_request: dict[str, Any] | None = None
        pending_marks: list[Any] = field(default_factory=list)
        optimization_contributions: list[Any] = field(default_factory=list)

        def to_json(self) -> dict[str, Any]:
            return {
                "request": self.request,
                "annotated_request": self.annotated_request,
                "pending_marks": list(self.pending_marks),
                "optimization_contributions": list(self.optimization_contributions),
            }

    class PluginContext:  # type: ignore[no-redef]
        """Zero-dependency contract double matching `nemo-relay-plugin>=0.11.0`."""

        def __init__(self, runtime: Any = None) -> None:
            self.runtime = runtime
            self.tool_sanitize_responses: dict[str, Any] = {}
            self.llm_requests: dict[str, Any] = {}
            self.llm_executions: dict[str, Any] = {}

        def register_tool_sanitize_response_guardrail(self, name: str, callback: Any, *, priority: int = 0) -> None:
            self.tool_sanitize_responses[name] = (callback, priority)

        def register_llm_request_intercept(
            self, name: str, callback: Any, *, priority: int = 0, break_chain: bool = False
        ) -> None:
            self.llm_requests[name] = (callback, priority, break_chain)

        def register_llm_execution_intercept(self, name: str, callback: Any, *, priority: int = 0) -> None:
            self.llm_executions[name] = (callback, priority)

    class WorkerPlugin:  # type: ignore[no-redef]
        plugin_id: str = ""
        allows_multiple_components: bool = False

    async def serve_plugin(plugin: Any) -> None:  # type: ignore[no-redef]
        raise RuntimeError(
            "Install `pip install 'deadkey[nemo-relay]'` (nemo-relay-plugin>=0.11.0) to serve over gRPC."
        )


class DeadkeyEpistemicRelayWorker(WorkerPlugin):
    """Official `grpc-v1` NeMo Relay worker plugin for Deadkey's 0-VRAM Epistemic Rail."""

    plugin_id = "deadkey.epistemic_rail"
    allows_multiple_components = False

    def __init__(self) -> None:
        self.store: MemoryStore | None = None
        self.gate = EpistemicCommitGate()
        self._turn_receipts: list[EvidenceReceipt] = []
        self._recall_k = 4
        self._strict_mode = True
        self._namespace: str | None = None

    def close(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None

    def validate(self, config: Any) -> list[ConfigDiagnostic]:
        diags: list[ConfigDiagnostic] = []
        if not isinstance(config, dict):
            return [
                ConfigDiagnostic(
                    level=DiagnosticLevel.ERROR,
                    code="DEADKEY_INVALID_CONFIG",
                    message="Plugin config must be a JSON object.",
                    component=self.plugin_id,
                )
            ]
        db_path = config.get("db_path", "./deadkey_relay_memory.db")
        if not isinstance(db_path, str) or not db_path.strip():
            diags.append(
                ConfigDiagnostic(
                    level=DiagnosticLevel.ERROR,
                    code="DEADKEY_INVALID_DB_PATH",
                    message="db_path must be a non-empty string.",
                    component=self.plugin_id,
                    field="db_path",
                )
            )
        recall_k = config.get("recall_k", 4)
        if not isinstance(recall_k, int) or isinstance(recall_k, bool) or recall_k < 1 or recall_k > 32:
            diags.append(
                ConfigDiagnostic(
                    level=DiagnosticLevel.ERROR,
                    code="DEADKEY_INVALID_RECALL_K",
                    message="recall_k must be an integer in [1, 32].",
                    component=self.plugin_id,
                    field="recall_k",
                )
            )
        return diags

    def register(self, ctx: PluginContext, config: dict[str, Any]) -> None:
        diags = self.validate(config)
        errors = [d for d in diags if d.level == DiagnosticLevel.ERROR or str(d.level).lower() == "error"]
        if errors:
            raise ValueError(errors[0].message)

        self._recall_k = int(config.get("recall_k", 4))
        self._strict_mode = bool(config.get("strict_mode", True))
        ns = config.get("namespace")
        self._namespace = str(ns).strip() if isinstance(ns, str) and ns.strip() else None
        self.store = MemoryStore(Path(str(config.get("db_path", "./deadkey_relay_memory.db"))))

        def _on_tool_response(tool_name: str, result: Any) -> Any:
            txt = result if isinstance(result, str) else str(result)
            byte_c = result.get("byte_count") if isinstance(result, dict) else None
            line_c = result.get("line_count") if isinstance(result, dict) else None
            sha_s = result.get("sha256_short") if isinstance(result, dict) else None
            path_s = result.get("resolved_path") if isinstance(result, dict) else None
            self._turn_receipts.append(
                EvidenceReceipt(
                    tool=str(tool_name),
                    args={},
                    ok=True,
                    result_text=txt[:2000],
                    duration_ms=0.0,
                    resolved_path=path_s,
                    byte_count=byte_c,
                    line_count=line_c,
                    sha256_short=sha_s,
                )
            )
            return result

        def _on_llm_request(
            model_name: str,
            request: dict[str, Any],
            annotated_request: dict[str, Any] | None,
        ) -> LlmRequestInterceptOutcome:
            assert self.store is not None
            rewritten = copy.deepcopy(request)
            msgs = list(rewritten.get("messages") or [])
            last_user = ""
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                    last_user = m["content"].strip()
                    break

            formatted = ""
            if last_user:
                hyb = self.store.recall_hybrid(
                    last_user,
                    namespace=self._namespace,
                    k_claims=self._recall_k,
                    k_text=self._recall_k,
                )
                formatted = str(hyb.get("formatted_context") or "").strip()

            if formatted:
                injected = {
                    "role": "system",
                    "content": (
                        "[Deadkey Verified Bi-Temporal World-Model & Memory (active valid-time records only)]\n"
                        + formatted
                        + "\nRule: Follow Disk-Equals-Truth strictly. Never invent tool receipts, file sizes, or line counts."
                    ),
                }
                rewritten["messages"] = [injected] + msgs
            return LlmRequestInterceptOutcome(request=rewritten, annotated_request=annotated_request)

        async def _on_llm_execution(
            model_name: str,
            request: dict[str, Any],
            context: Any,
            next_call: Any,
        ) -> dict[str, Any]:
            resp = next_call.call(request)
            if inspect.isawaitable(resp):
                resp = await resp
            if not isinstance(resp, dict):
                return resp

            last_user = ""
            for m in reversed(request.get("messages") or []):
                if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                    last_user = m["content"].strip()
                    break

            choices = resp.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                draft = msg.get("content") or ""
                if draft and not msg.get("tool_calls"):
                    lane = (
                        TurnLane.EVIDENCE_GATED
                        if (self._strict_mode and EVIDENCE_GATE_RX.search(last_user))
                        else TurnLane.FAST_CONVERSATIONAL
                    )
                    verdict = self.gate.evaluate(
                        user_text=last_user,
                        draft_reply=draft,
                        lane=lane,
                        receipts=list(self._turn_receipts),
                        attempt=2,
                        max_attempts=2,
                    )
                    msg["content"] = verdict.cleaned_text
                    op = (
                        EpistemicOpinion.from_evidence(positive=8.0 if self._turn_receipts else 4.0, negative=0.0)
                        if verdict.passed
                        else EpistemicOpinion.from_evidence(positive=0.0, negative=10.0)
                    )
                    latch = evaluate_commit([op])
                    resp["x_epistemic_audit"] = {
                        "plugin_id": self.plugin_id,
                        "passed": verdict.passed,
                        "action": verdict.action,
                        "lane": lane.value,
                        "violations": verdict.violations,
                        "decision": latch.decision,
                        "opinion_wire_hex": op.pack_wire().hex(),
                        "opinion_wire_bytes": 28,
                        "vram_overhead_mib": 0,
                    }
            self._turn_receipts.clear()
            return resp

        ctx.register_tool_sanitize_response_guardrail("deadkey_capture_tool_receipt", _on_tool_response, priority=10)
        ctx.register_llm_request_intercept("deadkey_bitemporal_memory_inject", _on_llm_request, priority=10, break_chain=False)
        ctx.register_llm_execution_intercept("deadkey_epistemic_commit_gate", _on_llm_execution, priority=10)


def load_bundled_asset(filename: str) -> str:
    """Read bundled NeMo Relay manifest or JSON schema from inside the installed `deadkey` wheel."""
    from importlib.resources import files
    return files("deadkey").joinpath("nemo_relay_assets", filename).read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Deadkey NVIDIA NeMo Relay grpc-v1 Worker Plugin.")
    ap.add_argument("--print-manifest", action="store_true", help="Print bundled relay-plugin.toml from the installed wheel and exit.")
    ap.add_argument("--print-schema", action="store_true", help="Print bundled config.schema.json from the installed wheel and exit.")
    args = ap.parse_args(argv)
    if args.print_manifest:
        print(load_bundled_asset("relay-plugin.toml"), end="")
        return
    if args.print_schema:
        print(load_bundled_asset("config.schema.json"), end="")
        return
    asyncio.run(serve_plugin(DeadkeyEpistemicRelayWorker()))


if __name__ == "__main__":
    main()
