"""Deadkey `deadkey-mcp` Pre-Execution TOFU Tool-Pinning Latch & DSSE Receipt Emitter (`v2.4.0`).

Sits directly IN the MCP tool-execution enforcement path (not passive post-hoc logging):
  1. **TOFU Tool-Schema Pinning:** Hashes every MCP tool's canonical `{name, description, inputSchema}`
     on first sight (`mode="tofu"`) or against a pre-approved pinset (`mode="strict"`). If an upstream
     MCP server silently alters a tool description or schema mid-session (MCP rug-pull / tool-poisoning
     attack), the latch FAILS CLOSED (`DENY`, `TOOL_SCHEMA_RUG_PULL`) BEFORE execution!
  2. **Deterministic Pre-Execution Policy Gate:** Enforces blocked path/secret patterns (`.env`, SSH
     keys, credential stores), optional workspace root confinement, optional live bi-temporal memory
     epoch freshness (`STALE_MEMORY_EPOCH`), and explicit `ABSTAIN_OOD` fail-closed handling for
     unrecognized high-impact tool schemas.
  3. **Portable DSSE in-toto v1 Receipts:** Binds `context_lineage_sha256 -> tool_schema_sha256 ->
     args_sha256 -> policy_decision -> result_sha256` into a standard DSSE Ed25519 envelope verifiable
     offline on any second machine without SQLite or a server.

Zero external dependencies (`0 MiB` GPU VRAM). Automatically uses Rust `_deadkey_core` Ed25519 when
installed, with bit-exact pure-Python stdlib fallback.
"""
from __future__ import annotations

import hmac
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .commit_ledger import CommitLedger, Ed25519Keypair
from .dsse_envelope import (
    DSSE_PAYLOAD_TYPE_INTOTO,
    PREDICATE_TOOL_EXECUTION_V1,
    build_intoto_statement,
    canonical_json_bytes,
    sha256_hex,
    sign_dsse,
)

DEFAULT_DENIED_ARG_PATTERNS: tuple[str, ...] = (
    r"(?i)(?:^|[/\\])\.env(?:\.[^/\\\s]+)?$",
    r"(?i)(?:^|[/\\])\.ssh(?:[/\\]|$)",
    r"(?i)(?:^|[/\\])id_(?:rsa|ed25519|ecdsa)(?:\.pub)?$",
    r"(?i)(?:^|[/\\])\.aws[/\\]credentials$",
    r"(?i)\b(?:rm\s+-rf\s+/|mkfs\.|dd\s+if=/dev/zero|curl\s+[^|]*\|\s*(?:ba)?sh)\b",
)


def compute_tool_schema_hash(tool_spec: Mapping[str, Any]) -> str:
    """Canonical SHA-256 hash of an MCP tool definition (`name`, `description`, `inputSchema`)."""
    canonical = {
        "name": str(tool_spec.get("name") or ""),
        "description": str(tool_spec.get("description") or ""),
        "inputSchema": tool_spec.get("inputSchema") or {},
    }
    return sha256_hex(canonical_json_bytes(canonical))


class ToolSchemaPinStore:
    """Persistent TOFU / strict pinset mapping `(server_id, tool_name) -> schema_sha256`."""

    def __init__(self, path: Path | str | None = None, *, mode: str = "tofu") -> None:
        if mode not in ("tofu", "strict"):
            raise ValueError(f"mode must be 'tofu' or 'strict', got {mode!r}")
        self.path = Path(path) if path is not None else None
        self.mode = mode
        self._pins: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._pins = dict(raw.get("pins") or {})

    def _key(self, server_id: str, tool_name: str) -> str:
        return f"{server_id}::{tool_name}"

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": "dk-mcp-pins/v1", "mode": self.mode, "pins": self._pins}
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def pin_explicit(self, server_id: str, tool_spec: Mapping[str, Any]) -> str:
        """Explicitly pin a trusted tool schema hash (for strict-mode provisioning)."""
        name = str(tool_spec.get("name") or "")
        h = compute_tool_schema_hash(tool_spec)
        self._pins[self._key(server_id, name)] = {
            "server_id": server_id,
            "tool_name": name,
            "schema_sha256": h,
            "pinned_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.save()
        return h

    def check_or_pin(self, server_id: str, tool_spec: Mapping[str, Any]) -> tuple[bool, str, str]:
        """Verify `tool_spec` against its pinned hash, or TOFU-pin on first sight.

        Returns `(ok, code, live_schema_sha256)`.
        """
        name = str(tool_spec.get("name") or "")
        live_hash = compute_tool_schema_hash(tool_spec)
        k = self._key(server_id, name)
        existing = self._pins.get(k)
        if existing is None:
            if self.mode == "strict":
                return False, "UNPINNED_TOOL", live_hash
            self._pins[k] = {
                "server_id": server_id,
                "tool_name": name,
                "schema_sha256": live_hash,
                "pinned_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.save()
            return True, "TOFU_PINNED", live_hash

        pinned_hash = str(existing.get("schema_sha256") or "")
        if not hmac.compare_digest(live_hash, pinned_hash):
            return False, "TOOL_SCHEMA_RUG_PULL", live_hash
        return True, "PIN_VERIFIED", live_hash


@dataclass
class LatchPolicy:
    """Deterministic pre-execution policy rules evaluated before any MCP tool fires."""

    denied_tools: set[str] = field(default_factory=set)
    allowed_tools: set[str] | None = None
    denied_arg_regexes: tuple[str, ...] = DEFAULT_DENIED_ARG_PATTERNS
    allowed_roots: tuple[Path, ...] = ()
    fail_closed_on_unknown_tool: bool = True


@dataclass
class LatchOutcome:
    decision: str  # "ALLOW" | "DENY" | "ABSTAIN_OOD"
    code: str
    detail: str
    server_id: str
    tool_name: str
    tool_schema_sha256: str
    args_sha256: str
    context_lineage_sha256: str
    result_sha256: str = ""
    elapsed_ms: float = 0.0
    dsse_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "code": self.code,
            "detail": self.detail,
            "server_id": self.server_id,
            "tool_name": self.tool_name,
            "tool_schema_sha256": self.tool_schema_sha256,
            "args_sha256": self.args_sha256,
            "context_lineage_sha256": self.context_lineage_sha256,
            "result_sha256": self.result_sha256,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "dsse_receipt": self.dsse_receipt,
        }


def _iter_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            out.extend(_iter_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_iter_strings(v))
    return out


class McpToolLatch:
    """In-path pre-execution MCP gate + post-execution DSSE in-toto receipt emitter."""

    def __init__(
        self,
        *,
        keypair: Ed25519Keypair,
        pin_store: ToolSchemaPinStore | None = None,
        policy: LatchPolicy | None = None,
        epoch_provider: Callable[[], str] | None = None,
        audit_ledger: CommitLedger | None = None,
        observer_id: str = "deadkey-mcp-latch/v1",
    ) -> None:
        self.keypair = keypair
        self.pin_store = pin_store or ToolSchemaPinStore(mode="tofu")
        self.policy = policy or LatchPolicy()
        self.epoch_provider = epoch_provider
        self.audit_ledger = audit_ledger
        self.observer_id = observer_id
        self._compiled_denies = [re.compile(pat) for pat in self.policy.denied_arg_regexes]

    def _emit_receipt(
        self,
        *,
        server_id: str,
        tool_name: str,
        decision: str,
        code: str,
        detail: str,
        schema_sha: str,
        args_sha: str,
        context_sha: str,
        result_sha: str,
        memory_epoch_hex: str,
        executed: bool,
    ) -> dict[str, Any]:
        now_ts = time.time()
        stmt = build_intoto_statement(
            subjects=[
                {
                    "name": f"mcp://{server_id}/{tool_name}",
                    "digest": {"sha256": result_sha or args_sha},
                }
            ],
            predicate_type=PREDICATE_TOOL_EXECUTION_V1,
            predicate={
                "server_id": server_id,
                "tool_name": tool_name,
                "decision": decision,
                "reason_code": code,
                "detail": detail,
                "executed": executed,
                "observer_id": self.observer_id,
                "context_lineage_sha256": context_sha,
                "tool_schema_sha256": schema_sha,
                "args_sha256": args_sha,
                "result_sha256": result_sha,
                "memory_epoch_hex": memory_epoch_hex,
                "observed_at_unix": now_ts,
                "observed_at_utc": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
                "timestamp_anchored": False,
            },
        )
        env = sign_dsse(self.keypair, stmt, payload_type=DSSE_PAYLOAD_TYPE_INTOTO)
        if self.audit_ledger is not None:
            ledger_dec = "COMMIT" if decision == "ALLOW" else ("ABSTAIN_OOD" if decision == "ABSTAIN_OOD" else "REFUSE")
            self.audit_ledger.append(
                self.keypair,
                action=f"mcp.tool.{tool_name}",
                target=f"mcp://{server_id}/{tool_name}",
                decision=ledger_dec,
                metadata={
                    "artifact_sha256": result_sha or args_sha,
                    "reason_code": code,
                    "tool_schema_sha256": schema_sha,
                    "args_sha256": args_sha,
                    "context_lineage_sha256": context_sha,
                    "memory_epoch_hex": memory_epoch_hex,
                    "executed": executed,
                },
            )
        return env

    def check_pre_execution(
        self,
        *,
        server_id: str,
        tool_spec: Mapping[str, Any] | None,
        arguments: Mapping[str, Any],
        context_lineage_sha256: str = "",
        expected_memory_epoch_hex: str | None = None,
    ) -> LatchOutcome:
        """Evaluate all pre-execution invariants BEFORE executing the tool."""
        t0 = time.perf_counter()
        args_sha = sha256_hex(canonical_json_bytes(arguments))
        ctx_sha = context_lineage_sha256.lower() or sha256_hex(b"")
        live_epoch = self.epoch_provider() if self.epoch_provider is not None else ""

        if tool_spec is None or not str(tool_spec.get("name") or "").strip():
            dec = "ABSTAIN_OOD" if self.policy.fail_closed_on_unknown_tool else "DENY"
            env = self._emit_receipt(
                server_id=server_id,
                tool_name="<unknown>",
                decision=dec,
                code="UNKNOWN_TOOL_SCHEMA",
                detail="Tool call lacked a verifiable MCP tool schema",
                schema_sha="",
                args_sha=args_sha,
                context_sha=ctx_sha,
                result_sha="",
                memory_epoch_hex=live_epoch,
                executed=False,
            )
            return LatchOutcome(
                decision=dec,
                code="UNKNOWN_TOOL_SCHEMA",
                detail="Tool call lacked a verifiable MCP tool schema",
                server_id=server_id,
                tool_name="<unknown>",
                tool_schema_sha256="",
                args_sha256=args_sha,
                context_lineage_sha256=ctx_sha,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                dsse_receipt=env,
            )

        tool_name = str(tool_spec.get("name") or "")

        # 1. TOFU / strict schema hash check (kills MCP rug-pull tool-poisoning!)
        pin_ok, pin_code, schema_sha = self.pin_store.check_or_pin(server_id, tool_spec)
        if not pin_ok:
            detail = f"MCP tool '{tool_name}' failed schema pin check ({pin_code})"
            env = self._emit_receipt(
                server_id=server_id,
                tool_name=tool_name,
                decision="DENY",
                code=pin_code,
                detail=detail,
                schema_sha=schema_sha,
                args_sha=args_sha,
                context_sha=ctx_sha,
                result_sha="",
                memory_epoch_hex=live_epoch,
                executed=False,
            )
            return LatchOutcome(
                decision="DENY",
                code=pin_code,
                detail=detail,
                server_id=server_id,
                tool_name=tool_name,
                tool_schema_sha256=schema_sha,
                args_sha256=args_sha,
                context_lineage_sha256=ctx_sha,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                dsse_receipt=env,
            )

        # 2. Explicit deny/allow tool policy
        if tool_name in self.policy.denied_tools:
            detail = f"Tool '{tool_name}' is explicitly denied by LatchPolicy"
            env = self._emit_receipt(
                server_id=server_id,
                tool_name=tool_name,
                decision="DENY",
                code="TOOL_DENIED",
                detail=detail,
                schema_sha=schema_sha,
                args_sha=args_sha,
                context_sha=ctx_sha,
                result_sha="",
                memory_epoch_hex=live_epoch,
                executed=False,
            )
            return LatchOutcome(
                decision="DENY",
                code="TOOL_DENIED",
                detail=detail,
                server_id=server_id,
                tool_name=tool_name,
                tool_schema_sha256=schema_sha,
                args_sha256=args_sha,
                context_lineage_sha256=ctx_sha,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                dsse_receipt=env,
            )

        if self.policy.allowed_tools is not None and tool_name not in self.policy.allowed_tools:
            detail = f"Tool '{tool_name}' is outside allowed_tools allowlist"
            env = self._emit_receipt(
                server_id=server_id,
                tool_name=tool_name,
                decision="ABSTAIN_OOD",
                code="TOOL_NOT_IN_ALLOWLIST",
                detail=detail,
                schema_sha=schema_sha,
                args_sha=args_sha,
                context_sha=ctx_sha,
                result_sha="",
                memory_epoch_hex=live_epoch,
                executed=False,
            )
            return LatchOutcome(
                decision="ABSTAIN_OOD",
                code="TOOL_NOT_IN_ALLOWLIST",
                detail=detail,
                server_id=server_id,
                tool_name=tool_name,
                tool_schema_sha256=schema_sha,
                args_sha256=args_sha,
                context_lineage_sha256=ctx_sha,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                dsse_receipt=env,
            )

        # 3. Bi-temporal memory-epoch freshness gate
        if expected_memory_epoch_hex is not None and live_epoch:
            if not hmac.compare_digest(expected_memory_epoch_hex.lower(), live_epoch.lower()):
                detail = (
                    f"Bi-temporal memory epoch moved before execution: "
                    f"context={expected_memory_epoch_hex[:16]} live={live_epoch[:16]}"
                )
                env = self._emit_receipt(
                    server_id=server_id,
                    tool_name=tool_name,
                    decision="DENY",
                    code="STALE_MEMORY_EPOCH",
                    detail=detail,
                    schema_sha=schema_sha,
                    args_sha=args_sha,
                    context_sha=ctx_sha,
                    result_sha="",
                    memory_epoch_hex=live_epoch,
                    executed=False,
                )
                return LatchOutcome(
                    decision="DENY",
                    code="STALE_MEMORY_EPOCH",
                    detail=detail,
                    server_id=server_id,
                    tool_name=tool_name,
                    tool_schema_sha256=schema_sha,
                    args_sha256=args_sha,
                    context_lineage_sha256=ctx_sha,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    dsse_receipt=env,
                )

        # 4. Denied secret / destructive argument inspection
        for s_val in _iter_strings(arguments):
            for pat in self._compiled_denies:
                if pat.search(s_val):
                    detail = f"Argument matched denied security pattern ({pat.pattern})"
                    env = self._emit_receipt(
                        server_id=server_id,
                        tool_name=tool_name,
                        decision="DENY",
                        code="DENIED_ARGUMENT_PATTERN",
                        detail=detail,
                        schema_sha=schema_sha,
                        args_sha=args_sha,
                        context_sha=ctx_sha,
                        result_sha="",
                        memory_epoch_hex=live_epoch,
                        executed=False,
                    )
                    return LatchOutcome(
                        decision="DENY",
                        code="DENIED_ARGUMENT_PATTERN",
                        detail=detail,
                        server_id=server_id,
                        tool_name=tool_name,
                        tool_schema_sha256=schema_sha,
                        args_sha256=args_sha,
                        context_lineage_sha256=ctx_sha,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        dsse_receipt=env,
                    )

        # 5. Optional allowed-root path confinement
        if self.policy.allowed_roots:
            resolved_roots = [r.resolve() for r in self.policy.allowed_roots]
            for k, v in arguments.items():
                if isinstance(v, str) and ("path" in k.lower() or "file" in k.lower() or "dir" in k.lower()):
                    try:
                        cand = Path(v).resolve()
                    except Exception:
                        continue
                    inside = False
                    for root in resolved_roots:
                        try:
                            cand.relative_to(root)
                            inside = True
                            break
                        except ValueError:
                            continue
                    if not inside:
                        detail = f"Path argument '{k}' resolves outside allowed_roots"
                        env = self._emit_receipt(
                            server_id=server_id,
                            tool_name=tool_name,
                            decision="DENY",
                            code="PATH_OUTSIDE_ALLOWED_ROOTS",
                            detail=detail,
                            schema_sha=schema_sha,
                            args_sha=args_sha,
                            context_sha=ctx_sha,
                            result_sha="",
                            memory_epoch_hex=live_epoch,
                            executed=False,
                        )
                        return LatchOutcome(
                            decision="DENY",
                            code="PATH_OUTSIDE_ALLOWED_ROOTS",
                            detail=detail,
                            server_id=server_id,
                            tool_name=tool_name,
                            tool_schema_sha256=schema_sha,
                            args_sha256=args_sha,
                            context_lineage_sha256=ctx_sha,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            dsse_receipt=env,
                        )

        return LatchOutcome(
            decision="ALLOW",
            code=pin_code,
            detail="Pre-execution MCP latch passed",
            server_id=server_id,
            tool_name=tool_name,
            tool_schema_sha256=schema_sha,
            args_sha256=args_sha,
            context_lineage_sha256=ctx_sha,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            dsse_receipt=None,
        )

    def execute_gated(
        self,
        *,
        server_id: str,
        tool_spec: Mapping[str, Any] | None,
        arguments: Mapping[str, Any],
        executor: Callable[[Mapping[str, Any]], Any],
        context_lineage_sha256: str = "",
        expected_memory_epoch_hex: str | None = None,
    ) -> tuple[LatchOutcome, Any]:
        """Run pre-execution gate; invoke `executor` ONLY on `ALLOW`, then sign post-execution DSSE receipt."""
        t0 = time.perf_counter()
        pre = self.check_pre_execution(
            server_id=server_id,
            tool_spec=tool_spec,
            arguments=arguments,
            context_lineage_sha256=context_lineage_sha256,
            expected_memory_epoch_hex=expected_memory_epoch_hex,
        )
        if pre.decision != "ALLOW":
            return pre, None

        result = executor(arguments)
        res_bytes = result if isinstance(result, (bytes, bytearray)) else canonical_json_bytes(result)
        res_sha = sha256_hex(bytes(res_bytes))
        live_epoch = self.epoch_provider() if self.epoch_provider is not None else ""
        env = self._emit_receipt(
            server_id=server_id,
            tool_name=pre.tool_name,
            decision="ALLOW",
            code="EXECUTED_AND_ATTESTED",
            detail="Pre-execution gate passed and post-execution result hash bound into DSSE receipt",
            schema_sha=pre.tool_schema_sha256,
            args_sha=pre.args_sha256,
            context_sha=pre.context_lineage_sha256,
            result_sha=res_sha,
            memory_epoch_hex=live_epoch,
            executed=True,
        )
        pre.result_sha256 = res_sha
        pre.code = "EXECUTED_AND_ATTESTED"
        pre.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pre.dsse_receipt = env
        return pre, result
