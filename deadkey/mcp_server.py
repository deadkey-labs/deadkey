"""Standalone, Zero-Dependency MCP Server for Deadkey (Bi-Temporal Memory + Disk-Equals-Truth Gate).

Speaks standard Model Context Protocol (JSON-RPC 2.0 over stdio) so ANY agent harness
— Hermes Agent, Google Antigravity, Claude Code, OpenClaw, or custom local/frontier agents —
can plug directly into:
  1. `memory_recall`       — Sub-millisecond bi-temporal valid-time FTS5/RRF recall (0 MiB VRAM)
  2. `memory_record`       — Append verified observations or semantic facts with valid-time stamps
  3. `memory_supersede`    — Retire/disprove stale memories (SUPERSEDENCE / DISPROVAL) so old lies never return
  4. `verify_file_receipt` — Deterministic Disk-Equals-Truth file receipt (exact bytes, lines, SHA-256)
  5. `epistemic_check`     — 0.01 ms Disk-Equals-Truth commit gate auditing any draft reply against receipts

Usage:
  python -m deadkey.mcp_server --db ./cartridges/default/data/memory.db --root .
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .epistemic_algebra import (
    EpistemicOpinion,
    evaluate_commit,
    temporal_decay,
    trust_discount,
)
from .epistemic_gate import EpistemicCommitGate, EvidenceReceipt, build_file_receipt
from .memory_store import MemoryStore
from .repo_compiler import compile_repo, query_repo_hybrid
from .semantic_critic import SemanticEpistemicCritic, evaluate_hybrid
from .tool_router import TurnLane

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "deadkey-epistemic-memory", "version": "2.0.0"}

TOOL_SPECS = [
    {
        "name": "memory_recall",
        "description": "Search bi-temporal valid-time memory (FTS5 + RRF, 0 MiB GPU VRAM). Superseded/disproved records are excluded by default.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query"},
                "k": {"type": "integer", "description": "Max results (default 5)", "default": 5},
                "include_inactive": {"type": "boolean", "description": "Include retired/superseded records", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_record",
        "description": "Record a verified observation or semantic fact into bi-temporal SQLite memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Fact or observation text"},
                "kind": {"type": "string", "enum": ["observation", "semantic"], "default": "observation"},
                "category": {"type": "string", "default": "general"},
                "source": {"type": "string", "default": "mcp_client"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memory_supersede",
        "description": "Mark an existing observation (J-*) or semantic fact (SF-*) ID as SUPERSEDED or DISPROVED and record the corrected active truth.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_id": {"type": "string", "description": "Existing observation (J-*) or semantic fact (SF-*) ID to supersede/disprove"},
                "transition": {"type": "string", "enum": ["SUPERSEDENCE", "DISPROVAL"], "default": "SUPERSEDENCE"},
                "correction": {"type": "string", "description": "Verified replacement truth"},
                "reason": {"type": "string", "description": "Optional reason why the old fact was retired", "default": ""},
                "source": {"type": "string", "default": "mcp_client"},
            },
            "required": ["target_id", "correction"],
        },
    },
    {
        "name": "verify_file_receipt",
        "description": "Read a file inside allowed workspace roots and return a deterministic Disk-Equals-Truth receipt (exact bytes, lines, SHA-256).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative or absolute path inside allowed roots"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "epistemic_check",
        "description": "Audit a draft assistant reply against Disk-Equals-Truth rules and verified tool receipts (catches unread numbers, fake write claims, and promise-only tails).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user_text": {"type": "string", "description": "Original user prompt"},
                "draft_reply": {"type": "string", "description": "Candidate assistant reply to audit"},
                "evidence_gated": {"type": "boolean", "description": "True if the turn asked to check/read/verify disk state", "default": False},
                "receipts": {
                    "type": "array",
                    "description": "Optional list of verified receipts ({tool, ok, byte_count, line_count, sha256_short, result_text})",
                    "items": {"type": "object"},
                },
                "active_memories": {
                    "type": "array",
                    "description": "Optional list of verified active memory strings for Tier 2 semantic policy checking",
                    "items": {"type": "string"},
                },
                "semantic": {
                    "type": "boolean",
                    "description": "Enable Tier 2 Semantic Epistemic Critic via local OpenAI endpoint (default false)",
                    "default": False,
                },
                "llm_url": {
                    "type": "string",
                    "description": "Optional local OpenAI-compatible base URL for Tier 2 critic (default http://127.0.0.1:11455)",
                    "default": "http://127.0.0.1:11455",
                },
            },
            "required": ["user_text", "draft_reply"],
        },
    },
    {
        "name": "epistemic_fuse",
        "description": "Fuse continuous Subjective Logic (b, d, u, a) opinions or evidence counts with optional trust discounting and temporal decay. Returns 4-state decision (COMMIT|REFUTE|ABSTAIN_UNCERTAIN|CONFLICT_ESCALATE), conflict kappa, and fixed 28-byte binary wire frame.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "opinions": {
                    "type": "array",
                    "description": "List of opinion/evidence dicts ({belief, disbelief, uncertainty, base_rate?, receipt_hash?, positive?, negative?, prior_weight?, age_seconds?, half_life_seconds?, source_trust_belief?, source_trust_disbelief?})",
                    "items": {"type": "object"},
                },
                "min_belief": {"type": "number", "default": 0.75},
                "max_uncertainty": {"type": "number", "default": 0.25},
                "conflict_threshold": {"type": "number", "default": 0.35},
            },
            "required": ["opinions"],
        },
    },
    {
        "name": "memory_opinion",
        "description": "Inspect (get), reinforce via Cumulative Fusion (fuse), or scan for active epistemic contradictions (conflicts) on bi-temporal SQLite memory records.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["get", "fuse", "conflicts"], "default": "get"},
                "record_id": {"type": "string", "description": "Memory record ID (J-* or SF-*) for get/fuse"},
                "query": {"type": "string", "description": "Query string for action='conflicts'"},
                "positive": {"type": "number", "default": 0.0},
                "negative": {"type": "number", "default": 0.0},
                "prior_weight": {"type": "number", "default": 2.0},
                "receipt_hash": {"type": "string", "default": ""},
                "half_life_seconds": {"type": "number", "default": 0.0},
                "source_trust_belief": {"type": "number", "description": "Optional source trust belief in [0,1] for Jøsang trust discounting"},
                "threshold": {"type": "number", "default": 0.35},
            },
            "required": ["action"],
        },
    },
    {
        "name": "claim_upsert",
        "description": "Upsert a typed bi-temporal entity claim (entity_type, entity_key, predicate, value). Automatically performs Subjective Logic Cumulative Fusion on corroboration, bi-temporal superseding on state change, or conflict escalation in strict mode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_type": {"type": "string", "description": "Category such as dropdown, table, service, node, config, playbook"},
                "entity_key": {"type": "string", "description": "Canonical entity identifier"},
                "predicate": {"type": "string", "description": "Attribute/slot name on the entity"},
                "value": {"description": "Structured JSON value (scalar, list, or object)"},
                "namespace": {"type": "string", "default": "default"},
                "mode": {"type": "string", "enum": ["supersede", "conflict"], "default": "supersede"},
                "evidence_weight": {"type": "number", "default": 4.0},
                "receipt_hash": {"type": "string", "default": ""},
                "source": {"type": "string", "default": "mcp_client"},
                "half_life_seconds": {"type": "number", "default": 0.0},
            },
            "required": ["entity_type", "entity_key", "predicate", "value"],
        },
    },
    {
        "name": "claim_query",
        "description": "Query typed bi-temporal entity claims (opinion-weighted FTS5), inspect a complete entity schema, or run Turn-0 Dual-Layer Hybrid Preload (`claims` + verbatim bi-temporal memory) in <5 ms CPU.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["search", "inspect_entity", "hybrid"], "default": "hybrid"},
                "query": {"type": "string", "default": ""},
                "entity_key": {"type": "string", "default": ""},
                "namespace": {"type": "string"},
                "entity_type": {"type": "string"},
                "k": {"type": "integer", "default": 5},
                "include_inactive": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "repo_compile",
        "description": "Compile a repository inside allowed workspace roots into typed bi-temporal SQLite entity_claims + 4,096-bit Bitwise HDC fuzzy vectors + 64-byte DK-v2 Merkle root (0 MiB GPU VRAM, <500 ms).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Relative or absolute repo path inside allowed workspace roots", "default": "."},
                "namespace": {"type": "string", "description": "Optional Schema v2 namespace (default repo directory name)"},
            },
        },
    },
    {
        "name": "repo_query",
        "description": "Query a compiled repository world-model fusing exact SQLite FTS5 + 4,096-bit Bitwise HDC fuzzy recall (<2 ms CPU, 0 MiB VRAM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language, symbol, or typo-tolerant codebase query"},
                "namespace": {"type": "string"},
                "k": {"type": "integer", "default": 6},
                "use_hdc": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
    },
]


class EpistemicMemoryMCPServer:
    def __init__(self, db_path: Path, roots: dict[str, Path]):
        self.db_path = Path(db_path)
        self.store = MemoryStore(self.db_path)
        self.roots = {k: v.resolve() for k, v in roots.items()}
        self.gate = EpistemicCommitGate()

    def close(self) -> None:
        self.store.close()

    def _resolve_in_roots(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute():
            first_root = next(iter(self.roots.values()))
            p = (first_root / p).resolve()
        else:
            p = p.resolve()
        for root in self.roots.values():
            try:
                p.relative_to(root)
                return p
            except ValueError:
                continue
        raise PermissionError(f"Path outside allowed workspace roots: {raw_path}")

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_recall":
            hits = self.store.recall(
                str(args.get("query") or ""),
                k=int(args.get("k") or 5),
                include_inactive=bool(args.get("include_inactive", False)),
            )
            out_hits = []
            for h in hits:
                row = {
                    "id": h.id,
                    "status": h.status,
                    "valid_from": h.valid_from,
                    "score": round(h.score, 4),
                    "text": h.text,
                }
                op = self.store.get_opinion(h.id)
                if op is not None:
                    row["opinion"] = {
                        "b": op["belief"],
                        "d": op["disbelief"],
                        "u": op["uncertainty"],
                        "p": op["projected_probability"],
                        "decision": op["decision"],
                        "wire_hex": op["wire_hex"],
                    }
                out_hits.append(row)
            return {
                "ok": True,
                "count": len(out_hits),
                "hits": out_hits,
            }

        if name == "memory_record":
            text = str(args.get("text") or "").strip()
            if not text:
                raise ValueError("text is required")
            kind = str(args.get("kind") or "observation").lower()
            source = str(args.get("source") or "mcp_client")
            if kind == "semantic":
                fid = self.store.add_semantic_fact(text, category=str(args.get("category") or "general"), source=source)
                return {"ok": True, "id": fid, "kind": "semantic"}
            eid = f"J-{uuid.uuid4().hex[:8]}"
            self.store.add_event(event_id=eid, kind="observation", text=text, source=source)
            return {"ok": True, "id": eid, "kind": "observation"}

        if name == "memory_supersede":
            return self.store.supersede(
                target_id=str(args.get("target_id") or "").strip(),
                correction=str(args.get("correction") or "").strip(),
                transition=str(args.get("transition") or "SUPERSEDENCE").upper(),
                source=str(args.get("source") or "mcp_client"),
                reason=str(args.get("reason") or ""),
            )

        if name == "verify_file_receipt":
            import hashlib
            target = self._resolve_in_roots(str(args.get("path") or ""))
            rcpt = build_file_receipt("verify_file_receipt", {"path": str(target)}, target, self.roots)
            full_sha = hashlib.sha256(target.read_bytes()).hexdigest() if (rcpt.ok and target.is_file()) else ""
            out_rcpt: dict[str, Any] = {
                "ok": rcpt.ok,
                "resolved_path": rcpt.resolved_path,
                "root": rcpt.root_label,
                "byte_count": rcpt.byte_count,
                "line_count": rcpt.line_count,
                "sha256": full_sha,
                "sha256_short": rcpt.sha256_short,
                "preview": rcpt.result_text[:1500],
            }
            if rcpt.ok:
                op = EpistemicOpinion.dogmatic_true(receipt_hash=full_sha[:16])
                out_rcpt["opinion"] = {
                    "b": 1.0,
                    "d": 0.0,
                    "u": 0.0,
                    "decision": "COMMIT",
                    "wire_hex": op.pack_wire().hex(),
                }
            return out_rcpt

        if name == "epistemic_check":
            raw_rcpts = args.get("receipts") or []
            rcpts = [
                EvidenceReceipt(
                    tool=str(r.get("tool") or "tool"),
                    args=dict(r.get("args") or {}),
                    ok=bool(r.get("ok", True)),
                    result_text=str(r.get("result_text") or ""),
                    duration_ms=float(r.get("duration_ms") or 0.0),
                    byte_count=r.get("byte_count"),
                    line_count=r.get("line_count"),
                    sha256_short=r.get("sha256_short"),
                )
                for r in raw_rcpts
                if isinstance(r, dict)
            ]
            lane = TurnLane.EVIDENCE_GATED if bool(args.get("evidence_gated", False)) else TurnLane.FAST_CONVERSATIONAL
            active_mems = [str(x) for x in (args.get("active_memories") or []) if str(x).strip()]
            use_sem = bool(args.get("semantic", False))
            critic = SemanticEpistemicCritic(base_url=str(args.get("llm_url") or "http://127.0.0.1:11455")) if use_sem else None
            verdict, cv = evaluate_hybrid(
                self.gate,
                critic,
                user_text=str(args.get("user_text") or ""),
                draft_reply=str(args.get("draft_reply") or ""),
                lane=lane,
                receipts=rcpts,
                active_memories=active_mems,
            )
            return {
                "passed": verdict.passed,
                "action": verdict.action,
                "violations": verdict.violations,
                "cleaned_text": verdict.cleaned_text,
                "reprompt_instruction": verdict.reprompt_instruction,
                "semantic_critic": {
                    "invoked": cv.invoked,
                    "grounded": cv.grounded,
                    "violation_type": cv.violation_type,
                    "reason": cv.reason,
                    "elapsed_ms": cv.elapsed_ms,
                },
            }

        if name == "epistemic_fuse":
            raw_ops = args.get("opinions") or []
            parsed: list[EpistemicOpinion] = []
            for item in raw_ops:
                if not isinstance(item, dict):
                    continue
                rhash = str(item.get("receipt_hash") or "")
                base_r = float(item.get("base_rate", 0.5))
                if "positive" in item or "negative" in item:
                    op = EpistemicOpinion.from_evidence(
                        positive=float(item.get("positive", 0.0)),
                        negative=float(item.get("negative", 0.0)),
                        prior_weight=float(item.get("prior_weight", 2.0)),
                        base_rate=base_r,
                        receipt_hash=rhash,
                    )
                else:
                    b = float(item.get("belief", 0.0))
                    d = float(item.get("disbelief", 0.0))
                    u = float(item.get("uncertainty", max(0.0, 1.0 - b - d)))
                    op = EpistemicOpinion(b, d, u, base_rate=base_r, receipt_hash=rhash)
                if "source_trust_belief" in item and item["source_trust_belief"] is not None:
                    tb = float(item["source_trust_belief"])
                    td = float(item.get("source_trust_disbelief", 0.0))
                    tu = max(0.0, 1.0 - tb - td)
                    op = trust_discount(EpistemicOpinion(tb, td, tu), op)
                age_s = float(item.get("age_seconds", 0.0))
                hl_s = float(item.get("half_life_seconds", 0.0))
                if age_s > 0 and hl_s > 0:
                    op = temporal_decay(op, elapsed_seconds=age_s, half_life_seconds=hl_s)
                parsed.append(op)
            ev = evaluate_commit(
                parsed,
                min_belief=float(args.get("min_belief", 0.75)),
                max_uncertainty=float(args.get("max_uncertainty", 0.25)),
                conflict_threshold=float(args.get("conflict_threshold", 0.35)),
            )
            wire = ev.opinion.pack_wire()
            return {
                "ok": True,
                "input_count": len(parsed),
                "decision": ev.decision,
                "conflict": round(ev.conflict, 6),
                "reason": ev.reason,
                "opinion": {
                    "b": round(ev.opinion.belief, 6),
                    "d": round(ev.opinion.disbelief, 6),
                    "u": round(ev.opinion.uncertainty, 6),
                    "a": round(ev.opinion.base_rate, 6),
                    "p": round(ev.opinion.projected_probability, 6),
                    "receipt_hash": ev.opinion.receipt_hash,
                },
                "wire_hex": wire.hex(),
                "wire_bytes": len(wire),
            }

        if name == "memory_opinion":
            action = str(args.get("action") or "get").lower()
            if action == "get":
                rid = str(args.get("record_id") or "").strip()
                op = self.store.get_opinion(rid)
                return {"ok": True, "found": op is not None, "opinion": op}
            if action == "fuse":
                rid = str(args.get("record_id") or "").strip()
                if not rid:
                    raise ValueError("record_id is required for action='fuse'")
                st = None
                if args.get("source_trust_belief") is not None:
                    tb = float(args["source_trust_belief"])
                    st = EpistemicOpinion(tb, 0.0, max(0.0, 1.0 - tb))
                hl = float(args["half_life_seconds"]) if args.get("half_life_seconds") is not None else None
                res = self.store.fuse_evidence(
                    rid,
                    positive=float(args.get("positive", 0.0)),
                    negative=float(args.get("negative", 0.0)),
                    prior_weight=float(args.get("prior_weight", 2.0)),
                    receipt_hash=str(args.get("receipt_hash") or ""),
                    source_trust=st,
                    half_life_seconds=hl,
                )
                return {"ok": True, "opinion": res}
            if action == "conflicts":
                q = str(args.get("query") or "").strip()
                return self.store.detect_conflicts(q, threshold=float(args.get("threshold", 0.35)))
            raise ValueError(f"Unsupported memory_opinion action: {action}")

        if name == "claim_upsert":
            return self.store.upsert_claim(
                entity_type=str(args.get("entity_type") or ""),
                entity_key=str(args.get("entity_key") or ""),
                predicate=str(args.get("predicate") or ""),
                value=args.get("value"),
                namespace=str(args.get("namespace") or "default"),
                mode=str(args.get("mode") or "supersede"),
                evidence_weight=float(args.get("evidence_weight", 4.0)),
                receipt_hash=str(args.get("receipt_hash") or ""),
                source=str(args.get("source") or "mcp_client"),
                half_life_seconds=float(args.get("half_life_seconds", 0.0)),
            )

        if name == "claim_query":
            action = str(args.get("action") or "hybrid").lower()
            ns = str(args["namespace"]) if args.get("namespace") else None
            et = str(args["entity_type"]) if args.get("entity_type") else None
            k = int(args.get("k") or 5)
            inc = bool(args.get("include_inactive", False))
            if action == "inspect_entity":
                return self.store.inspect_entity(
                    str(args.get("entity_key") or ""),
                    namespace=ns or "default",
                    include_history=inc,
                )
            if action == "search":
                hits = self.store.query_claims(
                    str(args.get("query") or ""),
                    namespace=ns,
                    entity_type=et,
                    k=k,
                    include_inactive=inc,
                )
                return {"ok": True, "count": len(hits), "claims": hits}
            return self.store.recall_hybrid(
                str(args.get("query") or ""),
                namespace=ns,
                entity_type=et,
                k_claims=k,
                k_text=k,
                include_inactive=inc,
            )

        if name == "repo_compile":
            target = self._resolve_in_roots(str(args.get("repo_path") or "."))
            ns = str(args["namespace"]) if args.get("namespace") else None
            return compile_repo(target, self.db_path, namespace=ns)

        if name == "repo_query":
            ns = str(args["namespace"]) if args.get("namespace") else None
            return query_repo_hybrid(
                self.db_path,
                str(args.get("query") or ""),
                namespace=ns,
                k=int(args.get("k") or 6),
                use_hdc=bool(args.get("use_hdc", True)),
            )

        raise KeyError(f"Unknown MCP tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications have no id
        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                res = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": TOOL_SPECS}
            elif method == "tools/call":
                tname = str(params.get("name") or "")
                targs = params.get("arguments") or {}
                out = self.call_tool(tname, targs)
                res = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            if req_id is None:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        except Exception as exc:
            if req_id is None:
                return None
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}],
                        "isError": True,
                    },
                }
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}

    def serve_stdio(self) -> None:
        for stream in (sys.stdin, sys.stdout):
            reconf = getattr(stream, "reconfigure", None)
            if callable(reconf):
                try:
                    reconf(encoding="utf-8")
                except Exception:
                    pass
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_request(req)
            if resp is not None:
                payload = json.dumps(resp, ensure_ascii=False) + "\n"
                try:
                    sys.stdout.write(payload)
                except UnicodeEncodeError:
                    sys.stdout.write(json.dumps(resp, ensure_ascii=True) + "\n")
                sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description="Deadkey Standalone MCP Server (Bi-Temporal Memory + Epistemic Gate)")
    ap.add_argument("--db", default="./cartridges/default/data/memory.db", help="Path to SQLite bi-temporal memory DB")
    ap.add_argument("--root", action="append", default=[], help="Allowed workspace root for verify_file_receipt (repeatable)")
    args = ap.parse_args()

    roots_list = [Path(r) for r in args.root] if args.root else [Path.cwd()]
    roots = {f"root_{i}": p for i, p in enumerate(roots_list)}
    srv = EpistemicMemoryMCPServer(Path(args.db), roots)
    try:
        srv.serve_stdio()
    finally:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
