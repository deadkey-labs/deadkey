"""Event-Driven Dual-Store Memory Engine (SQLite WAL + FTS5 + Bi-Temporal Facts).

Preserves Deadkey's immutable append-only `ledger.jsonl` spine while eliminating:
- 12.2 MB flat-file scanning & Windows msvcrt lock races
- 6.26 MB full-dump `shadow_weights.jsonl` bloat
- Stale belief leakage (every fact has `valid_from` / `valid_to` / `status`)
- Per-turn 5,000-token static prompt bloat (replaced by <=1,200-token pinned core blocks
  + sub-5ms FTS5/entity event-driven salience recall).
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS ledger_events (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence TEXT NOT NULL,
    entry TEXT NOT NULL,
    target_id TEXT,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    superseded_by TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS ledger_fts USING fts5(
    id UNINDEXED,
    entry,
    source UNINDEXED,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS semantic_facts (
    id TEXT PRIMARY KEY,
    fact TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    valid_from TEXT,
    valid_to TEXT,
    evidence_ids TEXT DEFAULT '[]'
);

CREATE VIRTUAL TABLE IF NOT EXISTS semantic_fts USING fts5(
    id UNINDEXED,
    fact,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    state TEXT NOT NULL,
    why_open TEXT,
    next_step TEXT,
    journal_ids TEXT DEFAULT '[]',
    updated_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS tendencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    text TEXT NOT NULL,
    evidence TEXT
);

CREATE TABLE IF NOT EXISTS outcomes (
    turn_id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    asked TEXT,
    attempted TEXT,
    tools_json TEXT,
    worked INTEGER,
    reaction TEXT,
    guard_fired INTEGER DEFAULT 0,
    guard_check TEXT
);

CREATE TABLE IF NOT EXISTS core_blocks (
    block_key TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS changelog (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    author TEXT NOT NULL,
    action TEXT NOT NULL,
    artifact TEXT NOT NULL,
    verified_by TEXT,
    note TEXT
);

CREATE TABLE IF NOT EXISTS retrieval_stats (
    entry_id TEXT PRIMARY KEY,
    presentations INTEGER DEFAULT 0,
    active_recalls INTEGER DEFAULT 0,
    weight REAL DEFAULT 1.0,
    last_active_ts REAL
);

CREATE TABLE IF NOT EXISTS memory_vectors (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS epistemic_opinions (
    record_id TEXT PRIMARY KEY,
    belief REAL NOT NULL,
    disbelief REAL NOT NULL,
    uncertainty REAL NOT NULL,
    base_rate REAL NOT NULL DEFAULT 0.5,
    receipt_hash TEXT DEFAULT '',
    half_life_seconds REAL NOT NULL DEFAULT 0.0,
    updated_ts REAL NOT NULL,
    wire_frame BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_claims (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    entity_type TEXT NOT NULL,
    entity_key TEXT NOT NULL,
    predicate TEXT NOT NULL,
    value_json TEXT NOT NULL,
    value_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    superseded_by TEXT,
    obs_count INTEGER NOT NULL DEFAULT 1,
    belief REAL NOT NULL DEFAULT 0.666667,
    disbelief REAL NOT NULL DEFAULT 0.0,
    uncertainty REAL NOT NULL DEFAULT 0.333333,
    base_rate REAL NOT NULL DEFAULT 0.5,
    conflict_kappa REAL NOT NULL DEFAULT 0.0,
    receipt_hash TEXT DEFAULT '',
    source TEXT NOT NULL DEFAULT 'live',
    half_life_seconds REAL NOT NULL DEFAULT 0.0,
    updated_ts REAL NOT NULL,
    wire_frame BLOB NOT NULL,
    search_text TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS entity_claims_fts USING fts5(
    id UNINDEXED,
    namespace UNINDEXED,
    entity_type UNINDEXED,
    entity_key,
    predicate,
    search_text,
    tokenize='porter unicode61'
);

CREATE INDEX IF NOT EXISTS idx_ec_slot
    ON entity_claims(namespace, entity_type, entity_key, predicate, status);
"""


@dataclass(frozen=True)
class RecallHit:
    id: str
    kind: str  # "journal" | "semantic"
    text: str
    status: str
    valid_from: str
    valid_to: Optional[str]
    superseded_by: Optional[str]
    source: str
    confidence: str
    score: float


class MemoryStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA busy_timeout = 10000;")
            self.conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def pinned_core_prompt(self, max_tokens: int = 1200) -> str:
        """Letta-style frozen core blocks (pinned once per session -> high KV cache hit rate)."""
        order = ("identity", "human", "self_model", "active_threads")
        parts: list[str] = []
        used_chars = 0
        max_chars = max_tokens * 4
        with self._lock:
            for key in order:
                row = self.conn.execute(
                    "SELECT content FROM core_blocks WHERE block_key = ?", (key,)
                ).fetchone()
                if not row or not row["content"].strip():
                    continue
                block = f"## {key}\n{row['content'].strip()}\n"
                if used_chars + len(block) > max_chars:
                    room = max_chars - used_chars
                    if room > 120:
                        parts.append(block[:room - 4] + "...\n")
                    break
                parts.append(block)
                used_chars += len(block)
        return "\n".join(parts)

    def recall(
        self,
        query: str,
        k: int = 5,
        include_inactive: bool = False,
        query_vec: Optional[list[float]] = None,
    ) -> list[RecallHit]:
        """Sub-8ms Hybrid Bi-Temporal Recall (FTS5 BM25 + 768-d Semantic Vector RRF, 0 MiB GPU VRAM)."""
        tokens = re.findall(r"[a-zA-Z0-9_]{2,}", query or "")
        fts_hits: list[RecallHit] = []

        if tokens:
            fts_query = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens[:10]))
            sql_j = """
                SELECT l.id, l.entry, l.status, l.valid_from, l.valid_to, l.superseded_by,
                       l.source, l.confidence, bm25(ledger_fts) AS rank
                FROM ledger_fts
                JOIN ledger_events l ON l.id = ledger_fts.id
                WHERE ledger_fts MATCH ? AND l.event_type = 'OBSERVATION'
            """
            if not include_inactive:
                sql_j += " AND l.status IN ('ACTIVE', 'CONFIRMED')"
            sql_j += " ORDER BY rank LIMIT ?"
            with self._lock:
                for r in self.conn.execute(sql_j, (fts_query, max(k * 2, 10))):
                    fts_hits.append(RecallHit(
                        id=r["id"], kind="journal", text=r["entry"], status=r["status"],
                        valid_from=r["valid_from"], valid_to=r["valid_to"],
                        superseded_by=r["superseded_by"], source=r["source"],
                        confidence=r["confidence"], score=round(-float(r["rank"]), 4),
                    ))

                sql_s = """
                    SELECT s.id, s.fact, s.status, s.valid_from, s.valid_to, bm25(semantic_fts) AS rank
                    FROM semantic_fts
                    JOIN semantic_facts s ON s.id = semantic_fts.id
                    WHERE semantic_fts MATCH ?
                """
                if not include_inactive:
                    sql_s += " AND s.status = 'ACTIVE'"
                sql_s += " ORDER BY rank LIMIT ?"
                for r in self.conn.execute(sql_s, (fts_query, max(k * 2, 10))):
                    fts_hits.append(RecallHit(
                        id=r["id"], kind="semantic", text=r["fact"], status=r["status"],
                        valid_from=r["valid_from"] or "", valid_to=r["valid_to"],
                        superseded_by=None, source="semantic", confidence="high",
                        score=round(-float(r["rank"]), 4),
                    ))
            fts_hits.sort(key=lambda h: h.score, reverse=True)

        # If no semantic query vector supplied (or vector table empty), return pure FTS5 fast path
        if not query_vec:
            return fts_hits[:k]

        vec_hits = self._vector_recall(query_vec, k=max(k * 2, 12), include_inactive=include_inactive)
        if not vec_hits:
            return fts_hits[:k]

        # Reciprocal Rank Fusion (RRF): blends exact keyword BM25 + conceptual cosine similarity!
        by_id: dict[str, RecallHit] = {}
        rrf_scores: dict[str, float] = {}
        for rank, h in enumerate(fts_hits, 1):
            by_id[h.id] = h
            rrf_scores[h.id] = rrf_scores.get(h.id, 0.0) + 1.0 / (40.0 + rank)
        for rank, (h, cos_sim) in enumerate(vec_hits, 1):
            if cos_sim < 0.38:
                continue
            by_id.setdefault(h.id, h)
            rrf_scores[h.id] = rrf_scores.get(h.id, 0.0) + (1.35 * cos_sim) / (40.0 + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:k]
        out: list[RecallHit] = []
        for i in ranked_ids:
            h = by_id[i]
            out.append(RecallHit(
                id=h.id, kind=h.kind, text=h.text, status=h.status,
                valid_from=h.valid_from, valid_to=h.valid_to,
                superseded_by=h.superseded_by, source=h.source,
                confidence=h.confidence, score=round(rrf_scores[i] * 100.0, 3),
            ))
        return out

    def _vector_recall(
        self,
        query_vec: list[float],
        *,
        k: int = 12,
        include_inactive: bool = False,
    ) -> list[tuple[RecallHit, float]]:
        import numpy as np
        with self._lock:
            rows = self.conn.execute("SELECT id, kind, dim, vec FROM memory_vectors").fetchall()
        if not rows:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q_dim = q.shape[0]
        scored: list[tuple[float, str, str]] = []
        for r in rows:
            if r["dim"] != q_dim:
                continue
            v = np.frombuffer(r["vec"], dtype=np.float32)
            sim = float(np.dot(q, v))
            scored.append((sim, r["id"], r["kind"]))
        scored.sort(key=lambda x: x[0], reverse=True)

        out: list[tuple[RecallHit, float]] = []
        with self._lock:
            for sim, item_id, kind in scored[: k * 2]:
                if kind == "journal":
                    r = self.conn.execute(
                        "SELECT id, entry, status, valid_from, valid_to, superseded_by, source, confidence FROM ledger_events WHERE id = ?",
                        (item_id,),
                    ).fetchone()
                    if not r or (not include_inactive and r["status"] not in ("ACTIVE", "CONFIRMED")):
                        continue
                    out.append((RecallHit(
                        id=r["id"], kind="journal", text=r["entry"], status=r["status"],
                        valid_from=r["valid_from"], valid_to=r["valid_to"],
                        superseded_by=r["superseded_by"], source=r["source"],
                        confidence=r["confidence"], score=round(sim, 4),
                    ), sim))
                else:
                    r = self.conn.execute(
                        "SELECT id, fact, status, valid_from, valid_to FROM semantic_facts WHERE id = ?",
                        (item_id,),
                    ).fetchone()
                    if not r or (not include_inactive and r["status"] != "ACTIVE"):
                        continue
                    out.append((RecallHit(
                        id=r["id"], kind="semantic", text=r["fact"], status=r["status"],
                        valid_from=r["valid_from"] or "", valid_to=r["valid_to"],
                        superseded_by=None, source="semantic", confidence="high", score=round(sim, 4),
                    ), sim))
                if len(out) >= k:
                    break
        return out

    def upsert_vector(self, item_id: str, kind: str, vec: list[float]) -> None:
        import numpy as np
        arr = np.asarray(vec, dtype=np.float32)
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO memory_vectors (id, kind, dim, vec) VALUES (?, ?, ?, ?)",
                (item_id, kind, int(arr.shape[0]), arr.tobytes()),
            )
            self.conn.commit()

    def index_missing_vectors(self, embedder: Any, batch_size: int = 32) -> int:
        """Backfills 768-d semantic embeddings for all unindexed active ledger & semantic rows (0 MiB GPU VRAM)."""
        if not embedder or not getattr(embedder, "ready", False):
            return 0
        with self._lock:
            existing = {r[0] for r in self.conn.execute("SELECT id FROM memory_vectors").fetchall()}
            j_rows = self.conn.execute(
                "SELECT id, entry FROM ledger_events WHERE event_type = 'OBSERVATION' AND status IN ('ACTIVE', 'CONFIRMED')"
            ).fetchall()
            s_rows = self.conn.execute(
                "SELECT id, fact FROM semantic_facts WHERE status = 'ACTIVE'"
            ).fetchall()

        todo: list[tuple[str, str, str]] = []
        for r in j_rows:
            if r["id"] not in existing and (r["entry"] or "").strip():
                todo.append((r["id"], "journal", r["entry"]))
        for r in s_rows:
            if r["id"] not in existing and (r["fact"] or "").strip():
                todo.append((r["id"], "semantic", r["fact"]))

        indexed = 0
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            vecs = embedder.embed_batch([b[2] for b in batch], prefix="search_document: ")
            for (item_id, kind, _txt), vec in zip(batch, vecs):
                self.upsert_vector(item_id, kind, vec)
                indexed += 1
        return indexed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            def _c(tbl: str, where: str = "") -> int:
                q = f"SELECT COUNT(*) FROM {tbl}" + (f" WHERE {where}" if where else "")
                return int(self.conn.execute(q).fetchone()[0])

            return {
                "ledger_total": _c("ledger_events"),
                "observations_active": _c("ledger_events", "event_type='OBSERVATION' AND status IN ('ACTIVE','CONFIRMED')"),
                "observations_inactive": _c("ledger_events", "event_type='OBSERVATION' AND status IN ('SUPERSEDED','DISPROVED')"),
                "transitions": _c("ledger_events", "event_type!='OBSERVATION'"),
                "semantic_active": _c("semantic_facts", "status='ACTIVE'"),
                "semantic_retired": _c("semantic_facts", "status IN ('RETIRED','SUPERSEDED','DISPROVED')"),
                "threads_total": _c("threads"),
                "tendencies": _c("tendencies"),
                "outcomes": _c("outcomes"),
                "changelog": _c("changelog"),
                "core_blocks": _c("core_blocks"),
                "retrieval_stats": _c("retrieval_stats"),
                "epistemic_opinions": _c("epistemic_opinions"),
                "entity_claims_active": _c("entity_claims", "status='ACTIVE'"),
                "entity_claims_superseded": _c("entity_claims", "status IN ('SUPERSEDED','DISPROVED','CONFLICT')"),
            }

    # ---- Non-Boolean Subjective Logic Opinions (b, d, u, a) + 28-Byte Wire ----
    def set_opinion(
        self,
        record_id: str,
        opinion: Any,
        *,
        half_life_seconds: float = 0.0,
        updated_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Persist a Subjective Logic EpistemicOpinion + 28-byte binary wire frame for a record."""
        from .epistemic_algebra import EpistemicOpinion, evaluate_commit

        if not isinstance(opinion, EpistemicOpinion):
            raise TypeError("opinion must be an EpistemicOpinion")
        rid = (record_id or "").strip()
        if not rid:
            raise ValueError("record_id is required")
        now = float(updated_ts) if updated_ts is not None else time.time()
        wire = opinion.pack_wire()
        with self._lock:
            self.conn.execute(
                """INSERT INTO epistemic_opinions
                   (record_id, belief, disbelief, uncertainty, base_rate, receipt_hash, half_life_seconds, updated_ts, wire_frame)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(record_id) DO UPDATE SET
                     belief = excluded.belief,
                     disbelief = excluded.disbelief,
                     uncertainty = excluded.uncertainty,
                     base_rate = excluded.base_rate,
                     receipt_hash = excluded.receipt_hash,
                     half_life_seconds = excluded.half_life_seconds,
                     updated_ts = excluded.updated_ts,
                     wire_frame = excluded.wire_frame""",
                (
                    rid,
                    opinion.belief,
                    opinion.disbelief,
                    opinion.uncertainty,
                    opinion.base_rate,
                    opinion.receipt_hash,
                    max(0.0, float(half_life_seconds)),
                    now,
                    wire,
                ),
            )
            self.conn.commit()
        ev = evaluate_commit([opinion])
        return {
            "record_id": rid,
            "belief": round(opinion.belief, 6),
            "disbelief": round(opinion.disbelief, 6),
            "uncertainty": round(opinion.uncertainty, 6),
            "base_rate": round(opinion.base_rate, 6),
            "projected_probability": round(opinion.projected_probability, 6),
            "decision": ev.decision,
            "reason": ev.reason,
            "receipt_hash": opinion.receipt_hash,
            "half_life_seconds": max(0.0, float(half_life_seconds)),
            "elapsed_seconds": 0.0,
            "wire_hex": wire.hex(),
            "wire_bytes": len(wire),
        }

    def get_opinion(self, record_id: str, *, now_ts: Optional[float] = None) -> Optional[dict[str, Any]]:
        """Retrieve a record's Subjective Logic opinion with live temporal decay applied."""
        from .epistemic_algebra import EpistemicOpinion, evaluate_commit, temporal_decay

        rid = (record_id or "").strip()
        if not rid:
            return None
        with self._lock:
            row = self.conn.execute(
                """SELECT record_id, belief, disbelief, uncertainty, base_rate,
                          receipt_hash, half_life_seconds, updated_ts
                   FROM epistemic_opinions WHERE record_id = ?""",
                (rid,),
            ).fetchone()
        if not row:
            return None
        now = float(now_ts) if now_ts is not None else time.time()
        elapsed = max(0.0, now - float(row["updated_ts"]))
        base_op = EpistemicOpinion(
            belief=float(row["belief"]),
            disbelief=float(row["disbelief"]),
            uncertainty=float(row["uncertainty"]),
            base_rate=float(row["base_rate"]),
            receipt_hash=str(row["receipt_hash"] or ""),
            timestamp_ms=int(float(row["updated_ts"]) * 1000),
        )
        hl = float(row["half_life_seconds"] or 0.0)
        live_op = temporal_decay(base_op, elapsed_seconds=elapsed, half_life_seconds=hl) if (hl > 0 and elapsed > 0) else base_op
        wire = live_op.pack_wire()
        ev = evaluate_commit([live_op])
        return {
            "record_id": rid,
            "belief": round(live_op.belief, 6),
            "disbelief": round(live_op.disbelief, 6),
            "uncertainty": round(live_op.uncertainty, 6),
            "base_rate": round(live_op.base_rate, 6),
            "projected_probability": round(live_op.projected_probability, 6),
            "decision": ev.decision,
            "reason": ev.reason,
            "receipt_hash": live_op.receipt_hash,
            "half_life_seconds": hl,
            "elapsed_seconds": round(elapsed, 3),
            "wire_hex": wire.hex(),
            "wire_bytes": len(wire),
        }

    def fuse_evidence(
        self,
        record_id: str,
        *,
        positive: float = 0.0,
        negative: float = 0.0,
        prior_weight: float = 2.0,
        base_rate: float = 0.5,
        receipt_hash: str = "",
        source_trust: Any = None,
        half_life_seconds: Optional[float] = None,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Cumulatively fuse new (optionally trust-discounted) evidence into a record's opinion."""
        from .epistemic_algebra import EpistemicOpinion, conflict_score, cumulative_fuse, trust_discount

        now = float(now_ts) if now_ts is not None else time.time()
        incoming = EpistemicOpinion.from_evidence(
            positive=float(positive),
            negative=float(negative),
            prior_weight=float(prior_weight),
            base_rate=float(base_rate),
            receipt_hash=receipt_hash,
            timestamp_ms=int(now * 1000),
        )
        if source_trust is not None:
            incoming = trust_discount(source_trust, incoming)

        prior_dict = self.get_opinion(record_id, now_ts=now)
        conflict_prior = 0.0
        if prior_dict is not None:
            prior_op = EpistemicOpinion(
                belief=prior_dict["belief"],
                disbelief=prior_dict["disbelief"],
                uncertainty=prior_dict["uncertainty"],
                base_rate=prior_dict["base_rate"],
                receipt_hash=prior_dict["receipt_hash"],
                timestamp_ms=int(now * 1000),
            )
            conflict_prior = conflict_score(prior_op, incoming)
            fused = cumulative_fuse(prior_op, incoming)
            hl = float(half_life_seconds) if half_life_seconds is not None else float(prior_dict["half_life_seconds"])
        else:
            fused = incoming
            hl = float(half_life_seconds) if half_life_seconds is not None else 0.0

        saved = self.set_opinion(record_id, fused, half_life_seconds=hl, updated_ts=now)
        saved["conflict_with_prior"] = round(conflict_prior, 6)
        return saved

    def detect_conflicts(
        self,
        query: str,
        *,
        k: int = 8,
        threshold: float = 0.35,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Scan recalled active memories for continuous epistemic conflicts (kappa >= threshold)."""
        from .epistemic_algebra import EpistemicOpinion, conflict_score

        hits = self.recall(query, k=k, include_inactive=False)
        items: list[tuple[RecallHit, EpistemicOpinion]] = []
        for h in hits:
            op_d = self.get_opinion(h.id, now_ts=now_ts)
            if op_d is not None:
                op = EpistemicOpinion(
                    belief=op_d["belief"],
                    disbelief=op_d["disbelief"],
                    uncertainty=op_d["uncertainty"],
                    base_rate=op_d["base_rate"],
                    receipt_hash=op_d["receipt_hash"],
                )
                items.append((h, op))

        conflicts = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                h1, o1 = items[i]
                h2, o2 = items[j]
                kap = conflict_score(o1, o2)
                if kap >= threshold:
                    conflicts.append({
                        "id_a": h1.id,
                        "text_a": h1.text[:160],
                        "id_b": h2.id,
                        "text_b": h2.text[:160],
                        "conflict_kappa": round(kap, 6),
                    })
        return {
            "ok": True,
            "query": query,
            "records_recalled": len(hits),
            "records_with_opinions": len(items),
            "conflict_count": len(conflicts),
            "decision": "CONFLICT_ESCALATE" if conflicts else "CONSISTENT",
            "conflicts": conflicts,
        }

    # ---- Thread-Safe Live Memory Writes (Journal, Semantic Facts, Threads, Outcomes) ----
    def add_event(
        self,
        *,
        event_id: str,
        kind: str,
        text: str,
        status: str = "ACTIVE",
        valid_from: Optional[str] = None,
        source: str = "live_turn",
        confidence: str = "high",
    ) -> str:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        vf = valid_from or time.strftime("%Y-%m-%d")
        etype = "OBSERVATION" if kind in ("journal", "observation") else kind.upper()
        with self._lock:
            self.conn.execute(
                """INSERT OR REPLACE INTO ledger_events
                   (id, timestamp, event_type, source, confidence, entry, status, valid_from)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (event_id, ts, etype, source, confidence, text, status.upper(), vf),
            )
            self.conn.execute("DELETE FROM ledger_fts WHERE id = ?", (event_id,))
            self.conn.execute(
                "INSERT INTO ledger_fts (id, entry, source) VALUES (?, ?, ?)",
                (event_id, text, source),
            )
            self.conn.commit()
        return event_id

    def add_semantic_fact(self, fact: str, *, category: str = "general", source: str = "live") -> str:
        import uuid
        clean = (fact or "").strip()
        with self._lock:
            existing = self.conn.execute(
                "SELECT id FROM semantic_facts WHERE fact = ? AND status = 'ACTIVE'", (clean,)
            ).fetchone()
            if existing:
                return str(existing["id"])
            fid = f"SF-{uuid.uuid4().hex[:10]}"
            vf = time.strftime("%Y-%m-%d")
            self.conn.execute(
                """INSERT INTO semantic_facts (id, fact, status, valid_from, evidence_ids)
                   VALUES (?, ?, 'ACTIVE', ?, ?)""",
                (fid, clean, vf, json.dumps([f"{category}:{source}"])),
            )
            self.conn.execute("INSERT INTO semantic_fts (id, fact) VALUES (?, ?)", (fid, clean))
            self.conn.commit()
        return fid

    def supersede(
        self,
        *,
        target_id: str,
        correction: str,
        transition: str = "SUPERSEDENCE",
        source: str = "live",
        reason: str = "",
    ) -> dict[str, Any]:
        """Bi-temporally retire an active observation (`ledger_events`) OR semantic fact (`semantic_facts`)
        and write both an immutable transition audit row and an active replacement truth."""
        import uuid
        tid = (target_id or "").strip()
        corr = (correction or "").strip()
        trans = (transition or "SUPERSEDENCE").strip().upper()
        if trans not in ("SUPERSEDENCE", "DISPROVAL"):
            trans = "SUPERSEDENCE"
        if not tid or not corr:
            raise ValueError("target_id and correction are required")

        new_status = "DISPROVED" if trans == "DISPROVAL" else "SUPERSEDED"
        trans_id = f"T-{uuid.uuid4().hex[:8]}"
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        today = time.strftime("%Y-%m-%d")
        prov = f"{source} ({reason.strip()})" if reason and reason.strip() else source

        with self._lock:
            led_row = self.conn.execute(
                "SELECT id, status FROM ledger_events WHERE id = ?", (tid,)
            ).fetchone()
            sem_row = self.conn.execute(
                "SELECT id, status, evidence_ids FROM semantic_facts WHERE id = ?", (tid,)
            ).fetchone()
            if not led_row and not sem_row:
                raise KeyError(f"Unknown memory target_id: {tid}")

            if sem_row:
                retired_table = "semantic_facts"
                new_id = f"SF-{uuid.uuid4().hex[:10]}"
                self.conn.execute(
                    "UPDATE semantic_facts SET status = ?, valid_to = ? WHERE id = ?",
                    (new_status, today, tid),
                )
                self.conn.execute(
                    """INSERT INTO semantic_facts (id, fact, status, valid_from, evidence_ids)
                       VALUES (?, ?, 'ACTIVE', ?, ?)""",
                    (new_id, corr, today, json.dumps([f"superseded:{tid}", f"source:{prov}"])),
                )
                self.conn.execute("INSERT INTO semantic_fts (id, fact) VALUES (?, ?)", (new_id, corr))
            else:
                retired_table = "ledger_events"
                new_id = f"J-{uuid.uuid4().hex[:8]}"
                self.conn.execute(
                    "UPDATE ledger_events SET status = ?, valid_to = ?, superseded_by = ? WHERE id = ?",
                    (new_status, today, new_id, tid),
                )
                self.conn.execute(
                    """INSERT INTO ledger_events
                       (id, timestamp, event_type, source, confidence, entry, status, valid_from, target_id)
                       VALUES (?, ?, 'OBSERVATION', ?, 'high', ?, 'ACTIVE', ?, ?)""",
                    (new_id, ts, prov, corr, today, tid),
                )
                self.conn.execute("DELETE FROM ledger_fts WHERE id = ?", (new_id,))
                self.conn.execute(
                    "INSERT INTO ledger_fts (id, entry, source) VALUES (?, ?, ?)",
                    (new_id, corr, prov),
                )

            # Immutable transition audit record in ledger_events for BOTH tables
            self.conn.execute(
                """INSERT INTO ledger_events
                   (id, timestamp, event_type, source, confidence, entry, status, valid_from, target_id)
                   VALUES (?, ?, ?, ?, 'high', ?, 'ACTIVE', ?, ?)""",
                (trans_id, ts, trans, prov, corr, today, tid),
            )
            self.conn.commit()

        return {
            "ok": True,
            "transition": trans,
            "retired_id": tid,
            "retired_status": new_status,
            "retired_table": retired_table,
            "transition_id": trans_id,
            "new_id": new_id,
        }

    def list_semantic_facts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, fact, status, valid_from, evidence_ids FROM semantic_facts WHERE status = 'ACTIVE' ORDER BY rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            ev = []
            try:
                ev = json.loads(r["evidence_ids"] or "[]")
            except Exception:
                pass
            cat = ev[0].split(":")[0] if ev and ":" in str(ev[0]) else "semantic"
            out.append({"id": r["id"], "category": cat, "text": r["fact"], "valid_from": r["valid_from"]})
        return out

    def list_threads(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, title, state, why_open, next_step, updated_ts FROM threads ORDER BY updated_ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"], "title": r["title"], "status": r["state"],
                "notes": r["why_open"] or r["next_step"] or "", "updated_ts": r["updated_ts"],
            }
            for r in rows
        ]

    def upsert_thread(self, *, title: str, notes: str = "", status: str = "open") -> str:
        import uuid
        with self._lock:
            row = self.conn.execute("SELECT id FROM threads WHERE LOWER(title) = LOWER(?)", (title.strip(),)).fetchone()
            tid = str(row["id"]) if row else f"T-{uuid.uuid4().hex[:10]}"
            now = time.time()
            self.conn.execute(
                """INSERT INTO threads (id, title, state, why_open, next_step, updated_ts)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     title = excluded.title,
                     state = excluded.state,
                     why_open = excluded.why_open,
                     next_step = excluded.next_step,
                     updated_ts = excluded.updated_ts""",
                (tid, title.strip(), status.lower(), notes[:400], notes[:400], now),
            )
            self.conn.commit()
        return tid

    def record_outcome(
        self,
        *,
        turn_id: str,
        asked: str,
        attempted: str,
        tools: list[str],
        worked: bool,
        guard_fired: bool = False,
        guard_check: str = "",
    ) -> None:
        with self._lock:
            self.conn.execute(
                """INSERT OR REPLACE INTO outcomes
                   (turn_id, ts, asked, attempted, tools_json, worked, reaction, guard_fired, guard_check)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    turn_id, time.time(), (asked or "")[:500], (attempted or "")[:500],
                    json.dumps(tools), 1 if worked else 0,
                    "verified" if worked else "guard_held", 1 if guard_fired else 0, guard_check[:120],
                ),
            )
            self.conn.commit()

    # ---- Deadkey Schema v2: Typed Bi-Temporal Entity Claims & Turn-0 Hybrid Preload ----
    def upsert_claim(
        self,
        *,
        entity_type: str,
        entity_key: str,
        predicate: str,
        value: Any,
        namespace: str = "default",
        mode: str = "supersede",
        evidence_weight: float = 4.0,
        receipt_hash: str = "",
        source: str = "live",
        valid_from: Optional[str] = None,
        half_life_seconds: float = 0.0,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Insert, corroborate (Cumulative Fusion), supersede, or flag conflict on a typed entity slot."""
        import hashlib
        import uuid
        from .epistemic_algebra import (
            EpistemicOpinion,
            conflict_score,
            cumulative_fuse,
            evaluate_commit,
        )

        ns = (namespace or "default").strip() or "default"
        etype = (entity_type or "").strip().lower()
        ekey = (entity_key or "").strip()
        pred = (predicate or "").strip()
        if not etype or not ekey or not pred:
            raise ValueError("entity_type, entity_key, and predicate are required")

        val_json = json.dumps(value, ensure_ascii=False, sort_keys=True)
        val_hash = hashlib.sha256(val_json.encode("utf-8")).hexdigest()[:16]
        now = float(now_ts) if now_ts is not None else time.time()
        vf = valid_from or time.strftime("%Y-%m-%d", time.gmtime(now))
        ts_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
        incoming_op = EpistemicOpinion.from_evidence(
            positive=max(0.1, float(evidence_weight)),
            negative=0.0,
            receipt_hash=receipt_hash,
            timestamp_ms=int(now * 1000),
        )
        val_preview = value if isinstance(value, str) else val_json
        search_text = f"[{etype} | {ekey}] {pred}: {val_preview}"[:4000]

        with self._lock:
            existing = self.conn.execute(
                """SELECT id, value_hash, obs_count, belief, disbelief, uncertainty, base_rate,
                          receipt_hash, half_life_seconds, updated_ts
                   FROM entity_claims
                   WHERE namespace = ? AND entity_type = ? AND entity_key = ? AND predicate = ?
                     AND status = 'ACTIVE'
                   ORDER BY updated_ts DESC LIMIT 1""",
                (ns, etype, ekey, pred),
            ).fetchone()

            if existing and str(existing["value_hash"]) == val_hash:
                # Corroborating observation -> Automatic Subjective Logic Cumulative Fusion (u -> 0!)
                cid = str(existing["id"])
                prior_op = EpistemicOpinion(
                    belief=float(existing["belief"]),
                    disbelief=float(existing["disbelief"]),
                    uncertainty=float(existing["uncertainty"]),
                    base_rate=float(existing["base_rate"]),
                    receipt_hash=str(existing["receipt_hash"] or ""),
                    timestamp_ms=int(float(existing["updated_ts"]) * 1000),
                )
                fused = cumulative_fuse(prior_op, incoming_op)
                obs_n = int(existing["obs_count"]) + 1
                hl = float(half_life_seconds) if half_life_seconds > 0 else float(existing["half_life_seconds"] or 0.0)
                wire = fused.pack_wire()
                self.conn.execute(
                    """UPDATE entity_claims
                       SET obs_count = ?, belief = ?, disbelief = ?, uncertainty = ?, base_rate = ?,
                           receipt_hash = ?, half_life_seconds = ?, updated_ts = ?, wire_frame = ?, source = ?
                       WHERE id = ?""",
                    (obs_n, fused.belief, fused.disbelief, fused.uncertainty, fused.base_rate,
                     fused.receipt_hash, hl, now, wire, source, cid),
                )
                self.conn.commit()
                ev = evaluate_commit([fused])
                return {
                    "ok": True,
                    "action": "corroborated",
                    "id": cid,
                    "status": "ACTIVE",
                    "obs_count": obs_n,
                    "conflict_kappa": 0.0,
                    "decision": ev.decision,
                    "opinion": {
                        "b": round(fused.belief, 6),
                        "d": round(fused.disbelief, 6),
                        "u": round(fused.uncertainty, 6),
                        "p": round(fused.projected_probability, 6),
                    },
                    "wire_hex": wire.hex(),
                }

            cid = f"EC-{uuid.uuid4().hex[:10]}"
            conflict_k = 0.0
            retired_id: Optional[str] = None
            new_status = "ACTIVE"
            action = "inserted"

            if existing:
                prior_op = EpistemicOpinion(
                    belief=float(existing["belief"]),
                    disbelief=float(existing["disbelief"]),
                    uncertainty=float(existing["uncertainty"]),
                    base_rate=float(existing["base_rate"]),
                    receipt_hash=str(existing["receipt_hash"] or ""),
                )
                # Opposing value on same slot -> compute conflict against prior belief
                refute_proxy = EpistemicOpinion(
                    belief=0.0,
                    disbelief=incoming_op.belief,
                    uncertainty=1.0 - incoming_op.belief,
                )
                conflict_k = conflict_score(prior_op, refute_proxy)
                if (mode or "supersede").lower() == "conflict":
                    new_status = "CONFLICT"
                    action = "conflict_flagged"
                else:
                    retired_id = str(existing["id"])
                    action = "superseded"
                    self.conn.execute(
                        "UPDATE entity_claims SET status = 'SUPERSEDED', valid_to = ?, superseded_by = ? WHERE id = ?",
                        (vf, cid, retired_id),
                    )
                    # Record immutable transition in ledger_events
                    self.conn.execute(
                        """INSERT INTO ledger_events
                           (id, timestamp, event_type, source, confidence, entry, status, valid_from, target_id)
                           VALUES (?, ?, 'CLAIM_TRANSITION', ?, 'high', ?, 'ACTIVE', ?, ?)""",
                        (f"CT-{uuid.uuid4().hex[:8]}", ts_iso, source, search_text[:500], vf, retired_id),
                    )

            wire = incoming_op.pack_wire()
            self.conn.execute(
                """INSERT INTO entity_claims
                   (id, namespace, entity_type, entity_key, predicate, value_json, value_hash, status,
                    valid_from, obs_count, belief, disbelief, uncertainty, base_rate, conflict_kappa,
                    receipt_hash, source, half_life_seconds, updated_ts, wire_frame, search_text)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    cid, ns, etype, ekey, pred, val_json, val_hash, new_status,
                    vf, incoming_op.belief, incoming_op.disbelief, incoming_op.uncertainty,
                    incoming_op.base_rate, conflict_k, receipt_hash, source,
                    max(0.0, float(half_life_seconds)), now, wire, search_text,
                ),
            )
            self.conn.execute(
                """INSERT INTO entity_claims_fts (id, namespace, entity_type, entity_key, predicate, search_text)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (cid, ns, etype, ekey, pred, search_text),
            )
            self.conn.commit()

        ev = evaluate_commit([incoming_op])
        decision = "CONFLICT_ESCALATE" if new_status == "CONFLICT" else ev.decision
        return {
            "ok": True,
            "action": action,
            "id": cid,
            "retired_id": retired_id,
            "status": new_status,
            "obs_count": 1,
            "conflict_kappa": round(conflict_k, 6),
            "decision": decision,
            "opinion": {
                "b": round(incoming_op.belief, 6),
                "d": round(incoming_op.disbelief, 6),
                "u": round(incoming_op.uncertainty, 6),
                "p": round(incoming_op.projected_probability, 6),
            },
            "wire_hex": wire.hex(),
        }

    def _hydrate_claim_row(self, r: sqlite3.Row, now_ts: float) -> dict[str, Any]:
        from .epistemic_algebra import EpistemicOpinion, evaluate_commit, temporal_decay

        base_op = EpistemicOpinion(
            belief=float(r["belief"]),
            disbelief=float(r["disbelief"]),
            uncertainty=float(r["uncertainty"]),
            base_rate=float(r["base_rate"]),
            receipt_hash=str(r["receipt_hash"] or ""),
            timestamp_ms=int(float(r["updated_ts"]) * 1000),
        )
        hl = float(r["half_life_seconds"] or 0.0)
        elapsed = max(0.0, now_ts - float(r["updated_ts"]))
        live_op = temporal_decay(base_op, elapsed_seconds=elapsed, half_life_seconds=hl) if (hl > 0 and elapsed > 0) else base_op
        ev = evaluate_commit([live_op])
        try:
            parsed_val = json.loads(r["value_json"])
        except Exception:
            parsed_val = r["value_json"]
        return {
            "id": r["id"],
            "namespace": r["namespace"],
            "entity_type": r["entity_type"],
            "entity_key": r["entity_key"],
            "predicate": r["predicate"],
            "value": parsed_val,
            "status": r["status"],
            "valid_from": r["valid_from"],
            "valid_to": r["valid_to"],
            "superseded_by": r["superseded_by"],
            "obs_count": int(r["obs_count"]),
            "conflict_kappa": round(float(r["conflict_kappa"]), 6),
            "source": r["source"],
            "opinion": {
                "b": round(live_op.belief, 6),
                "d": round(live_op.disbelief, 6),
                "u": round(live_op.uncertainty, 6),
                "p": round(live_op.projected_probability, 6),
                "decision": "CONFLICT_ESCALATE" if r["status"] == "CONFLICT" else ev.decision,
                "wire_hex": live_op.pack_wire().hex(),
            },
        }

    def query_claims(
        self,
        query: str,
        *,
        namespace: Optional[str] = None,
        entity_type: Optional[str] = None,
        k: int = 8,
        include_inactive: bool = False,
        now_ts: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Opinion-weighted bi-temporal FTS5 + exact lookup over typed `entity_claims` (<2 ms CPU)."""
        now = float(now_ts) if now_ts is not None else time.time()
        tokens = re.findall(r"[a-zA-Z0-9_]{2,}", query or "")
        if not tokens:
            return []
        fts_or = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens[:10]))

        where = ["entity_claims_fts MATCH ?"]
        params: list[Any] = [fts_or]
        if not include_inactive:
            where.append("c.status = 'ACTIVE'")
        if namespace:
            where.append("c.namespace = ?")
            params.append(namespace)
        if entity_type:
            where.append("c.entity_type = ?")
            params.append(entity_type.lower())
        params.append(max(k * 3, 18))

        sql = f"""
            SELECT c.*, bm25(entity_claims_fts) AS rank
            FROM entity_claims_fts f
            JOIN entity_claims c ON c.id = f.id
            WHERE {' AND '.join(where)}
            ORDER BY rank LIMIT ?
        """
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            item = self._hydrate_claim_row(r, now)
            op = item["opinion"]
            bm = max(0.01, -float(r["rank"]))
            # Subjective Logic opinion-weighted ranking: boost high-belief corroborated claims, attenuate uncertain ones!
            weight = 0.5 + op["b"] - 0.5 * op["u"] - 0.75 * op["d"]
            final_score = round(bm * max(0.1, weight), 4)
            item["score"] = final_score
            scored.append((final_score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored[:k]]

    def inspect_entity(
        self,
        entity_key: str,
        *,
        namespace: str = "default",
        include_history: bool = False,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Return the complete compiled typed state of an entity across all predicates (<1 ms CPU)."""
        now = float(now_ts) if now_ts is not None else time.time()
        ek = (entity_key or "").strip()
        ns = (namespace or "default").strip() or "default"
        status_sql = "" if include_history else " AND status IN ('ACTIVE', 'CONFLICT')"
        with self._lock:
            rows = self.conn.execute(
                f"""SELECT * FROM entity_claims
                    WHERE namespace = ? AND lower(entity_key) = lower(?){status_sql}
                    ORDER BY predicate ASC, updated_ts DESC""",
                (ns, ek),
            ).fetchall()
        claims = [self._hydrate_claim_row(r, now) for r in rows]
        active_slots: dict[str, Any] = {}
        conflicts: list[dict[str, Any]] = []
        for c in claims:
            if c["status"] == "ACTIVE":
                active_slots[c["predicate"]] = c["value"]
            elif c["status"] == "CONFLICT":
                conflicts.append(c)
        return {
            "ok": True,
            "namespace": ns,
            "entity_key": ek,
            "active_slots": active_slots,
            "conflict_count": len(conflicts),
            "claims": claims,
        }

    def recall_hybrid(
        self,
        query: str,
        *,
        namespace: Optional[str] = None,
        entity_type: Optional[str] = None,
        k_claims: int = 5,
        k_text: int = 5,
        include_inactive: bool = False,
        now_ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Turn-0 Dual-Layer Hybrid Preload: fuses typed `entity_claims` + verbatim bi-temporal text (<5 ms CPU)."""
        t0 = time.perf_counter()
        claims = self.query_claims(
            query, namespace=namespace, entity_type=entity_type,
            k=k_claims, include_inactive=include_inactive, now_ts=now_ts,
        )
        text_hits = self.recall(query, k=k_text, include_inactive=include_inactive)
        lines: list[str] = []
        if claims:
            lines.append("### Verified Structured Claims (Bi-Temporal + Subjective Logic)")
            for c in claims:
                op = c["opinion"]
                val_s = c["value"] if isinstance(c["value"], str) else json.dumps(c["value"], ensure_ascii=False)
                lines.append(
                    f"- [{c['entity_type']} | {c['entity_key']}.{c['predicate']} | obs={c['obs_count']} | "
                    f"b={op['b']:.2f} u={op['u']:.2f} {op['decision']}] {val_s}"
                )
        if text_hits:
            lines.append("### Verbatim Bi-Temporal Memory")
            for h in text_hits:
                lines.append(f"- [{h.id} | {h.status} | {h.valid_from}] {h.text}")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "query": query,
            "elapsed_ms": elapsed_ms,
            "claims": claims,
            "text_hits": [
                {"id": h.id, "kind": h.kind, "status": h.status, "valid_from": h.valid_from, "score": h.score, "text": h.text}
                for h in text_hits
            ],
            "formatted_context": "\n".join(lines),
        }
