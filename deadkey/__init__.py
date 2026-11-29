"""Deadkey — Headless-first 0-VRAM Epistemic World-Model & Verification Kernel.

Core zero-dependency public surface:
  - `MemoryStore` — Bi-temporal SQLite WAL + Schema v2 `entity_claims` + Turn-0 `recall_hybrid`
  - `EpistemicCommitGate`, `EvidenceReceipt`, `TurnLane` — 0.01 ms Disk-Equals-Truth runtime latch
  - `EpistemicOpinion`, `cumulative_fuse`, `fuse_many`, `temporal_decay`, `trust_discount`,
    `conflict_score`, `evaluate_commit` — Subjective Logic + 28-byte binary `DK` wire
  - `SemanticEpistemicCritic` — optional selective Tier-2 semantic critic
"""
from __future__ import annotations

from .epistemic_algebra import (
    EpistemicOpinion,
    LatchEvaluation,
    conflict_score,
    cumulative_fuse,
    evaluate_commit,
    fuse_many,
    temporal_decay,
    trust_discount,
)
from .epistemic_gate import EpistemicCommitGate, EvidenceReceipt
from .memory_store import MemoryStore
from .semantic_critic import SemanticEpistemicCritic
from .tool_router import TurnLane

__version__ = "1.2.0"

__all__ = [
    "__version__",
    "EpistemicCommitGate",
    "EpistemicOpinion",
    "EvidenceReceipt",
    "LatchEvaluation",
    "MemoryStore",
    "SemanticEpistemicCritic",
    "TurnLane",
    "conflict_score",
    "cumulative_fuse",
    "evaluate_commit",
    "fuse_many",
    "temporal_decay",
    "trust_discount",
]
