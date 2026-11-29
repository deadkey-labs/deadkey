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
from .epistemic_ir_v2 import (
    ConformalEpistemicCalibrator,
    EpistemicFrameV2,
    ProvenanceLattice,
    build_frame_v2,
    fuse_frames_v2,
    slot_fingerprint,
    uncertainty_to_cvec_scale,
)
from .hdc_index import BitwiseHDCIndex, encode_text_hv, hamming_similarity
from .memory_store import MemoryStore
from .repo_compiler import compile_repo, query_repo_hybrid
from .semantic_critic import SemanticEpistemicCritic
from .tool_router import TurnLane

__version__ = "1.3.0"

__all__ = [
    "__version__",
    "BitwiseHDCIndex",
    "ConformalEpistemicCalibrator",
    "EpistemicCommitGate",
    "EpistemicFrameV2",
    "EpistemicOpinion",
    "EvidenceReceipt",
    "LatchEvaluation",
    "MemoryStore",
    "ProvenanceLattice",
    "SemanticEpistemicCritic",
    "TurnLane",
    "build_frame_v2",
    "compile_repo",
    "conflict_score",
    "cumulative_fuse",
    "encode_text_hv",
    "evaluate_commit",
    "fuse_frames_v2",
    "fuse_many",
    "hamming_similarity",
    "query_repo_hybrid",
    "slot_fingerprint",
    "temporal_decay",
    "trust_discount",
    "uncertainty_to_cvec_scale",
]
