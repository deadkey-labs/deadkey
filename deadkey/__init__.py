"""Deadkey — Receipt-Bound Inference & Sealed KV (Python 3.10+ standard-library core).

Core zero-dependency public surface:
  - `MemoryStore` — Bi-temporal SQLite WAL + Schema v2 `entity_claims` + Turn-0 `recall_hybrid`
  - `seal_kv_file`, `verify_kv_lazy`, `verify_kv_full`, `save_sealed_slot`, `restore_sealed_slot`,
    `memory_epoch_fingerprint` — Sealed KV (`DK-KV`) Merkle-checked, memory-epoch-bound integrity
    for `llama.cpp` KV slot files (shared-key software integrity, not hardware TEE attestation)
  - `EpistemicCommitGate`, `EvidenceReceipt`, `TurnLane` — deterministic Disk-Equals-Truth latch
  - `EpistemicOpinion`, `EpistemicFrameV2`, `ProvenanceLattice`, `ConformalEpistemicCalibrator`
    — Subjective Logic `(b, d, u, a)` + 64-byte `DK-v2` binary IR + conformal calibration
  - `BitwiseHDCIndex`, `compile_repo`, `query_repo_hybrid` — 4,096-bit bitwise HDC & repo world-model
  - `SemanticEpistemicCritic` — optional selective Tier-2 semantic critic

Experimental exports (`deadkey.epistemic_quorum`, marked EXPERIMENTAL — keep separate from core
Sealed KV claims):
  - `averaging_fuse`, `correlated_fuse`, `fuse_quorum_frames`, `QuorumSession`,
    `QuorumWitnessLedger`, `compute_witness_pin_mac`
"""
from __future__ import annotations

from ._native import native_available, native_backend_info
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
    fuse_frames_batch_v2,
    fuse_frames_v2,
    slot_fingerprint,
    uncertainty_to_cvec_scale,
    uncertainty_to_sampling_params,
)
# [Experimental] Multi-node epistemic quorum helpers (see deadkey.epistemic_quorum)
from .epistemic_quorum import (
    QuorumSession,
    QuorumWitnessLedger,
    averaging_fuse,
    compute_witness_pin_mac,
    correlated_fuse,
    fuse_quorum_frames,
)
from .commit_ledger import (
    CommitLedger,
    Ed25519Keypair,
    LedgerAuditResult,
    compute_key_id,
    create_detached_receipt,
    ed25519_backend,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
    ed25519_verify_batch,
    verify_detached_receipt,
)
from .dsse_envelope import (
    DSSE_PAYLOAD_TYPE_INTOTO,
    INTOTO_STATEMENT_TYPE,
    PREDICATE_GIT_COMMIT_LATCH_V1,
    PREDICATE_KV_RESTORE_DECISION_V1,
    PREDICATE_TOOL_EXECUTION_V1,
    build_intoto_statement,
    create_git_commit_receipt,
    dsse_pae,
    sign_dsse,
    verify_dsse,
    verify_git_commit_receipt,
)
from .dynamic_steering import DualGpuDynamicSteerer, SteeringDecision, witness_frames_udp
from .dkslot_fwb import DkSlotFastWeightBank, ShardedDkSlotBank, SurpriseVerdict
from .hdc_index import BitwiseHDCIndex, encode_text_hv, hamming_similarity
from .kv_seal import (
    KvSealCheckResult,
    KvSealEngine,
    KvSealEnvelope,
    KvSealLMCacheBackend,
    ScopeContext,
    compute_layout_signature,
    compute_scoped_epoch,
    compute_scoped_epoch_from_store,
    keyed_blake2s_merkle_root,
    keyed_blake2s_merkle_tree,
    verify_merkle_partial_leaves,
)
from .lab_leases import LabLeaseLedger
from .mcp_latch import (
    LatchOutcome,
    LatchPolicy,
    McpToolLatch,
    ToolSchemaPinStore,
    compute_tool_schema_hash,
)
from .memory_store import MemoryStore
from .repo_compiler import compile_repo, query_repo_hybrid
from .revocation_dkkv import (
    FactDependency,
    KvCompatContract,
    create_revocation_aware_dkkv,
    verify_and_restore_dkkv,
)
from .sealed_kv import (
    memory_epoch_fingerprint,
    model_fingerprint,
    read_kv_header,
    restore_sealed_slot,
    save_sealed_slot,
    seal_kv_file,
    tier_a_interior_detection_prob,
    verify_kv_full,
    verify_kv_lazy,
)
from .semantic_critic import SemanticEpistemicCritic
from .strongbox_dsse import verify_dsse_dual, verify_ecdsa_p256_sha256
from .subsymbolic_verifier import VerificationResult, verify_messages
from .tool_router import TurnLane
from .vllm_sglang_kv import (
    DynamoVllmKvGuard,
    EngineFlushResult,
    KvGuardAuditReport,
    discover_kv_shards,
    flush_engine_prefix_cache,
)

__version__ = "2.5.0"

EXPERIMENTAL_EXPORTS = (
    "QuorumSession",
    "QuorumWitnessLedger",
    "averaging_fuse",
    "compute_witness_pin_mac",
    "correlated_fuse",
    "fuse_quorum_frames",
)

__all__ = [
    "__version__",
    "EXPERIMENTAL_EXPORTS",
    "DSSE_PAYLOAD_TYPE_INTOTO",
    "INTOTO_STATEMENT_TYPE",
    "PREDICATE_GIT_COMMIT_LATCH_V1",
    "PREDICATE_KV_RESTORE_DECISION_V1",
    "PREDICATE_TOOL_EXECUTION_V1",
    "BitwiseHDCIndex",
    "CommitLedger",
    "ConformalEpistemicCalibrator",
    "DkSlotFastWeightBank",
    "DualGpuDynamicSteerer",
    "DynamoVllmKvGuard",
    "Ed25519Keypair",
    "EngineFlushResult",
    "EpistemicCommitGate",
    "EpistemicFrameV2",
    "EpistemicOpinion",
    "EvidenceReceipt",
    "FactDependency",
    "KvCompatContract",
    "KvGuardAuditReport",
    "KvSealCheckResult",
    "KvSealEngine",
    "KvSealEnvelope",
    "KvSealLMCacheBackend",
    "LabLeaseLedger",
    "LatchEvaluation",
    "LatchOutcome",
    "LatchPolicy",
    "LedgerAuditResult",
    "McpToolLatch",
    "MemoryStore",
    "ProvenanceLattice",
    "QuorumSession",
    "QuorumWitnessLedger",
    "ScopeContext",
    "SemanticEpistemicCritic",
    "ShardedDkSlotBank",
    "SteeringDecision",
    "SurpriseVerdict",
    "ToolSchemaPinStore",
    "TurnLane",
    "VerificationResult",
    "averaging_fuse",
    "build_frame_v2",
    "build_intoto_statement",
    "compile_repo",
    "compute_key_id",
    "compute_layout_signature",
    "compute_scoped_epoch",
    "compute_scoped_epoch_from_store",
    "compute_tool_schema_hash",
    "compute_witness_pin_mac",
    "conflict_score",
    "correlated_fuse",
    "create_detached_receipt",
    "create_git_commit_receipt",
    "create_revocation_aware_dkkv",
    "cumulative_fuse",
    "discover_kv_shards",
    "dsse_pae",
    "ed25519_backend",
    "ed25519_public_key",
    "ed25519_sign",
    "ed25519_verify",
    "ed25519_verify_batch",
    "encode_text_hv",
    "evaluate_commit",
    "flush_engine_prefix_cache",
    "fuse_frames_batch_v2",
    "fuse_frames_v2",
    "fuse_many",
    "fuse_quorum_frames",
    "hamming_similarity",
    "keyed_blake2s_merkle_root",
    "keyed_blake2s_merkle_tree",
    "memory_epoch_fingerprint",
    "model_fingerprint",
    "native_available",
    "native_backend_info",
    "query_repo_hybrid",
    "read_kv_header",
    "restore_sealed_slot",
    "save_sealed_slot",
    "seal_kv_file",
    "sign_dsse",
    "slot_fingerprint",
    "temporal_decay",
    "tier_a_interior_detection_prob",
    "trust_discount",
    "uncertainty_to_cvec_scale",
    "uncertainty_to_sampling_params",
    "verify_and_restore_dkkv",
    "verify_detached_receipt",
    "verify_dsse",
    "verify_dsse_dual",
    "verify_ecdsa_p256_sha256",
    "verify_git_commit_receipt",
    "verify_kv_full",
    "verify_kv_lazy",
    "verify_merkle_partial_leaves",
    "verify_messages",
    "witness_frames_udp",
]
