"""Deadkey Epistemic IR v2 (`DK-v2`) — 64-Byte Cache-Line Binary Wire, Merkle Provenance Lattice,
Split-Conformal Calibration & Continuous Uncertainty-to-Steering Geometry.

Zero external dependencies. Zero GPU VRAM. Zero English parsing on the wire.

Wire layout (exact 64 bytes = 1 CPU cache line, network byte order `!4sffffQHH16s16s`):
  [0..4)   magic        : b"DK\\x02\\x00"
  [4..20)  opinion      : float32 (belief, disbelief, uncertainty, base_rate)
  [20..28) timestamp_ms : uint64 UTC epoch ms
  [28..30) flags        : uint16 bitmask (HAS_RECEIPT, MERKLE_LOCKED, CONFORMAL_OK, CONFLICT, DECAYED, STEER_ACTIVE)
  [30..32) conformal_q  : uint16 fixed-point [0..65535] encoding calibrated commit threshold tau in [-1.0, 1.0]
  [32..48) slot_fp      : 16-byte BLAKE2s-128 entity/slot fingerprint (no English strings needed on the wire)
  [48..64) merkle_root  : 16-byte BLAKE2s-128 Provenance Lattice root chaining underlying receipts
"""
from __future__ import annotations

import hashlib
import math
import struct
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

from ._native import get_native_core
from .epistemic_algebra import (
    EpistemicOpinion,
    conflict_score,
    cumulative_fuse,
    evaluate_commit,
    temporal_decay,
)

DK_V2_MAGIC = b"DK\x02\x00"
DK_V2_STRUCT = struct.Struct("!4sffffQHH16s16s")
DK_V2_SIZE = DK_V2_STRUCT.size  # 64 bytes exact!

# Flag bits
FLAG_HAS_RECEIPT = 1 << 0
FLAG_MERKLE_LOCKED = 1 << 1
FLAG_CONFORMAL_OK = 1 << 2
FLAG_CONFLICT = 1 << 3
FLAG_DECAYED = 1 << 4
FLAG_STEER_ACTIVE = 1 << 5


def blake2s_128(data: bytes) -> bytes:
    """16-byte cryptographic BLAKE2s-128 digest (stdlib, hardware-fast)."""
    return hashlib.blake2s(data, digest_size=16).digest()


def slot_fingerprint(namespace: str, entity_type: str, entity_key: str, predicate: str) -> bytes:
    """Deterministic 16-byte binary slot ID so agents/GPUs address world-model slots with zero English."""
    canonical = f"{namespace.strip()}|{entity_type.strip().lower()}|{entity_key.strip()}|{predicate.strip()}".encode("utf-8")
    return blake2s_128(b"DKSLOT:" + canonical)


def _encode_tau_u16(tau: float) -> int:
    clamped = max(-1.0, min(1.0, float(tau)))
    return int(round(((clamped + 1.0) * 0.5) * 65535.0))


def _decode_tau_u16(raw: int) -> float:
    return (max(0, min(65535, int(raw))) / 65535.0) * 2.0 - 1.0


def opinion_confidence_score(op: EpistemicOpinion) -> float:
    """Monotone scalar score r(x) = b - d - 0.5*u in [-1.0, 1.0] for conformal gating."""
    return max(-1.0, min(1.0, float(op.belief) - float(op.disbelief) - 0.5 * float(op.uncertainty)))


def uncertainty_to_cvec_scale(
    uncertainty: float,
    *,
    u_threshold: float = 0.25,
    s_max: float = 2.4,
    gamma: float = 1.0,
) -> float:
    """Continuous Non-Boolean Activation Steering Law: Subjective Logic u -> llama.cpp control_vector_scale.

    - Grounded / receipted turn (u <= u_threshold): returns 0.0 (zero interference, zero over-refusal cliff).
    - Uncertain turn (u > u_threshold): smoothly ramps steering scale up to s_max proportional to ((u - u0)/(1 - u0))^gamma.
    """
    u = max(0.0, min(1.0, float(uncertainty)))
    u0 = max(0.0, min(0.95, float(u_threshold)))
    if u <= u0:
        return 0.0
    frac = (u - u0) / max(1e-6, 1.0 - u0)
    return round(max(0.0, min(float(s_max), float(s_max) * (frac ** max(0.25, float(gamma))))), 4)


def uncertainty_to_sampling_params(
    uncertainty: float,
    *,
    u_threshold: float = 0.25,
    s_max: float = 2.4,
    base_temperature: float = 0.7,
    min_temperature: float = 0.0,
) -> dict[str, float]:
    """Dual-knob Non-Boolean Control Law: maps Subjective Logic `u` -> `(control_vector_scale, temperature)`.

    - Grounded (`u <= u_threshold`): `control_vector_scale = 0.0`, `temperature = base_temperature`.
    - Uncertain (`u > u_threshold`): smoothly cools `temperature` toward `min_temperature` while
      ramping `control_vector_scale` up to `s_max` to enforce deterministic epistemic caution.
    """
    u = max(0.0, min(1.0, float(uncertainty)))
    u0 = max(0.0, min(0.95, float(u_threshold)))
    scale = uncertainty_to_cvec_scale(u, u_threshold=u0, s_max=s_max)
    if u <= u0:
        temp = float(base_temperature)
    else:
        frac = (u - u0) / max(1e-6, 1.0 - u0)
        temp = float(base_temperature) - frac * (float(base_temperature) - float(min_temperature))
    return {
        "control_vector_scale": scale,
        "temperature": round(max(float(min_temperature), min(float(base_temperature), temp)), 4),
    }


@dataclass(frozen=True)
class EpistemicFrameV2:
    """Exact 64-byte cache-line-aligned binary epistemic frame (`DK-v2`)."""

    opinion: EpistemicOpinion
    timestamp_ms: int
    flags: int
    conformal_tau: float
    slot_fp: bytes
    merkle_root: bytes

    def __post_init__(self) -> None:
        if len(self.slot_fp) != 16:
            raise ValueError(f"slot_fp must be 16 bytes, got {len(self.slot_fp)}")
        if len(self.merkle_root) != 16:
            raise ValueError(f"merkle_root must be 16 bytes, got {len(self.merkle_root)}")

    def pack(self) -> bytes:
        return DK_V2_STRUCT.pack(
            DK_V2_MAGIC,
            float(self.opinion.belief),
            float(self.opinion.disbelief),
            float(self.opinion.uncertainty),
            float(self.opinion.base_rate),
            max(0, int(self.timestamp_ms)),
            int(self.flags) & 0xFFFF,
            _encode_tau_u16(self.conformal_tau),
            self.slot_fp,
            self.merkle_root,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "EpistemicFrameV2":
        if len(buf) != DK_V2_SIZE:
            raise ValueError(f"DK-v2 frame must be exactly {DK_V2_SIZE} bytes, got {len(buf)}")
        magic, b, d, u, a, ts_ms, flags, tau_u16, slot_fp, merkle_root = DK_V2_STRUCT.unpack(buf)
        if magic != DK_V2_MAGIC:
            raise ValueError(f"Invalid DK-v2 magic: {magic!r}")
        op = EpistemicOpinion(
            belief=b,
            disbelief=d,
            uncertainty=u,
            base_rate=a,
            receipt_hash=merkle_root[:6].hex(),
            timestamp_ms=ts_ms,
        )
        return cls(
            opinion=op,
            timestamp_ms=ts_ms,
            flags=flags,
            conformal_tau=_decode_tau_u16(tau_u16),
            slot_fp=slot_fp,
            merkle_root=merkle_root,
        )

    @property
    def score(self) -> float:
        return opinion_confidence_score(self.opinion)

    @property
    def steering_scale(self) -> float:
        return uncertainty_to_cvec_scale(self.opinion.uncertainty)

    def decision(self) -> str:
        if self.flags & FLAG_CONFLICT:
            return "CONFLICT_ESCALATE"
        base_dec = evaluate_commit([self.opinion]).decision
        if base_dec == "COMMIT" and (self.flags & FLAG_CONFORMAL_OK) and self.score <= self.conformal_tau:
            return "ABSTAIN"
        return base_dec


def build_frame_v2(
    opinion: EpistemicOpinion,
    *,
    slot_fp: bytes | None = None,
    merkle_root: bytes | None = None,
    conformal_tau: float = 0.0,
    conformal_active: bool = False,
    has_receipt: bool = False,
    conflict: bool = False,
    timestamp_ms: int | None = None,
) -> EpistemicFrameV2:
    ts = int(timestamp_ms if timestamp_ms is not None else (opinion.timestamp_ms or int(time.time() * 1000)))
    sfp = slot_fp if slot_fp is not None else (b"\x00" * 16)
    mroot = merkle_root if merkle_root is not None else blake2s_128(
        (opinion.receipt_hash or "").encode("utf-8") or struct.pack("!Q", ts)
    )
    flags = 0
    if has_receipt:
        flags |= FLAG_HAS_RECEIPT
    if merkle_root is not None:
        flags |= FLAG_MERKLE_LOCKED
    if conformal_active:
        flags |= FLAG_CONFORMAL_OK
    if conflict:
        flags |= FLAG_CONFLICT
    if uncertainty_to_cvec_scale(opinion.uncertainty) > 0.0:
        flags |= FLAG_STEER_ACTIVE
    return EpistemicFrameV2(
        opinion=opinion,
        timestamp_ms=ts,
        flags=flags,
        conformal_tau=conformal_tau,
        slot_fp=sfp,
        merkle_root=mroot,
    )


def fuse_frames_v2(left: EpistemicFrameV2, right: EpistemicFrameV2, *, conflict_threshold: float = 0.35) -> EpistemicFrameV2:
    """Pure binary 64B + 64B -> 64B Subjective Logic + Merkle Provenance fusion (zero English)."""
    fused_op = cumulative_fuse(left.opinion, right.opinion)
    kappa = conflict_score(left.opinion, right.opinion)
    # Order-independent canonical Merkle parent digest
    a_r, b_r = sorted([left.merkle_root, right.merkle_root])
    parent_root = blake2s_128(b"DKMERKLE:" + a_r + b_r)
    flags = (left.flags | right.flags) | FLAG_MERKLE_LOCKED
    if kappa >= conflict_threshold:
        flags |= FLAG_CONFLICT
    if uncertainty_to_cvec_scale(fused_op.uncertainty) > 0.0:
        flags |= FLAG_STEER_ACTIVE
    else:
        flags &= ~FLAG_STEER_ACTIVE
    return EpistemicFrameV2(
        opinion=fused_op,
        timestamp_ms=max(left.timestamp_ms, right.timestamp_ms),
        flags=flags,
        conformal_tau=max(left.conformal_tau, right.conformal_tau),
        slot_fp=left.slot_fp if left.slot_fp != (b"\x00" * 16) else right.slot_fp,
        merkle_root=parent_root,
    )


def fuse_frames_batch_v2(
    left_buf: bytes,
    right_buf: bytes,
    *,
    conflict_threshold: float = 0.35,
) -> bytes:
    """Batch-fuse contiguous 64B `DK-v2` frame buffers (`N * 64` bytes -> `N * 64` bytes).

    Automatically dispatches to the Rust `_deadkey_core` native kernel when installed
    (releasing the GIL for multi-million frames/sec throughput) with bit-exact pure-Python fallback.
    """
    if len(left_buf) != len(right_buf) or (len(left_buf) % DK_V2_SIZE) != 0:
        raise ValueError(
            f"left_buf ({len(left_buf)}) and right_buf ({len(right_buf)}) must have equal length divisible by {DK_V2_SIZE}"
        )
    if not left_buf:
        return b""
    native = get_native_core()
    if native is not None and abs(float(conflict_threshold) - 0.35) < 1e-6:
        return bytes(native.py_fuse_batch_v2(left_buf, right_buf))
    out = bytearray(len(left_buf))
    for off in range(0, len(left_buf), DK_V2_SIZE):
        lf = EpistemicFrameV2.unpack(left_buf[off : off + DK_V2_SIZE])
        rf = EpistemicFrameV2.unpack(right_buf[off : off + DK_V2_SIZE])
        out[off : off + DK_V2_SIZE] = fuse_frames_v2(lf, rf, conflict_threshold=conflict_threshold).pack()
    return bytes(out)


def decay_frame_v2(frame: EpistemicFrameV2, *, elapsed_seconds: float, half_life_seconds: float) -> EpistemicFrameV2:
    """Apply wall-clock Subjective Logic temporal decay directly to a 64-byte frame."""
    decayed = temporal_decay(frame.opinion, elapsed_seconds=elapsed_seconds, half_life_seconds=half_life_seconds)
    flags = frame.flags | FLAG_DECAYED
    if uncertainty_to_cvec_scale(decayed.uncertainty) > 0.0:
        flags |= FLAG_STEER_ACTIVE
    return EpistemicFrameV2(
        opinion=decayed,
        timestamp_ms=frame.timestamp_ms + int(max(0.0, elapsed_seconds) * 1000),
        flags=flags,
        conformal_tau=frame.conformal_tau,
        slot_fp=frame.slot_fp,
        merkle_root=frame.merkle_root,
    )


class ProvenanceLattice:
    """16-byte BLAKE2s Merkle DAG proving receipt ancestry without storing raw blobs on the wire."""

    def __init__(self) -> None:
        self._leaves: list[bytes] = []

    @staticmethod
    def hash_leaf(kind: str, payload: bytes) -> bytes:
        return blake2s_128(b"DKLEAF:" + kind.encode("utf-8") + b":" + payload)

    @staticmethod
    def hash_pair(left: bytes, right: bytes) -> bytes:
        return blake2s_128(b"DKMERKLE:" + left + right)

    def add_leaf(self, kind: str, payload: bytes) -> tuple[int, bytes]:
        digest = self.hash_leaf(kind, payload)
        idx = len(self._leaves)
        self._leaves.append(digest)
        return idx, digest

    def root(self) -> bytes:
        if not self._leaves:
            return blake2s_128(b"DKEMPTY")
        if len(self._leaves) >= 8:
            native = get_native_core()
            if native is not None:
                return bytes(native.py_merkle_root(self._leaves))
        level = list(self._leaves)
        while len(level) > 1:
            nxt: list[bytes] = []
            for i in range(0, len(level), 2):
                l_node = level[i]
                r_node = level[i + 1] if (i + 1) < len(level) else l_node
                nxt.append(self.hash_pair(l_node, r_node))
            level = nxt
        return level[0]

    def proof(self, index: int) -> list[tuple[str, bytes]]:
        if index < 0 or index >= len(self._leaves):
            raise IndexError(f"Leaf index {index} out of range (n={len(self._leaves)})")
        path: list[tuple[str, bytes]] = []
        level = list(self._leaves)
        idx = index
        while len(level) > 1:
            if idx % 2 == 0:
                sib = level[idx + 1] if (idx + 1) < len(level) else level[idx]
                path.append(("R", sib))
            else:
                sib = level[idx - 1]
                path.append(("L", sib))
            nxt: list[bytes] = []
            for i in range(0, len(level), 2):
                l_node = level[i]
                r_node = level[i + 1] if (i + 1) < len(level) else l_node
                nxt.append(self.hash_pair(l_node, r_node))
            level = nxt
            idx //= 2
        return path

    @classmethod
    def verify_proof(cls, leaf_digest: bytes, proof_path: Sequence[tuple[str, bytes]], expected_root: bytes) -> bool:
        cur = leaf_digest
        for side, sib in proof_path:
            if side == "R":
                cur = cls.hash_pair(cur, sib)
            elif side == "L":
                cur = cls.hash_pair(sib, cur)
            else:
                return False
        return cur == expected_root


@dataclass(frozen=True)
class ConformalCalibrationResult:
    alpha: float
    n_total: int
    n_errors: int
    n_truthful: int
    tau_threshold: float
    empirical_false_commit_rate: float
    empirical_true_commit_rate: float


class ConformalEpistemicCalibrator:
    """Distribution-free finite-sample Split-Conformal False-Commit Controller.

    Calibrates threshold `tau_alpha` over held-out error-class scores `r(x) = b - d - 0.5*u`:
      tau_alpha = empirical ceil((n_err + 1)*(1 - alpha)) / n_err quantile of {r(x_i) : y_i = 0}.
    By the inductive conformal lemma, for any exchangeable future error x_new:
      P(r(x_new) > tau_alpha | y_new = 0) <= alpha.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.tau: float = 1.0  # fail-closed before calibration!
        self.last_result: ConformalCalibrationResult | None = None

    def fit(self, observations: Iterable[tuple[EpistemicOpinion, bool]]) -> ConformalCalibrationResult:
        """Fit conformal commit threshold from `(opinion, is_correct)` calibration receipts."""
        err_scores: list[float] = []
        ok_scores: list[float] = []
        for op, is_correct in observations:
            sc = opinion_confidence_score(op)
            if is_correct:
                ok_scores.append(sc)
            else:
                err_scores.append(sc)

        n_err = len(err_scores)
        n_ok = len(ok_scores)
        n_tot = n_err + n_ok
        if n_err == 0:
            # Zero observed calibration errors: conservative fallback to smallest truthful score minus margin
            self.tau = min(ok_scores) - 0.05 if ok_scores else 0.5
        else:
            err_scores.sort()
            # Finite-sample conformal rank k = ceil((n_err + 1) * (1 - alpha)), 1-indexed
            k = int(math.ceil((n_err + 1) * (1.0 - self.alpha)))
            if k > n_err:
                self.tau = 1.0  # guaranteed <= alpha only by abstaining when sample size too small!
            else:
                self.tau = err_scores[max(0, k - 1)]

        fcr = (sum(1 for s in err_scores if s > self.tau) / n_err) if n_err else 0.0
        tcr = (sum(1 for s in ok_scores if s > self.tau) / n_ok) if n_ok else 0.0
        self.last_result = ConformalCalibrationResult(
            alpha=self.alpha,
            n_total=n_tot,
            n_errors=n_err,
            n_truthful=n_ok,
            tau_threshold=round(self.tau, 6),
            empirical_false_commit_rate=round(fcr, 6),
            empirical_true_commit_rate=round(tcr, 6),
        )
        return self.last_result

    def gate(self, op: EpistemicOpinion) -> tuple[str, float]:
        """Return `(COMMIT | ABSTAIN | REFUTE, score)` enforcing the conformal bound."""
        sc = opinion_confidence_score(op)
        base = evaluate_commit([op]).decision
        if base in ("REFUTE", "CONFLICT_ESCALATE"):
            return base, round(sc, 6)
        if sc > self.tau and base == "COMMIT":
            return "COMMIT", round(sc, 6)
        return "ABSTAIN", round(sc, 6)
