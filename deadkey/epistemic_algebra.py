"""Non-Boolean Subjective Logic Epistemic Algebra & Compact Binary Wire Codec.

Replaces forced binary True/False gates with continuous Jøsang Subjective Logic
opinion tuples omega = (b, d, u, a), where:
  - b in [0, 1]: belief mass backed by verified EvidenceReceipts
  - d in [0, 1]: disbelief mass backed by refuting receipts / contradictions
  - u in [0, 1]: explicit epistemic uncertainty mass (b + d + u == 1.0)
  - a in [0, 1]: base-rate prior (default 0.5, non-informative)

Key properties:
  - Zero external Python dependencies (stdlib only, 0 MiB GPU VRAM).
  - Unverified claims remain vacuous (u = 1.0) rather than collapsing to True/False.
  - Independent receipts accumulate via Cumulative Dempster-Shafer Fusion (u -> 0).
  - Aging claims decay smoothly back into epistemic uncertainty (temporal_decay).
  - Contradictory claims surface a continuous conflict score instead of silent drift.
  - Includes a fixed 28-byte binary wire frame (pack_wire / unpack_wire) for
    non-English agent-to-agent and memory-to-runtime epistemic packets.
"""
from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from typing import Iterable, Literal

DecisionState = Literal["COMMIT", "REFUTE", "ABSTAIN_UNCERTAIN", "CONFLICT_ESCALATE"]

# 28-byte fixed binary epistemic frame:
#   magic (2s: b"DK") + version (B: 1) + flags (B)
#   + b, d, u, a as uint16 scaled [0..65535] (4H = 8 bytes)
#   + timestamp_ms (Q = 8 bytes) + receipt_sha_prefix (8s = 8 bytes)
_WIRE_FMT = "!2sBBHHHHQ8s"
_WIRE_MAGIC = b"DK"
_WIRE_VERSION = 1
_U16_MAX = 65535


@dataclass(frozen=True)
class EpistemicOpinion:
    """Continuous Subjective Logic opinion tuple (b, d, u, a) with provenance."""

    belief: float
    disbelief: float
    uncertainty: float
    base_rate: float = 0.5
    receipt_hash: str = ""
    timestamp_ms: int = 0

    def __post_init__(self) -> None:
        for name, val in (
            ("belief", self.belief),
            ("disbelief", self.disbelief),
            ("uncertainty", self.uncertainty),
            ("base_rate", self.base_rate),
        ):
            if math.isnan(val) or math.isinf(val) or val < -1e-9 or val > 1.0 + 1e-9:
                raise ValueError(f"{name} must be in [0, 1], got {val}")
        total = self.belief + self.disbelief + self.uncertainty
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Subjective Logic invariant violated: b+d+u must equal 1.0, got {total:.9f}"
            )
        # Clamp tiny floating-point rounding drift cleanly
        b = min(1.0, max(0.0, float(self.belief)))
        d = min(1.0, max(0.0, float(self.disbelief)))
        u = max(0.0, 1.0 - b - d)
        object.__setattr__(self, "belief", b)
        object.__setattr__(self, "disbelief", d)
        object.__setattr__(self, "uncertainty", u)
        object.__setattr__(self, "base_rate", min(1.0, max(0.0, float(self.base_rate))))

    @property
    def projected_probability(self) -> float:
        """Expected probability P(omega) = b + a * u."""
        return self.belief + self.base_rate * self.uncertainty

    @property
    def certainty(self) -> float:
        """Total non-uncertain evidence mass (1 - u)."""
        return 1.0 - self.uncertainty

    @classmethod
    def vacuous(cls, base_rate: float = 0.5, timestamp_ms: int = 0) -> "EpistemicOpinion":
        """Total ignorance (u = 1.0): refuses to guess True or False without receipts."""
        return cls(0.0, 0.0, 1.0, base_rate=base_rate, timestamp_ms=timestamp_ms)

    @classmethod
    def dogmatic_true(cls, receipt_hash: str = "", timestamp_ms: int = 0) -> "EpistemicOpinion":
        """Deterministic verified truth locked to a disk/tool receipt (b = 1, u = 0)."""
        return cls(1.0, 0.0, 0.0, base_rate=0.5, receipt_hash=receipt_hash, timestamp_ms=timestamp_ms)

    @classmethod
    def dogmatic_false(cls, receipt_hash: str = "", timestamp_ms: int = 0) -> "EpistemicOpinion":
        """Deterministic disproved claim locked to a refuting receipt (d = 1, u = 0)."""
        return cls(0.0, 1.0, 0.0, base_rate=0.5, receipt_hash=receipt_hash, timestamp_ms=timestamp_ms)

    @classmethod
    def from_evidence(
        cls,
        positive: float,
        negative: float,
        prior_weight: float = 2.0,
        base_rate: float = 0.5,
        receipt_hash: str = "",
        timestamp_ms: int = 0,
    ) -> "EpistemicOpinion":
        """Map positive/negative evidence counts (r, s) to (b, d, u, a) via Beta-Binomial mapping."""
        if positive < 0 or negative < 0 or prior_weight <= 0:
            raise ValueError("positive >= 0, negative >= 0, prior_weight > 0 required")
        denom = positive + negative + prior_weight
        return cls(
            belief=positive / denom,
            disbelief=negative / denom,
            uncertainty=prior_weight / denom,
            base_rate=base_rate,
            receipt_hash=receipt_hash,
            timestamp_ms=timestamp_ms,
        )

    def pack_wire(self, flags: int = 0) -> bytes:
        """Serialize opinion + provenance into a fixed 28-byte binary Deadkey wire frame."""
        b_q = min(_U16_MAX, max(0, round(self.belief * _U16_MAX)))
        d_q = min(_U16_MAX, max(0, round(self.disbelief * _U16_MAX)))
        # Preserve exact quantization sum b_q + d_q + u_q == _U16_MAX
        if b_q + d_q > _U16_MAX:
            d_q = _U16_MAX - b_q
        u_q = _U16_MAX - b_q - d_q
        a_q = min(_U16_MAX, max(0, round(self.base_rate * _U16_MAX)))
        ts = self.timestamp_ms if self.timestamp_ms > 0 else int(time.time() * 1000)
        raw_hash = bytes.fromhex(self.receipt_hash[:16].ljust(16, "0")) if _is_hex(self.receipt_hash[:16]) else self.receipt_hash.encode("ascii", "ignore")[:8].ljust(8, b"\x00")
        return struct.pack(_WIRE_FMT, _WIRE_MAGIC, _WIRE_VERSION, flags & 0xFF, b_q, d_q, u_q, a_q, ts, raw_hash)

    @classmethod
    def unpack_wire(cls, frame: bytes) -> tuple["EpistemicOpinion", int]:
        """Decode a 28-byte binary Deadkey wire frame back into (EpistemicOpinion, flags)."""
        if len(frame) != struct.calcsize(_WIRE_FMT):
            raise ValueError(f"Expected {struct.calcsize(_WIRE_FMT)}-byte frame, got {len(frame)}")
        magic, version, flags, b_q, d_q, u_q, a_q, ts, raw_hash = struct.unpack(_WIRE_FMT, frame)
        if magic != _WIRE_MAGIC or version != _WIRE_VERSION:
            raise ValueError(f"Invalid wire header: magic={magic!r} version={version}")
        total = b_q + d_q + u_q
        if total == 0:
            raise ValueError("Corrupt frame: zero mass sum")
        b = b_q / total
        d = d_q / total
        u = max(0.0, 1.0 - b - d)
        a = a_q / _U16_MAX
        receipt_hex = raw_hash.hex() if any(raw_hash) else ""
        return cls(b, d, u, base_rate=a, receipt_hash=receipt_hex, timestamp_ms=ts), flags


def _is_hex(s: str) -> bool:
    if not s:
        return False
    try:
        int(s, 16)
        return True
    except ValueError:
        return False


def cumulative_fuse(o1: EpistemicOpinion, o2: EpistemicOpinion) -> EpistemicOpinion:
    """Jøsang Cumulative Fusion (omega_1 (+) omega_2) for independent evidence sources.

    Accumulates supporting/refuting receipts and drives uncertainty u -> 0.
    Handles dogmatic opinions (u1 == 0 and u2 == 0) via symmetric limit averaging.
    """
    u1, u2 = o1.uncertainty, o2.uncertainty
    ts = max(o1.timestamp_ms, o2.timestamp_ms)
    rhash = o2.receipt_hash or o1.receipt_hash

    if u1 <= 1e-12 and u2 <= 1e-12:
        # Limit as both uncertainties approach 0 (equal relative dogmatism gamma = 0.5)
        b = 0.5 * (o1.belief + o2.belief)
        d = 0.5 * (o1.disbelief + o2.disbelief)
        a = 0.5 * (o1.base_rate + o2.base_rate)
        return EpistemicOpinion(b, d, max(0.0, 1.0 - b - d), base_rate=a, receipt_hash=rhash, timestamp_ms=ts)

    denom = u1 + u2 - u1 * u2
    b = (o1.belief * u2 + o2.belief * u1) / denom
    d = (o1.disbelief * u2 + o2.disbelief * u1) / denom
    u = (u1 * u2) / denom

    if abs(u1 + u2 - 2.0 * u1 * u2) > 1e-12:
        a = (o1.base_rate * u2 + o2.base_rate * u1 - (o1.base_rate + o2.base_rate) * u1 * u2) / (
            u1 + u2 - 2.0 * u1 * u2
        )
    else:
        a = 0.5 * (o1.base_rate + o2.base_rate)

    return EpistemicOpinion(b, d, max(0.0, 1.0 - b - d), base_rate=a, receipt_hash=rhash, timestamp_ms=ts)


def fuse_many(opinions: Iterable[EpistemicOpinion]) -> EpistemicOpinion:
    """Fold an iterable of independent opinions via Cumulative Fusion."""
    it = iter(opinions)
    try:
        acc = next(it)
    except StopIteration:
        return EpistemicOpinion.vacuous()
    for op in it:
        acc = cumulative_fuse(acc, op)
    return acc


def trust_discount(source_trust: EpistemicOpinion, claim: EpistemicOpinion) -> EpistemicOpinion:
    """Jøsang Trust Discounting (omega_source (x) omega_claim).

    Attenuates an assertion by the empirical reliability of its emitter:
    an untrusted or uncertain model shifts claim mass into uncertainty u.
    """
    b = source_trust.belief * claim.belief
    d = source_trust.belief * claim.disbelief
    u = source_trust.disbelief + source_trust.uncertainty + source_trust.belief * claim.uncertainty
    return EpistemicOpinion(
        belief=b,
        disbelief=d,
        uncertainty=max(0.0, 1.0 - b - d),
        base_rate=claim.base_rate,
        receipt_hash=claim.receipt_hash or source_trust.receipt_hash,
        timestamp_ms=max(source_trust.timestamp_ms, claim.timestamp_ms),
    )


def temporal_decay(
    opinion: EpistemicOpinion,
    elapsed_seconds: float,
    half_life_seconds: float,
) -> EpistemicOpinion:
    """Bi-temporal uncertainty decay: unrefreshed facts gracefully return toward u = 1.0."""
    if elapsed_seconds <= 0 or half_life_seconds <= 0:
        return opinion
    factor = 0.5 ** (elapsed_seconds / half_life_seconds)
    b = opinion.belief * factor
    d = opinion.disbelief * factor
    u = max(0.0, 1.0 - b - d)
    return EpistemicOpinion(
        belief=b,
        disbelief=d,
        uncertainty=u,
        base_rate=opinion.base_rate,
        receipt_hash=opinion.receipt_hash,
        timestamp_ms=opinion.timestamp_ms,
    )


def conflict_score(o1: EpistemicOpinion, o2: EpistemicOpinion) -> float:
    """Continuous epistemic conflict kappa in [0, 1] between two opinions.

    Combines direct belief-vs-disbelief clash (b1*d2 + d1*b2) with certainty-weighted
    projected divergence, catching contradictory stale vs. fresh RAG claims cleanly.
    """
    direct_clash = o1.belief * o2.disbelief + o1.disbelief * o2.belief
    p_diff = abs(o1.projected_probability - o2.projected_probability)
    conjunctive_certainty = o1.certainty * o2.certainty
    return min(1.0, max(direct_clash, p_diff * conjunctive_certainty))


@dataclass(frozen=True)
class LatchEvaluation:
    """Non-Boolean continuous commit decision."""

    decision: DecisionState
    opinion: EpistemicOpinion
    conflict: float
    reason: str


def evaluate_commit(
    opinions: Iterable[EpistemicOpinion],
    *,
    min_belief: float = 0.75,
    max_uncertainty: float = 0.25,
    max_disbelief: float = 0.10,
    conflict_threshold: float = 0.35,
) -> LatchEvaluation:
    """Evaluate one or more evidence opinions without forcing a binary True/False collapse."""
    ops = list(opinions)
    if not ops:
        vac = EpistemicOpinion.vacuous()
        return LatchEvaluation("ABSTAIN_UNCERTAIN", vac, 0.0, "no_evidence_receipts")

    # Compute worst pairwise epistemic conflict across all provided sources
    max_conflict = 0.0
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            c = conflict_score(ops[i], ops[j])
            if c > max_conflict:
                max_conflict = c

    fused = fuse_many(ops)

    if max_conflict >= conflict_threshold:
        return LatchEvaluation(
            "CONFLICT_ESCALATE",
            fused,
            max_conflict,
            f"epistemic_conflict={max_conflict:.3f}>={conflict_threshold:.2f}",
        )
    if fused.disbelief >= min_belief and fused.uncertainty <= max_uncertainty:
        return LatchEvaluation(
            "REFUTE",
            fused,
            max_conflict,
            f"disproved_by_receipt(d={fused.disbelief:.3f},u={fused.uncertainty:.3f})",
        )
    if fused.belief >= min_belief and fused.uncertainty <= max_uncertainty and fused.disbelief <= max_disbelief:
        return LatchEvaluation(
            "COMMIT",
            fused,
            max_conflict,
            f"verified_commit(b={fused.belief:.3f},u={fused.uncertainty:.3f})",
        )
    return LatchEvaluation(
        "ABSTAIN_UNCERTAIN",
        fused,
        max_conflict,
        f"insufficient_evidence(b={fused.belief:.3f},d={fused.disbelief:.3f},u={fused.uncertainty:.3f})",
    )
