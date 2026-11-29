"""Deadkey Epistemic Quorum (`[Experimental]`) — Correlation-Discounted Subjective Logic Fusion,
Replay-Safe Frame Deduplication & Authenticated Off-Box `DK-KV` Witness Ledger.

Status: EXPERIMENTAL. Early single-cluster validation (`N=24` probes on a home LAN against a
simulated tamper/ungrounded workload) — kept separate from core `Sealed KV` security claims.

Design safeguards:
  1. Correlated-Model Anti-Inflation (`averaging_fuse` & `correlated_fuse`):
     Cumulative Fusion assumes evidential independence; two correlated models agreeing on a shared
     bias artificially crush uncertainty `u -> 0`. `averaging_fuse` (`rho=1.0`) is strictly
     idempotent (`averaging_fuse(op, op) == op`), and `correlated_fuse(op_a, op_b, rho)` smoothly
     interpolates between Cumulative (`rho=0.0`) and Averaging (`rho=1.0`).
  2. Per-Peer Monotonic Replay Protection (`QuorumSession`):
     Thread-safe LRU deduplication keyed by `(peer_id, slot_fp)` requiring `timestamp_ms > last_ts`
     (defeating both byte-exact UDP replays AND `+1 ms` timestamp-nudge replays), rejecting null
     wildcard `slot_fp` frames.
  3. Authenticated Off-Box `DK-KV` Witness Anchor (`QuorumWitnessLedger`):
     Requires a shared-key BLAKE2s-128 MAC proof on `pin_frame` (when `secret_key` is configured),
     rejects equal/older timestamps with differing roots, and supports append-only JSONL persistence.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .epistemic_algebra import EpistemicOpinion, conflict_score, cumulative_fuse
from .epistemic_ir_v2 import (
    FLAG_CONFLICT,
    FLAG_CONFORMAL_OK,
    FLAG_HAS_RECEIPT,
    FLAG_MERKLE_LOCKED,
    FLAG_STEER_ACTIVE,
    EpistemicFrameV2,
    build_frame_v2,
    uncertainty_to_cvec_scale,
)

FLAG_QUORUM = 1 << 7
_NULL_FP = b"\x00" * 16


def averaging_fuse(op_a: EpistemicOpinion, op_b: EpistemicOpinion) -> EpistemicOpinion:
    """Josang (2016) Averaging Belief Fusion for dependent/correlated sources (idempotent)."""
    u1 = max(0.0, min(1.0, float(op_a.uncertainty)))
    u2 = max(0.0, min(1.0, float(op_b.uncertainty)))
    b1 = max(0.0, min(1.0, float(op_a.belief)))
    b2 = max(0.0, min(1.0, float(op_b.belief)))
    d1 = max(0.0, min(1.0, float(op_a.disbelief)))
    d2 = max(0.0, min(1.0, float(op_b.disbelief)))
    a1 = max(0.0, min(1.0, float(op_a.base_rate)))
    a2 = max(0.0, min(1.0, float(op_b.base_rate)))

    denom = u1 + u2
    if denom > 1e-9:
        bf = (b1 * u2 + b2 * u1) / denom
        df = (d1 * u2 + d2 * u1) / denom
        uf = (2.0 * u1 * u2) / denom
        af = 0.5 * (a1 + a2)
    else:
        bf = 0.5 * (b1 + b2)
        df = 0.5 * (d1 + d2)
        uf = 0.0
        af = 0.5 * (a1 + a2)

    norm = bf + df + uf
    if norm > 0.0:
        bf, df, uf = bf / norm, df / norm, uf / norm
    return EpistemicOpinion(
        belief=bf,
        disbelief=df,
        uncertainty=uf,
        base_rate=af,
        receipt_hash=op_a.receipt_hash or op_b.receipt_hash,
        timestamp_ms=max(op_a.timestamp_ms, op_b.timestamp_ms),
    )


def correlated_fuse(
    op_a: EpistemicOpinion,
    op_b: EpistemicOpinion,
    *,
    rho: float = 0.35,
) -> EpistemicOpinion:
    """Correlation-discounted Subjective Logic fusion (`rho` in `[0.0, 1.0]`).

    - `rho = 0.0`: pure Cumulative Fusion (independent evidence).
    - `rho = 1.0`: pure Averaging Fusion (fully dependent/correlated sources; zero confidence inflation).
    """
    r = max(0.0, min(1.0, float(rho)))
    if r <= 0.0:
        return cumulative_fuse(op_a, op_b)
    if r >= 1.0:
        return averaging_fuse(op_a, op_b)
    cum = cumulative_fuse(op_a, op_b)
    avg = averaging_fuse(op_a, op_b)
    bf = (1.0 - r) * cum.belief + r * avg.belief
    df = (1.0 - r) * cum.disbelief + r * avg.disbelief
    uf = (1.0 - r) * cum.uncertainty + r * avg.uncertainty
    af = 0.5 * (cum.base_rate + avg.base_rate)
    norm = bf + df + uf
    if norm > 0.0:
        bf, df, uf = bf / norm, df / norm, uf / norm
    return EpistemicOpinion(
        belief=bf,
        disbelief=df,
        uncertainty=uf,
        base_rate=af,
        receipt_hash=op_a.receipt_hash or op_b.receipt_hash,
        timestamp_ms=max(op_a.timestamp_ms, op_b.timestamp_ms),
    )


def fuse_quorum_frames(
    local_frame: EpistemicFrameV2,
    peer_frame: EpistemicFrameV2,
    *,
    rho: float = 0.35,
    conflict_threshold: float = 0.35,
    u_threshold: float = 0.25,
    s_max: float = 3.0,
) -> tuple[EpistemicFrameV2, dict[str, Any]]:
    """Fuse two 64-byte `DK-v2` frames with correlation discounting and root-divergence detection.

    - Never fabricates a synthetic `MERKLE_LOCKED` root when two locked peers report different roots:
      divergent locked roots immediately set `FLAG_CONFLICT` and preserve `local_frame.merkle_root`.
    - Derives `FLAG_CONFLICT` / `FLAG_STEER_ACTIVE` freshly from `fused_op`, `kappa`, and root agreement
      rather than permanently OR-ing stale peer flags.
    """
    fused_op = correlated_fuse(local_frame.opinion, peer_frame.opinion, rho=rho)
    kappa = conflict_score(local_frame.opinion, peer_frame.opinion)

    roots_match = hmac.compare_digest(local_frame.merkle_root, peer_frame.merkle_root)
    both_locked = bool((local_frame.flags & FLAG_MERKLE_LOCKED) and (peer_frame.flags & FLAG_MERKLE_LOCKED))
    root_diverged = both_locked and (not roots_match)

    flags = FLAG_QUORUM
    if (local_frame.flags & FLAG_HAS_RECEIPT) or (peer_frame.flags & FLAG_HAS_RECEIPT):
        flags |= FLAG_HAS_RECEIPT
    if both_locked and roots_match:
        flags |= FLAG_MERKLE_LOCKED
    if (local_frame.flags & FLAG_CONFORMAL_OK) and (peer_frame.flags & FLAG_CONFORMAL_OK) and not root_diverged:
        flags |= FLAG_CONFORMAL_OK

    if kappa >= conflict_threshold or root_diverged:
        flags |= FLAG_CONFLICT

    scale = uncertainty_to_cvec_scale(fused_op.uncertainty, u_threshold=u_threshold, s_max=s_max)
    if scale > 0.0 or (flags & FLAG_CONFLICT):
        flags |= FLAG_STEER_ACTIVE
        if (flags & FLAG_CONFLICT) and scale < s_max * 0.75:
            scale = round(s_max * 0.75, 4)

    out_frame = EpistemicFrameV2(
        opinion=fused_op,
        timestamp_ms=max(local_frame.timestamp_ms, peer_frame.timestamp_ms),
        flags=flags,
        conformal_tau=max(local_frame.conformal_tau, peer_frame.conformal_tau),
        slot_fp=local_frame.slot_fp,
        merkle_root=local_frame.merkle_root,
    )
    diag = {
        "rho": round(rho, 4),
        "conflict_kappa": round(kappa, 5),
        "root_diverged": root_diverged,
        "conflict_escalated": bool(flags & FLAG_CONFLICT),
        "decision": out_frame.decision(),
        "steering_scale": scale,
        "local_u": round(local_frame.opinion.uncertainty, 4),
        "peer_u": round(peer_frame.opinion.uncertainty, 4),
        "fused_b": round(fused_op.belief, 4),
        "fused_d": round(fused_op.disbelief, 4),
        "fused_u": round(fused_op.uncertainty, 4),
    }
    return out_frame, diag


@dataclass
class QuorumSession:
    """Thread-safe, per-peer monotonic replay-safe 64B `DK-v2` frame accumulator for one slot."""

    slot_fp: bytes
    rho: float = 0.35
    conflict_threshold: float = 0.35
    u_threshold: float = 0.25
    s_max: float = 3.0
    max_seen: int = 256
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _seen_keys: "OrderedDict[tuple[str, bytes, bytes, int], None]" = field(default_factory=OrderedDict, init=False, repr=False)
    _peer_last_ts: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _current: Optional[EpistemicFrameV2] = field(default=None, init=False)
    _last_diag: dict[str, Any] = field(default_factory=dict, init=False)
    accepted_frames: int = field(default=0, init=False)
    dedup_dropped: int = field(default=0, init=False)
    slot_mismatch_dropped: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if len(self.slot_fp) != 16 or self.slot_fp == _NULL_FP:
            raise ValueError("QuorumSession requires a non-null 16-byte slot_fp")

    def ingest(self, frame: EpistemicFrameV2, *, peer_id: str = "default") -> dict[str, Any]:
        """Thread-safe, idempotent ingestion. Rejects null `slot_fp`, wrong `slot_fp`, exact replays,
        and non-monotonic timestamps from the same `peer_id`."""
        with self._lock:
            if frame.slot_fp == _NULL_FP:
                self.slot_mismatch_dropped += 1
                return {"accepted": False, "reason": "null_slot_fp"}
            if not hmac.compare_digest(frame.slot_fp, self.slot_fp):
                self.slot_mismatch_dropped += 1
                return {"accepted": False, "reason": "slot_fp_mismatch"}

            pid = (peer_id or "default").strip()
            ts = int(frame.timestamp_ms)
            key = (pid, frame.slot_fp, frame.merkle_root, ts)
            if key in self._seen_keys:
                self.dedup_dropped += 1
                return {"accepted": False, "reason": "duplicate_replay_dropped"}

            # Per-peer monotonic guard: prevents same peer re-voting on the same slot/turn!
            prev_ts = self._peer_last_ts.get(pid)
            if prev_ts is not None and ts <= prev_ts:
                self.dedup_dropped += 1
                return {"accepted": False, "reason": "non_monotonic_peer_replay"}

            self._seen_keys[key] = None
            if len(self._seen_keys) > self.max_seen:
                self._seen_keys.popitem(last=False)
            self._peer_last_ts[pid] = ts
            self.accepted_frames += 1

            if self._current is None:
                self._current = frame
                scale = uncertainty_to_cvec_scale(frame.opinion.uncertainty, u_threshold=self.u_threshold, s_max=self.s_max)
                conflict = bool(frame.flags & FLAG_CONFLICT)
                if conflict and scale < self.s_max * 0.75:
                    scale = round(self.s_max * 0.75, 4)
                self._last_diag = {
                    "rho": round(self.rho, 4),
                    "conflict_kappa": 0.0,
                    "root_diverged": False,
                    "conflict_escalated": conflict,
                    "decision": frame.decision(),
                    "steering_scale": scale,
                    "fused_b": round(frame.opinion.belief, 4),
                    "fused_d": round(frame.opinion.disbelief, 4),
                    "fused_u": round(frame.opinion.uncertainty, 4),
                }
                return {"accepted": True, "fused": False, "diag": dict(self._last_diag)}

            fused, diag = fuse_quorum_frames(
                self._current,
                frame,
                rho=self.rho,
                conflict_threshold=self.conflict_threshold,
                u_threshold=self.u_threshold,
                s_max=self.s_max,
            )
            self._current = fused
            self._last_diag = diag
            return {"accepted": True, "fused": True, "diag": dict(diag)}

    @property
    def frame(self) -> Optional[EpistemicFrameV2]:
        with self._lock:
            return self._current

    @property
    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "accepted_frames": self.accepted_frames,
                "dedup_dropped": self.dedup_dropped,
                "slot_mismatch_dropped": self.slot_mismatch_dropped,
                "diag": dict(self._last_diag),
                "frame_hex": self._current.pack().hex() if self._current is not None else "",
            }


def compute_witness_pin_mac(frame: EpistemicFrameV2, secret_key: bytes | str) -> bytes:
    """Compute a 16-byte shared-key BLAKE2s-128 MAC authorizing a `QuorumWitnessLedger.pin_frame` call."""
    kb = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
    if len(kb) < 16:
        raise ValueError("Witness secret_key must be >= 16 bytes")
    if len(kb) > 32:
        kb = hashlib.blake2s(b"DKWITKEY:" + kb, digest_size=32).digest()
    return hashlib.blake2s(b"DKWITPIN:" + frame.pack(), digest_size=16, key=kb).digest()


class QuorumWitnessLedger:
    """Authenticated off-box anchor pinning `DK-KV` `(slot_fp -> merkle_root, timestamp_ms)`.

    - Requires a valid shared-key MAC proof (`pin_mac`) when `secret_key` is configured.
    - Rejects equal or older timestamps unless `merkle_root` is identical (preventing same-ms overwrite).
    - Optional `ledger_path` persists pins append-only across host restarts.
    """

    def __init__(
        self,
        *,
        secret_key: Optional[bytes | str] = None,
        ledger_path: Optional[str | Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._secret_key = secret_key
        if secret_key is not None:
            kb = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
            if len(kb) < 16:
                raise ValueError("Witness secret_key must be >= 16 bytes")
        self._ledger_path = Path(ledger_path) if ledger_path else None
        self._pins: dict[bytes, tuple[bytes, int]] = {}
        if self._ledger_path and self._ledger_path.is_file():
            for line in self._ledger_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                sfp = bytes.fromhex(rec["slot_fp_hex"])
                mroot = bytes.fromhex(rec["merkle_root_hex"])
                ts = int(rec["timestamp_ms"])
                prev = self._pins.get(sfp)
                if prev is None or ts > prev[1]:
                    self._pins[sfp] = (mroot, ts)

    def pin_frame(self, frame: EpistemicFrameV2, *, pin_mac: Optional[bytes] = None) -> dict[str, Any]:
        if frame.slot_fp == _NULL_FP:
            return {"ok": False, "reason": "null_slot_fp"}
        if self._secret_key is not None:
            expected = compute_witness_pin_mac(frame, self._secret_key)
            if pin_mac is None or not hmac.compare_digest(expected, pin_mac):
                return {"ok": False, "reason": "invalid_pin_mac"}

        with self._lock:
            prev = self._pins.get(frame.slot_fp)
            ts = int(frame.timestamp_ms)
            if prev is not None:
                prev_root, prev_ts = prev
                if ts < prev_ts:
                    return {"ok": False, "reason": "rollback_timestamp_rejected", "pinned_ts": prev_ts}
                if ts == prev_ts and not hmac.compare_digest(frame.merkle_root, prev_root):
                    return {"ok": False, "reason": "same_timestamp_conflict_rejected", "pinned_ts": prev_ts}

            self._pins[frame.slot_fp] = (frame.merkle_root, ts)
            rec = {
                "ok": True,
                "slot_fp_hex": frame.slot_fp.hex(),
                "merkle_root_hex": frame.merkle_root.hex(),
                "timestamp_ms": ts,
            }
            if self._ledger_path is not None:
                self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self._ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
            return rec

    def verify_frame(self, frame: EpistemicFrameV2) -> tuple[bool, EpistemicFrameV2, str]:
        now_ms = int(time.time() * 1000)
        with self._lock:
            pinned = self._pins.get(frame.slot_fp)

        if pinned is None:
            f = build_frame_v2(
                EpistemicOpinion(belief=0.0, disbelief=0.0, uncertainty=1.0, base_rate=0.5),
                slot_fp=frame.slot_fp,
                merkle_root=frame.merkle_root,
                timestamp_ms=now_ms,
            )
            return False, f, "unpinned_slot"

        pinned_root, pinned_ts = pinned
        if hmac.compare_digest(frame.merkle_root, pinned_root) and int(frame.timestamp_ms) >= pinned_ts:
            f = EpistemicFrameV2(
                opinion=EpistemicOpinion(belief=0.97, disbelief=0.0, uncertainty=0.03, base_rate=0.5),
                timestamp_ms=now_ms,
                flags=FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK | FLAG_QUORUM,
                conformal_tau=0.0,
                slot_fp=frame.slot_fp,
                merkle_root=pinned_root,
            )
            return True, f, "witness_match"

        f = EpistemicFrameV2(
            opinion=EpistemicOpinion(belief=0.0, disbelief=0.99, uncertainty=0.01, base_rate=0.5),
            timestamp_ms=now_ms,
            flags=FLAG_CONFLICT | FLAG_STEER_ACTIVE | FLAG_QUORUM,
            conformal_tau=0.0,
            slot_fp=frame.slot_fp,
            merkle_root=pinned_root,
        )
        return False, f, "witness_root_tamper_mismatch"
