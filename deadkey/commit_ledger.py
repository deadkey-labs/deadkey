"""Deadkey Ed25519 Signed Commit Ledger & Detached Receipt Auditor (`v2.3.0`).

Zero-dependency Python 3.10+ standard-library implementation of RFC 8032 Ed25519
with automatic native Rust (`_deadkey_core` / `ed25519-dalek` + `rayon`) acceleration.

Provides:
  - `Ed25519Keypair` — key generation, seed derivation, JSON key/pubkey persistence
  - `ed25519_public_key`, `ed25519_sign`, `ed25519_verify`, `ed25519_verify_batch`
    (bit-exact RFC 8032 with strict canonical `S < L` + small-order rejection)
  - `CommitLedger` — append-only SHA-256 hash-chained, Ed25519-signed `.jsonl` ledger
    binding agent actions (SQL migrations, Terraform plans, CI deploys, KV restores,
    file writes) to Subjective Logic `(b, d, u, a)` opinions, optional 64B `DK-v2`
    wire frames, and artifact SHA-256 hashes
  - `create_detached_receipt` & `verify_detached_receipt` — self-contained offline
    `.dkreceipt.json` receipts verifiable with only a public key (and optional disk
    artifact hash binding)
  - `deadkey-audit` CLI (`keygen`, `record`, `verify`, `verify-receipt`, `inspect`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from ._native import get_native_core

LEDGER_VERSION = "dk-ledger/v1"
RECEIPT_VERSION = "dk-receipt/v1"
PRIVKEY_FORMAT = "deadkey-ed25519-private/v1"
PUBKEY_FORMAT = "deadkey-ed25519-public/v1"
GENESIS_PREV_HASH = "0" * 64
LEDGER_DOMAIN_SEP = b"DEADKEY-COMMIT-LEDGER-V1\x00"
RECEIPT_DOMAIN_SEP = b"DEADKEY-DETACHED-RECEIPT-V1\x00"
VALID_DECISIONS = ("COMMIT", "REFUSE", "DEFER", "ABSTAIN_OOD")

# ---------------------------------------------------------------------------
# Pure-Python RFC 8032 Ed25519 (zero external dependencies)
# ---------------------------------------------------------------------------

_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, -1, _P)) % _P
_D2 = (2 * _D) % _P
_I = pow(2, (_P - 1) // 4, _P)
_BY = (4 * pow(5, -1, _P)) % _P


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    y2 = (y * y) % _P
    u = (y2 - 1) % _P
    v = (_D * y2 + 1) % _P
    v3 = (v * v * v) % _P
    v7 = (v3 * v3 * v) % _P
    x = (u * v3 * pow((u * v7) % _P, (_P - 5) // 8, _P)) % _P
    vx2 = (v * x * x) % _P
    if vx2 == u:
        pass
    elif vx2 == (-u) % _P:
        x = (x * _I) % _P
    else:
        return None
    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BX = _recover_x(_BY, 0)
assert _BX is not None
_NEUTRAL = (0, 1, 1, 0)
_BASE = (_BX, _BY, 1, (_BX * _BY) % _P)


def _point_add(
    p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * _D2 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(s: int, pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    q = _NEUTRAL
    r = pt
    k = s
    while k > 0:
        if k & 1:
            q = _point_add(q, r)
        r = _point_add(r, r)
        k >>= 1
    return q


def _point_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return (x1 * z2 - x2 * z1) % _P == 0 and (y1 * z2 - y2 * z1) % _P == 0


def _point_encode(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, -1, _P)
    nx = (x * zi) % _P
    ny = (y * zi) % _P
    return (ny | ((nx & 1) << 255)).to_bytes(32, "little")


def _point_decode(enc: bytes) -> tuple[int, int, int, int] | None:
    if len(enc) != 32:
        return None
    val = int.from_bytes(enc, "little")
    sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _is_small_order(pt: tuple[int, int, int, int]) -> bool:
    p2 = _point_add(pt, pt)
    p4 = _point_add(p2, p2)
    p8 = _point_add(p4, p4)
    return _point_equal(p8, _NEUTRAL)


def _expand_seed(seed: bytes) -> tuple[int, bytes]:
    h = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    a = int.from_bytes(a_bytes, "little")
    return a, h[32:]


def _py_ed25519_public_key(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError(f"seed must be exactly 32 bytes, got {len(seed)}")
    a, _ = _expand_seed(seed)
    return _point_encode(_point_mul(a, _BASE))


def _py_ed25519_sign(seed: bytes, message: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError(f"seed must be exactly 32 bytes, got {len(seed)}")
    a, prefix = _expand_seed(seed)
    pk = _point_encode(_point_mul(a, _BASE))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_enc = _point_encode(_point_mul(r, _BASE))
    k = int.from_bytes(hashlib.sha512(r_enc + pk + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return r_enc + s.to_bytes(32, "little")


def _py_ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_pt = _point_decode(public_key)
    if a_pt is None or _is_small_order(a_pt):
        return False
    r_bytes = signature[:32]
    r_pt = _point_decode(r_bytes)
    if r_pt is None or _is_small_order(r_pt):
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _L
    lhs = _point_mul(s, _BASE)
    rhs = _point_add(r_pt, _point_mul(k, a_pt))
    return _point_equal(lhs, rhs)


# ---------------------------------------------------------------------------
# Public Ed25519 API (transparent Rust `_deadkey_core` fast-path)
# ---------------------------------------------------------------------------


def ed25519_backend() -> str:
    """Return `'rust_pyo3'` if Rust Ed25519 fast-path is active, else `'pure_python'`."""
    mod = get_native_core()
    if mod is not None and hasattr(mod, "py_ed25519_verify"):
        return "rust_pyo3"
    return "pure_python"


def ed25519_public_key(seed: bytes) -> bytes:
    """Derive 32-byte RFC 8032 Ed25519 public key from 32-byte private seed."""
    if len(seed) != 32:
        raise ValueError(f"seed must be exactly 32 bytes, got {len(seed)}")
    mod = get_native_core()
    if mod is not None and hasattr(mod, "py_ed25519_public_key"):
        return bytes(mod.py_ed25519_public_key(seed))
    return _py_ed25519_public_key(seed)


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    """Sign `message` with a 32-byte Ed25519 seed, returning a 64-byte RFC 8032 signature."""
    if len(seed) != 32:
        raise ValueError(f"seed must be exactly 32 bytes, got {len(seed)}")
    mod = get_native_core()
    if mod is not None and hasattr(mod, "py_ed25519_sign"):
        return bytes(mod.py_ed25519_sign(seed, message))
    return _py_ed25519_sign(seed, message)


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Strictly verify an RFC 8032 Ed25519 signature (canonical `S < L`, rejects torsion)."""
    mod = get_native_core()
    if mod is not None and hasattr(mod, "py_ed25519_verify"):
        return bool(mod.py_ed25519_verify(public_key, message, signature))
    return _py_ed25519_verify(public_key, message, signature)


def ed25519_verify_batch(items: Sequence[tuple[bytes, bytes, bytes]]) -> list[bool]:
    """Verify a batch of `(public_key, message, signature)` tuples (`rayon` parallel in Rust)."""
    if not items:
        return []
    mod = get_native_core()
    if mod is not None and hasattr(mod, "py_ed25519_verify_batch"):
        return [bool(x) for x in mod.py_ed25519_verify_batch(list(items))]
    return [_py_ed25519_verify(pk, msg, sig) for pk, msg, sig in items]


def compute_key_id(public_key: bytes) -> str:
    """Deterministic 16-hex-char BLAKE2s-64 fingerprint of an Ed25519 public key."""
    if len(public_key) != 32:
        raise ValueError(f"public_key must be 32 bytes, got {len(public_key)}")
    return hashlib.blake2s(public_key, digest_size=8).hexdigest()


# ---------------------------------------------------------------------------
# Keypair management
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ed25519Keypair:
    seed: bytes
    public_key: bytes
    key_id: str

    @classmethod
    def generate(cls) -> "Ed25519Keypair":
        return cls.from_seed(secrets.token_bytes(32))

    @classmethod
    def from_seed(cls, seed: bytes) -> "Ed25519Keypair":
        if len(seed) != 32:
            raise ValueError(f"seed must be 32 bytes, got {len(seed)}")
        pk = ed25519_public_key(seed)
        return cls(seed=seed, public_key=pk, key_id=compute_key_id(pk))

    def sign(self, message: bytes) -> bytes:
        return ed25519_sign(self.seed, message)

    def verify(self, message: bytes, signature: bytes) -> bool:
        return ed25519_verify(self.public_key, message, signature)

    def to_private_dict(self) -> dict[str, str]:
        return {
            "format": PRIVKEY_FORMAT,
            "key_id": self.key_id,
            "seed_hex": self.seed.hex(),
            "public_key_hex": self.public_key.hex(),
        }

    def to_public_dict(self) -> dict[str, str]:
        return {
            "format": PUBKEY_FORMAT,
            "key_id": self.key_id,
            "public_key_hex": self.public_key.hex(),
        }

    def save_private(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_private_dict(), indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
        return p

    def save_public(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_public_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_private(cls, path: str | Path) -> "Ed25519Keypair":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != PRIVKEY_FORMAT:
            raise ValueError(f"Unexpected private key format: {data.get('format')!r}")
        kp = cls.from_seed(bytes.fromhex(data["seed_hex"]))
        if data.get("public_key_hex") and data["public_key_hex"] != kp.public_key.hex():
            raise ValueError("Private key file public_key_hex mismatch")
        return kp


def load_public_key_hex(path_or_hex: str | Path) -> str:
    """Load a 64-hex-char Ed25519 public key from a `.pub.json` file or raw hex string."""
    s = str(path_or_hex).strip()
    if len(s) == 64:
        try:
            bytes.fromhex(s)
            return s.lower()
        except ValueError:
            pass
    p = Path(s)
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("format") not in (PUBKEY_FORMAT, PRIVKEY_FORMAT):
        raise ValueError(f"Unexpected key file format: {data.get('format')!r}")
    pk_hex = str(data["public_key_hex"]).strip().lower()
    if len(bytes.fromhex(pk_hex)) != 32:
        raise ValueError("public_key_hex must decode to 32 bytes")
    return pk_hex


# ---------------------------------------------------------------------------
# Canonical hashing & helpers
# ---------------------------------------------------------------------------


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON serialization (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    """Stream-compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _normalize_opinion(opinion: dict[str, Any] | None) -> dict[str, float]:
    if opinion is None:
        return {"b": 0.0, "d": 0.0, "u": 1.0, "a": 0.5}
    b = round(float(opinion.get("b", 0.0)), 6)
    d = round(float(opinion.get("d", 0.0)), 6)
    u = round(float(opinion.get("u", max(0.0, 1.0 - b - d))), 6)
    a = round(float(opinion.get("a", 0.5)), 6)
    return {"b": b, "d": d, "u": u, "a": a}


def _ledger_payload_fields(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": entry["version"],
        "seq": entry["seq"],
        "ts_ms": entry["ts_ms"],
        "prev_hash": entry["prev_hash"],
        "action": entry["action"],
        "target": entry["target"],
        "decision": entry["decision"],
        "opinion": entry["opinion"],
        "frame64_hex": entry.get("frame64_hex"),
        "receipt_hashes": entry["receipt_hashes"],
        "metadata": entry["metadata"],
        "key_id": entry["key_id"],
        "public_key_hex": entry["public_key_hex"],
    }


def _entry_signing_message(entry_hash_hex: str) -> bytes:
    return LEDGER_DOMAIN_SEP + bytes.fromhex(entry_hash_hex)


def compute_entry_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(LEDGER_DOMAIN_SEP + canonical_json_bytes(payload)).hexdigest()


# ---------------------------------------------------------------------------
# Append-Only Hash-Chained Signed Commit Ledger
# ---------------------------------------------------------------------------


@dataclass
class LedgerAuditResult:
    ok: bool
    ledger_path: str
    entries_checked: int
    valid_signatures: int
    chain_head_hash: str
    signer_key_ids: list[str]
    backend: str
    elapsed_ms: float
    first_bad_seq: int | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "ledger_path": self.ledger_path,
            "entries_checked": self.entries_checked,
            "valid_signatures": self.valid_signatures,
            "chain_head_hash": self.chain_head_hash,
            "signer_key_ids": self.signer_key_ids,
            "backend": self.backend,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "first_bad_seq": self.first_bad_seq,
            "errors": self.errors,
        }


class CommitLedger:
    """Append-only SHA-256 hash-chained, Ed25519-signed `.jsonl` commit ledger."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read_lines(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        raw = self.path.read_text(encoding="utf-8")
        for line_no, line in enumerate(raw.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} is not a JSON object")
            entries.append(obj)
        return entries

    def head(self) -> tuple[int, str]:
        """Return `(next_seq, prev_hash)` for appending to this ledger."""
        entries = self._read_lines()
        if not entries:
            return 0, GENESIS_PREV_HASH
        last = entries[-1]
        seq = int(last["seq"])
        if seq != len(entries) - 1:
            raise ValueError(f"Ledger sequence broken before append: expected {len(entries) - 1}, got {seq}")
        return seq + 1, str(last["entry_hash"])

    def append(
        self,
        keypair: Ed25519Keypair,
        *,
        action: str,
        target: str,
        decision: str = "COMMIT",
        opinion: dict[str, Any] | None = None,
        frame64: bytes | str | None = None,
        receipt_hashes: Sequence[str] = (),
        artifact_paths: Sequence[str | Path] = (),
        metadata: dict[str, Any] | None = None,
        ts_ms: int | None = None,
    ) -> dict[str, Any]:
        """Append one cryptographically hash-chained, Ed25519-signed commit record."""
        dec = decision.strip().upper()
        if dec not in VALID_DECISIONS:
            raise ValueError(f"decision must be one of {VALID_DECISIONS}, got {decision!r}")
        if not action.strip():
            raise ValueError("action must be non-empty")
        if not target.strip():
            raise ValueError("target must be non-empty")

        frame_hex: str | None = None
        if frame64 is not None:
            raw_f = bytes.fromhex(frame64) if isinstance(frame64, str) else bytes(frame64)
            if len(raw_f) != 64:
                raise ValueError(f"frame64 must be exactly 64 bytes, got {len(raw_f)}")
            if raw_f[:4] != b"DK\x02\x00":
                raise ValueError("frame64 missing canonical DK\\x02\\x00 magic")
            frame_hex = raw_f.hex()

        hashes: list[str] = [str(h).strip().lower() for h in receipt_hashes if str(h).strip()]
        meta_copy = dict(metadata or {})
        artifact_digests: dict[str, str] = {}
        for ap in artifact_paths:
            p = Path(ap)
            digest = sha256_file(p)
            hashes.append(f"sha256:{digest}")
            artifact_digests[p.name] = digest
        if artifact_digests:
            meta_copy.setdefault("artifacts", artifact_digests)

        next_seq, prev_hash = self.head()
        now_ms = int(time.time() * 1000) if ts_ms is None else int(ts_ms)
        payload: dict[str, Any] = {
            "version": LEDGER_VERSION,
            "seq": next_seq,
            "ts_ms": now_ms,
            "prev_hash": prev_hash,
            "action": action.strip(),
            "target": target.strip(),
            "decision": dec,
            "opinion": _normalize_opinion(opinion),
            "frame64_hex": frame_hex,
            "receipt_hashes": sorted(set(hashes)),
            "metadata": meta_copy,
            "key_id": keypair.key_id,
            "public_key_hex": keypair.public_key.hex(),
        }
        entry_hash = compute_entry_hash(payload)
        sig = keypair.sign(_entry_signing_message(entry_hash))
        entry = {
            **payload,
            "entry_hash": entry_hash,
            "signature_hex": sig.hex(),
        }

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return entry

    def verify(
        self,
        *,
        trusted_pubkeys: Iterable[str | bytes] | None = None,
    ) -> LedgerAuditResult:
        """Verify full hash-chain continuity, payload integrity, key trust, and Ed25519 signatures."""
        t0 = time.perf_counter()
        backend = ed25519_backend()
        trusted_set: set[str] | None = None
        if trusted_pubkeys is not None:
            trusted_set = set()
            for pk in trusted_pubkeys:
                if isinstance(pk, bytes):
                    trusted_set.add(pk.hex().lower())
                else:
                    trusted_set.add(load_public_key_hex(pk))

        if not self.path.exists():
            return LedgerAuditResult(
                ok=False,
                ledger_path=str(self.path),
                entries_checked=0,
                valid_signatures=0,
                chain_head_hash=GENESIS_PREV_HASH,
                signer_key_ids=[],
                backend=backend,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                first_bad_seq=0,
                errors=[f"Ledger file not found: {self.path}"],
            )

        try:
            entries = self._read_lines()
        except ValueError as exc:
            return LedgerAuditResult(
                ok=False,
                ledger_path=str(self.path),
                entries_checked=0,
                valid_signatures=0,
                chain_head_hash=GENESIS_PREV_HASH,
                signer_key_ids=[],
                backend=backend,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                first_bad_seq=0,
                errors=[str(exc)],
            )

        errors: list[str] = []
        first_bad: int | None = None
        expected_prev = GENESIS_PREV_HASH
        signers: set[str] = set()
        sig_batch: list[tuple[bytes, bytes, bytes]] = []
        sig_seqs: list[int] = []

        def _mark_err(seq_idx: int, msg: str) -> None:
            nonlocal first_bad
            if first_bad is None:
                first_bad = seq_idx
            errors.append(msg)

        for idx, entry in enumerate(entries):
            required = (
                "version",
                "seq",
                "ts_ms",
                "prev_hash",
                "action",
                "target",
                "decision",
                "opinion",
                "receipt_hashes",
                "metadata",
                "key_id",
                "public_key_hex",
                "entry_hash",
                "signature_hex",
            )
            missing = [k for k in required if k not in entry]
            if missing:
                _mark_err(idx, f"seq={idx}: missing required fields {missing}")
                continue

            if entry["version"] != LEDGER_VERSION:
                _mark_err(idx, f"seq={idx}: unsupported version {entry['version']!r}")
            if entry["seq"] != idx:
                _mark_err(idx, f"seq={idx}: non-monotonic seq={entry['seq']}")
            if entry["prev_hash"] != expected_prev:
                _mark_err(
                    idx,
                    f"seq={idx}: broken chain prev_hash={str(entry['prev_hash'])[:16]}... "
                    f"expected={expected_prev[:16]}...",
                )
            if entry["decision"] not in VALID_DECISIONS:
                _mark_err(idx, f"seq={idx}: invalid decision {entry['decision']!r}")

            if entry.get("frame64_hex") is not None:
                try:
                    fb = bytes.fromhex(str(entry["frame64_hex"]))
                    if len(fb) != 64 or fb[:4] != b"DK\x02\x00":
                        _mark_err(idx, f"seq={idx}: invalid 64B DK-v2 frame header")
                except ValueError:
                    _mark_err(idx, f"seq={idx}: malformed frame64_hex")

            pk_hex = str(entry["public_key_hex"]).lower()
            try:
                pk_bytes = bytes.fromhex(pk_hex)
                if len(pk_bytes) != 32:
                    raise ValueError("bad len")
                if compute_key_id(pk_bytes) != entry["key_id"]:
                    _mark_err(idx, f"seq={idx}: key_id does not match public_key_hex")
                signers.add(str(entry["key_id"]))
            except ValueError:
                _mark_err(idx, f"seq={idx}: invalid public_key_hex")
                pk_bytes = b""

            if trusted_set is not None and pk_hex not in trusted_set:
                _mark_err(idx, f"seq={idx}: untrusted signer public key {pk_hex[:16]}...")

            payload = _ledger_payload_fields(entry)
            recomputed = compute_entry_hash(payload)
            claimed_hash = str(entry["entry_hash"]).lower()
            if recomputed != claimed_hash:
                _mark_err(
                    idx,
                    f"seq={idx}: entry_hash mismatch (payload tampered; expected {recomputed[:16]}..., got {claimed_hash[:16]}...)",
                )

            try:
                sig_bytes = bytes.fromhex(str(entry["signature_hex"]))
                msg_bytes = _entry_signing_message(recomputed)
                if pk_bytes:
                    sig_batch.append((pk_bytes, msg_bytes, sig_bytes))
                    sig_seqs.append(idx)
            except ValueError:
                _mark_err(idx, f"seq={idx}: malformed signature_hex")

            expected_prev = claimed_hash

        verdicts = ed25519_verify_batch(sig_batch)
        valid_sigs = 0
        for seq_idx, ok_sig in zip(sig_seqs, verdicts):
            if ok_sig:
                valid_sigs += 1
            else:
                _mark_err(seq_idx, f"seq={seq_idx}: Ed25519 signature verification FAILED")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LedgerAuditResult(
            ok=(len(errors) == 0),
            ledger_path=str(self.path),
            entries_checked=len(entries),
            valid_signatures=valid_sigs,
            chain_head_hash=expected_prev,
            signer_key_ids=sorted(signers),
            backend=backend,
            elapsed_ms=elapsed_ms,
            first_bad_seq=first_bad,
            errors=errors,
        )


# ---------------------------------------------------------------------------
# Detached Offline Signed Receipts (`.dkreceipt.json`)
# ---------------------------------------------------------------------------


def create_detached_receipt(
    keypair: Ed25519Keypair,
    *,
    action: str,
    target: str,
    decision: str = "COMMIT",
    opinion: dict[str, Any] | None = None,
    artifact_paths: Sequence[str | Path] = (),
    metadata: dict[str, Any] | None = None,
    ledger_entry: dict[str, Any] | None = None,
    ts_ms: int | None = None,
) -> dict[str, Any]:
    """Build a self-contained Ed25519-signed detached commit receipt (`.dkreceipt.json`)."""
    dec = decision.strip().upper()
    if dec not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}, got {decision!r}")
    artifacts = {Path(ap).name: sha256_file(ap) for ap in artifact_paths}
    payload: dict[str, Any] = {
        "version": RECEIPT_VERSION,
        "ts_ms": int(time.time() * 1000) if ts_ms is None else int(ts_ms),
        "action": action.strip(),
        "target": target.strip(),
        "decision": dec,
        "opinion": _normalize_opinion(opinion),
        "artifacts": artifacts,
        "metadata": dict(metadata or {}),
        "ledger_ref": (
            {
                "seq": ledger_entry["seq"],
                "entry_hash": ledger_entry["entry_hash"],
                "prev_hash": ledger_entry["prev_hash"],
            }
            if ledger_entry is not None
            else None
        ),
        "key_id": keypair.key_id,
        "public_key_hex": keypair.public_key.hex(),
    }
    digest = hashlib.sha256(RECEIPT_DOMAIN_SEP + canonical_json_bytes(payload)).hexdigest()
    sig = keypair.sign(RECEIPT_DOMAIN_SEP + bytes.fromhex(digest))
    return {
        **payload,
        "receipt_hash": digest,
        "signature_hex": sig.hex(),
    }


def verify_detached_receipt(
    receipt: dict[str, Any] | str | Path,
    *,
    trusted_pubkeys: Iterable[str | bytes] | None = None,
    artifact_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Offline-verify a detached `.dkreceipt.json` signature, payload hash, trust pin, and disk artifacts."""
    t0 = time.perf_counter()
    backend = ed25519_backend()
    if isinstance(receipt, (str, Path)):
        data = json.loads(Path(receipt).read_text(encoding="utf-8"))
    else:
        data = dict(receipt)

    errors: list[str] = []
    required = (
        "version",
        "ts_ms",
        "action",
        "target",
        "decision",
        "opinion",
        "artifacts",
        "metadata",
        "key_id",
        "public_key_hex",
        "receipt_hash",
        "signature_hex",
    )
    missing = [k for k in required if k not in data]
    if missing:
        return {
            "ok": False,
            "backend": backend,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "errors": [f"Missing required receipt fields: {missing}"],
        }

    if data["version"] != RECEIPT_VERSION:
        errors.append(f"Unsupported receipt version: {data['version']!r}")

    pk_hex = str(data["public_key_hex"]).lower()
    try:
        pk_bytes = bytes.fromhex(pk_hex)
        if len(pk_bytes) != 32 or compute_key_id(pk_bytes) != data["key_id"]:
            errors.append("key_id does not match public_key_hex")
    except ValueError:
        errors.append("Malformed public_key_hex")
        pk_bytes = b""

    if trusted_pubkeys is not None:
        trusted = {
            pk.hex().lower() if isinstance(pk, bytes) else load_public_key_hex(pk)
            for pk in trusted_pubkeys
        }
        if pk_hex not in trusted:
            errors.append(f"Untrusted signer public key: {pk_hex[:16]}...")

    payload = {
        "version": data["version"],
        "ts_ms": data["ts_ms"],
        "action": data["action"],
        "target": data["target"],
        "decision": data["decision"],
        "opinion": data["opinion"],
        "artifacts": data["artifacts"],
        "metadata": data["metadata"],
        "ledger_ref": data.get("ledger_ref"),
        "key_id": data["key_id"],
        "public_key_hex": data["public_key_hex"],
    }
    recomputed = hashlib.sha256(RECEIPT_DOMAIN_SEP + canonical_json_bytes(payload)).hexdigest()
    if recomputed != str(data["receipt_hash"]).lower():
        errors.append("receipt_hash mismatch (payload tampered)")

    try:
        sig_bytes = bytes.fromhex(str(data["signature_hex"]))
        if not pk_bytes or not ed25519_verify(pk_bytes, RECEIPT_DOMAIN_SEP + bytes.fromhex(recomputed), sig_bytes):
            errors.append("Ed25519 signature verification FAILED")
    except ValueError:
        errors.append("Malformed signature_hex")

    expected_artifacts = data.get("artifacts") or {}
    artifacts_checked = 0
    for ap in artifact_paths:
        p = Path(ap)
        if not p.is_file():
            errors.append(f"Artifact file missing: {p}")
            continue
        actual_sha = sha256_file(p)
        expected_sha = expected_artifacts.get(p.name)
        if expected_sha is None:
            errors.append(f"Artifact {p.name!r} not attested in receipt")
        elif actual_sha != str(expected_sha).lower():
            errors.append(
                f"Artifact {p.name!r} SHA-256 mismatch (disk={actual_sha[:16]}..., receipt={str(expected_sha)[:16]}...)"
            )
        else:
            artifacts_checked += 1

    return {
        "ok": len(errors) == 0,
        "key_id": data.get("key_id"),
        "receipt_hash": recomputed,
        "action": data.get("action"),
        "target": data.get("target"),
        "decision": data.get("decision"),
        "artifacts_checked": artifacts_checked,
        "backend": backend,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# `deadkey-audit` CLI
# ---------------------------------------------------------------------------


def _parse_meta(pairs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--meta must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="deadkey-audit",
        description="Deadkey Ed25519 Signed Commit Ledger & Detached Receipt Auditor (0 MiB VRAM)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_kg = sub.add_parser("keygen", help="Generate an Ed25519 keypair (.key.json + .pub.json)")
    p_kg.add_argument("--out", required=True, help="Output prefix (writes <out>.key.json and <out>.pub.json)")
    p_kg.add_argument("--json", action="store_true")

    p_rec = sub.add_parser("record", help="Append a signed entry to a hash-chained commit ledger")
    p_rec.add_argument("--ledger", required=True, help="Path to .jsonl ledger file")
    p_rec.add_argument("--key", required=True, help="Path to Ed25519 private key (.key.json)")
    p_rec.add_argument("--action", required=True, help="Action class (e.g. sql_migration, terraform_apply, ci_deploy)")
    p_rec.add_argument("--target", required=True, help="Target resource/file/identifier")
    p_rec.add_argument("--decision", default="COMMIT", choices=VALID_DECISIONS)
    p_rec.add_argument("--belief", type=float, default=0.95)
    p_rec.add_argument("--disbelief", type=float, default=0.0)
    p_rec.add_argument("--uncertainty", type=float, default=0.05)
    p_rec.add_argument("--artifact", action="append", default=[], help="Disk artifact file to SHA-256 bind (repeatable)")
    p_rec.add_argument("--receipt-hash", action="append", default=[], help="Additional receipt hash (repeatable)")
    p_rec.add_argument("--frame64", default=None, help="Optional 128-hex-char 64B DK-v2 frame")
    p_rec.add_argument("--meta", action="append", default=[], help="Metadata key=value (repeatable)")
    p_rec.add_argument("--detached-out", default=None, help="Optional path to also write a detached .dkreceipt.json")
    p_rec.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify hash-chain and Ed25519 signatures of a ledger")
    p_ver.add_argument("--ledger", required=True, help="Path to .jsonl ledger file")
    p_ver.add_argument("--pubkey", action="append", default=None, help="Trusted public key file or hex (repeatable)")
    p_ver.add_argument("--json", action="store_true")

    p_vr = sub.add_parser("verify-receipt", help="Offline-verify a detached .dkreceipt.json (+ optional disk artifacts)")
    p_vr.add_argument("--receipt", required=True, help="Path to .dkreceipt.json")
    p_vr.add_argument("--pubkey", action="append", default=None, help="Trusted public key file or hex (repeatable)")
    p_vr.add_argument("--artifact", action="append", default=[], help="Disk artifact file to check against receipt")
    p_vr.add_argument("--json", action="store_true")

    p_ins = sub.add_parser("inspect", help="Inspect ledger summary, head hash, and signer key IDs")
    p_ins.add_argument("--ledger", required=True, help="Path to .jsonl ledger file")
    p_ins.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "keygen":
            kp = Ed25519Keypair.generate()
            priv_p = kp.save_private(f"{args.out}.key.json")
            pub_p = kp.save_public(f"{args.out}.pub.json")
            out = {
                "ok": True,
                "key_id": kp.key_id,
                "public_key_hex": kp.public_key.hex(),
                "private_key_path": str(priv_p),
                "public_key_path": str(pub_p),
                "backend": ed25519_backend(),
            }
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                print(f"[OK] Generated Ed25519 keypair key_id={kp.key_id} ({out['backend']})")
                print(f"     Private (keep secret): {priv_p}")
                print(f"     Public  (share/pin)  : {pub_p}")
            return 0

        if args.cmd == "record":
            kp = Ed25519Keypair.load_private(args.key)
            ledger = CommitLedger(args.ledger)
            opinion = {"b": args.belief, "d": args.disbelief, "u": args.uncertainty, "a": 0.5}
            meta = _parse_meta(args.meta)
            entry = ledger.append(
                kp,
                action=args.action,
                target=args.target,
                decision=args.decision,
                opinion=opinion,
                frame64=args.frame64,
                receipt_hashes=args.receipt_hash,
                artifact_paths=args.artifact,
                metadata=meta,
            )
            detached_path = None
            if args.detached_out:
                rec = create_detached_receipt(
                    kp,
                    action=args.action,
                    target=args.target,
                    decision=args.decision,
                    opinion=opinion,
                    artifact_paths=args.artifact,
                    metadata=meta,
                    ledger_entry=entry,
                    ts_ms=entry["ts_ms"],
                )
                dp = Path(args.detached_out)
                dp.parent.mkdir(parents=True, exist_ok=True)
                dp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                detached_path = str(dp)
            if args.json:
                print(json.dumps({"ok": True, "entry": entry, "detached_receipt": detached_path}, indent=2))
            else:
                print(
                    f"[OK] Recorded seq={entry['seq']} action={entry['action']} "
                    f"decision={entry['decision']} hash={entry['entry_hash'][:16]}... "
                    f"key_id={entry['key_id']}"
                )
                if detached_path:
                    print(f"     Detached receipt: {detached_path}")
            return 0

        if args.cmd == "verify":
            ledger = CommitLedger(args.ledger)
            res = ledger.verify(trusted_pubkeys=args.pubkey)
            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                tag = "PASS" if res.ok else "FAIL"
                print(
                    f"[{tag}] {res.entries_checked} entries checked | "
                    f"valid_sigs={res.valid_signatures}/{res.entries_checked} | "
                    f"head={res.chain_head_hash[:16]}... | "
                    f"backend={res.backend} ({res.elapsed_ms:.2f} ms)"
                )
                for err in res.errors:
                    print(f"       ERROR: {err}")
            return 0 if res.ok else 1

        if args.cmd == "verify-receipt":
            res = verify_detached_receipt(
                args.receipt,
                trusted_pubkeys=args.pubkey,
                artifact_paths=args.artifact,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                tag = "PASS" if res["ok"] else "FAIL"
                print(
                    f"[{tag}] receipt={str(res.get('receipt_hash', ''))[:16]}... "
                    f"action={res.get('action')} decision={res.get('decision')} "
                    f"artifacts_checked={res.get('artifacts_checked', 0)} "
                    f"backend={res['backend']} ({res['elapsed_ms']:.2f} ms)"
                )
                for err in res.get("errors", []):
                    print(f"       ERROR: {err}")
            return 0 if res["ok"] else 1

        if args.cmd == "inspect":
            ledger = CommitLedger(args.ledger)
            res = ledger.verify()
            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                print(f"Ledger : {res.ledger_path}")
                print(f"Status : {'VALID' if res.ok else 'TAMPERED / INVALID'}")
                print(f"Entries: {res.entries_checked} (valid_sigs={res.valid_signatures})")
                print(f"Head   : {res.chain_head_hash}")
                print(f"Signers: {', '.join(res.signer_key_ids) or 'none'}")
                print(f"Backend: {res.backend} ({res.elapsed_ms:.2f} ms)")
            return 0 if res.ok else 1
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
