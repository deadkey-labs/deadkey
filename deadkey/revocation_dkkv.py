"""Revocation-Aware `.dkkv` Instant-Boot & Dependency-Bound KV Snapshot Engine (Frontier 6 Exp 1).

Solves the deleted-fact resurrection vulnerability in signed KV-cache snapshots:
  Even if a `.dkkv` prefix snapshot carries a 100% valid Ed25519 / StrongBox DSSE
  signature and intact chunk Merkle root, unlearning or superseding a contributing
  fact in `ShardedDkSlotBank` does NOT erase that fact's influence from cached KV
  tensors.

This module binds every chunked `.dkkv` snapshot to:
  1. Consumer-derived runtime compatibility (`model_sha256`, `quant`, `kv_layout`,
     `rope_config`, `flash_attn_enabled`, `adapter_sha256`, `state_format_version`).
  2. Exact `contributing_facts` (`subject`, `predicate`, `value_sha16`) so:
     - Unrelated fact edits/unlearns -> `REUSE_OK` (0% false invalidation!)
     - Any contributing fact unlearned (`UNKNOWN_OOD`) -> `REJECT_REVOKED_DEPENDENCY`
     - Any contributing fact superseded (`CONTRADICTION`) -> `REJECT_STALE_DEPENDENCY`
  3. Parallel multi-core chunked Merkle integrity (64 KiB / 4 MiB chunks) with optional
     per-chunk `AES-256-GCM` AEAD (binding AAD = `snapshot_id|epoch|chunk_idx|len`,
     0.0244% tag overhead at 64 KiB, avoiding 64 MiB single-tag read amplification).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AESGCM
except Exception:
    _AESGCM = None  # type: ignore[assignment]

try:
    from .strongbox_dsse import verify_dsse_dual
except Exception:
    verify_dsse_dual = None  # type: ignore[assignment]


@dataclass(frozen=True)
class KvCompatContract:
    """Consumer-derived compatibility contract that MUST match on restore."""

    model_sha256: str
    quant: str
    kv_layout: str = "q8_0_fa_contiguous"
    rope_config: str = "yarn_1.0"
    flash_attn_enabled: bool = True
    adapter_sha256: str = "none"
    state_format_version: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:32]


@dataclass(frozen=True)
class FactDependency:
    """One epistemic fact slot that contributed to the cached KV prefix."""

    subject: str
    predicate: str
    value: str

    def value_sha16(self) -> str:
        return hashlib.sha256(self.value.strip().encode("utf-8")).hexdigest()[:16]

    def to_manifest_dict(self) -> dict[str, str]:
        return {
            "subject": self.subject.strip(),
            "predicate": self.predicate.strip(),
            "value": self.value.strip(),
            "value_sha16": self.value_sha16(),
        }


def _hash_chunk(idx_and_chunk: tuple[int, bytes]) -> bytes:
    idx, chunk = idx_and_chunk
    h = hashlib.blake2s(digest_size=16)
    h.update(idx.to_bytes(8, "little"))
    h.update(chunk)
    return h.digest()


def compute_chunked_merkle_root(
    payload: bytes,
    *,
    chunk_size: int = 65536,
    max_workers: int = 4,
) -> tuple[str, int]:
    """Compute parallel chunked BLAKE2s-128 Merkle root over `payload`."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if not payload:
        return hashlib.blake2s(b"", digest_size=16).hexdigest(), 0
    chunks = [
        (i, payload[off : off + chunk_size])
        for i, off in enumerate(range(0, len(payload), chunk_size))
    ]
    if len(chunks) >= 8 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(chunks))) as ex:
            leaves = list(ex.map(_hash_chunk, chunks))
    else:
        leaves = [_hash_chunk(c) for c in chunks]

    level = leaves
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(hashlib.blake2s(b"\x01" + left + right, digest_size=16).digest())
        level = nxt
    return level[0].hex(), len(chunks)


def _aead_aad(snapshot_id: str, ledger_epoch: int, chunk_idx: int, chunk_len: int) -> bytes:
    return f"dkkv/v2|{snapshot_id}|{ledger_epoch}|{chunk_idx}|{chunk_len}".encode("utf-8")


def _blake2s_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """Zero-dependency stdlib BLAKE2s-256 counter-mode keystream for Encrypt-then-MAC fallback."""
    out = bytearray()
    ctr = 0
    while len(out) < length:
        h = hashlib.blake2s(nonce + ctr.to_bytes(4, "little"), key=key, digest_size=32)
        out.extend(h.digest())
        ctr += 1
    return bytes(out[:length])


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).to_bytes(len(a), "big") if a else b""


def encrypt_chunks_aead(
    payload: bytes,
    *,
    key: bytes,
    snapshot_id: str,
    ledger_epoch: int,
    chunk_size: int = 65536,
) -> tuple[bytes, bytes, str]:
    """Encrypt payload in independent `chunk_size` chunks (AES-256-GCM if available, else BLAKE2s-EtM)."""
    if len(key) != 32:
        raise ValueError("AEAD requires a 32-byte key")
    nonce_prefix = secrets.token_bytes(8)  # 8B random prefix + 4B chunk_idx = unique 96-bit nonce
    out = bytearray()
    if _AESGCM is not None:
        aes = _AESGCM(key)
        for idx, off in enumerate(range(0, len(payload), chunk_size)):
            pt = payload[off : off + chunk_size]
            nonce = nonce_prefix + idx.to_bytes(4, "big")
            ct = aes.encrypt(nonce, pt, _aead_aad(snapshot_id, ledger_epoch, idx, len(pt)))
            out.extend(len(ct).to_bytes(4, "little"))
            out.extend(ct)
        return bytes(out), nonce_prefix, "aes-256-gcm"

    enc_key = hashlib.blake2s(b"enc", key=key, digest_size=32).digest()
    mac_key = hashlib.blake2s(b"mac", key=key, digest_size=32).digest()
    for idx, off in enumerate(range(0, len(payload), chunk_size)):
        pt = payload[off : off + chunk_size]
        nonce = nonce_prefix + idx.to_bytes(4, "big")
        aad = _aead_aad(snapshot_id, ledger_epoch, idx, len(pt))
        ks = _blake2s_keystream(enc_key, nonce, len(pt))
        ct = _xor_bytes(pt, ks)
        tag = hashlib.blake2s(nonce + aad + ct, key=mac_key, digest_size=16).digest()
        packed = ct + tag
        out.extend(len(packed).to_bytes(4, "little"))
        out.extend(packed)
    return bytes(out), nonce_prefix, "blake2s-etm"


def decrypt_chunks_aead(
    blob: bytes,
    *,
    key: bytes,
    nonce_prefix: bytes,
    snapshot_id: str,
    ledger_epoch: int,
    aead_alg: str = "aes-256-gcm",
) -> bytes:
    """Decrypt and authenticate per-chunk AEAD `.dkkv` payload (fail-closed on any bit flip)."""
    out = bytearray()
    pos = 0
    idx = 0
    n = len(blob)
    if aead_alg == "aes-256-gcm":
        if _AESGCM is None:
            raise RuntimeError("cryptography AESGCM unavailable")
        aes = _AESGCM(key)
        while pos < n:
            if pos + 4 > n:
                raise ValueError("Truncated AEAD chunk header")
            clen = int.from_bytes(blob[pos : pos + 4], "little")
            pos += 4
            if clen < 16 or pos + clen > n:
                raise ValueError("Invalid AEAD chunk length")
            ct = blob[pos : pos + clen]
            pos += clen
            pt_len = clen - 16
            nonce = nonce_prefix + idx.to_bytes(4, "big")
            pt = aes.decrypt(nonce, ct, _aead_aad(snapshot_id, ledger_epoch, idx, pt_len))
            out.extend(pt)
            idx += 1
        return bytes(out)

    import hmac

    enc_key = hashlib.blake2s(b"enc", key=key, digest_size=32).digest()
    mac_key = hashlib.blake2s(b"mac", key=key, digest_size=32).digest()
    while pos < n:
        if pos + 4 > n:
            raise ValueError("Truncated AEAD chunk header")
        clen = int.from_bytes(blob[pos : pos + 4], "little")
        pos += 4
        if clen < 16 or pos + clen > n:
            raise ValueError("Invalid AEAD chunk length")
        packed = blob[pos : pos + clen]
        pos += clen
        ct, tag = packed[:-16], packed[-16:]
        nonce = nonce_prefix + idx.to_bytes(4, "big")
        aad = _aead_aad(snapshot_id, ledger_epoch, idx, len(ct))
        expected = hashlib.blake2s(nonce + aad + ct, key=mac_key, digest_size=16).digest()
        if not hmac.compare_digest(tag, expected):
            raise ValueError(f"Chunk {idx} MAC verification failed")
        ks = _blake2s_keystream(enc_key, nonce, len(ct))
        out.extend(_xor_bytes(ct, ks))
        idx += 1
    return bytes(out)


def _dsse_pae(payload_type: str, payload: bytes) -> bytes:
    pt_b = payload_type.encode("utf-8")
    return b"DSSEv1 " + str(len(pt_b)).encode("ascii") + b" " + pt_b + b" " + str(len(payload)).encode("ascii") + b" " + payload


def _sign_manifest_ed25519(manifest_bytes: bytes, ed25519_priv_seed: bytes, keyid: str = "colossus-dkkv-v2") -> dict[str, Any]:
    import sys

    pub_pkg = Path(__file__).resolve().parent.parent / "dist" / "deadkey-public"
    if pub_pkg.is_dir() and str(pub_pkg) not in sys.path:
        sys.path.insert(0, str(pub_pkg))
    from deadkey.dsse_envelope import Ed25519Keypair, sign_dsse

    kp = Ed25519Keypair.from_seed(ed25519_priv_seed)
    return sign_dsse(kp, manifest_bytes, payload_type="application/vnd.in-toto+json")


def create_revocation_aware_dkkv(
    kv_payload: bytes,
    *,
    compat: KvCompatContract,
    contributing_facts: Sequence[FactDependency],
    ledger_epoch: int,
    signing_priv_seed: Optional[bytes] = None,
    signing_keyid: str = "colossus-dkkv-v2",
    chunk_size: int = 65536,
    aead_key: Optional[bytes] = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Seal a KV prefix snapshot with chunked Merkle root, optional AES-256-GCM, and dependency manifest."""
    t0 = time.perf_counter()
    snapshot_id = f"DKKV-{secrets.token_hex(6).upper()}"
    merkle_root, num_chunks = compute_chunked_merkle_root(
        kv_payload, chunk_size=chunk_size, max_workers=max_workers
    )
    stored_blob = kv_payload
    nonce_prefix_hex = ""
    aead_alg = "none"
    encrypted = False
    if aead_key is not None:
        stored_blob, nonce_prefix, aead_alg = encrypt_chunks_aead(
            kv_payload,
            key=aead_key,
            snapshot_id=snapshot_id,
            ledger_epoch=int(ledger_epoch),
            chunk_size=chunk_size,
        )
        nonce_prefix_hex = nonce_prefix.hex()
        encrypted = True

    manifest = {
        "schema": "deadkey.revocation_dkkv.v2",
        "snapshot_id": snapshot_id,
        "created_ts": time.time(),
        "ledger_epoch": int(ledger_epoch),
        "compat": compat.to_dict(),
        "compat_digest": compat.digest(),
        "total_bytes": len(kv_payload),
        "stored_bytes": len(stored_blob),
        "chunk_size": int(chunk_size),
        "num_chunks": int(num_chunks),
        "chunk_merkle_root": merkle_root,
        "encrypted_aead": encrypted,
        "aead_alg": aead_alg,
        "aead_nonce_prefix_hex": nonce_prefix_hex,
        "contributing_facts": [f.to_manifest_dict() for f in contributing_facts],
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    dsse_env = (
        _sign_manifest_ed25519(manifest_bytes, signing_priv_seed, keyid=signing_keyid)
        if signing_priv_seed is not None
        else None
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "snapshot_id": snapshot_id,
        "manifest": manifest,
        "dsse_envelope": dsse_env,
        "blob": stored_blob,
        "seal_ms": elapsed_ms,
    }


def verify_and_restore_dkkv(
    snapshot: dict[str, Any],
    *,
    expected_compat: KvCompatContract,
    slot_bank: Any,
    trusted_ed25519_pubkeys: Sequence[bytes] = (),
    trusted_p256_pubkeys: Sequence[str] = (),
    aead_key: Optional[bytes] = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Fail-closed revocation-aware `.dkkv` restore gate.

    Verifies:
      1. DSSE manifest signature (if trusted pubkeys supplied — fail-closed on tamper/wrong key).
      2. Consumer-derived compatibility contract (model/quant/adapter/FA/RoPE/KV layout).
      3. Live dependency check against `ShardedDkSlotBank`:
         - Every contributing fact MUST still return `MATCH`!
         - Unlearned contributing fact (`UNKNOWN_OOD`) -> `REJECT_REVOKED_DEPENDENCY`
         - Superseded contributing fact (`CONTRADICTION`) -> `REJECT_STALE_DEPENDENCY`
         - Unrelated facts added/deleted/mutated -> IGNORED (`REUSE_OK`, 0% false thrash!)
      4. Per-chunk AES-256-GCM decryption (if encrypted) + parallel chunked Merkle root match.
    """
    t0 = time.perf_counter()
    manifest = dict(snapshot.get("manifest") or {})
    dsse_env = snapshot.get("dsse_envelope")

    # 1. Authenticate manifest via DSSE dual-quorum when trusted keys are provided
    if trusted_ed25519_pubkeys or trusted_p256_pubkeys:
        if not dsse_env or verify_dsse_dual is None:
            return {
                "ok": False,
                "verdict": "REJECT_BAD_SIGNATURE",
                "reason": "Missing DSSE envelope or verifier",
                "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        vres = verify_dsse_dual(
            dsse_env,
            trusted_ed25519_pubkeys=list(trusted_ed25519_pubkeys),
            trusted_p256_pubkeys=list(trusted_p256_pubkeys),
        )
        if not vres.get("ok"):
            return {
                "ok": False,
                "verdict": "REJECT_BAD_SIGNATURE",
                "reason": str(vres.get("reason") or "DSSE verification failed"),
                "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        # Always trust the signed payload bytes inside the DSSE envelope, not caller-supplied dict!
        signed_payload = base64.b64decode(dsse_env["payload"])
        manifest = json.loads(signed_payload.decode("utf-8"))

    # 2. Consumer-derived compatibility contract check
    if manifest.get("compat_digest") != expected_compat.digest():
        return {
            "ok": False,
            "verdict": "REJECT_COMPAT_MISMATCH",
            "reason": f"Compat mismatch: manifest={manifest.get('compat_digest')} vs consumer={expected_compat.digest()}",
            "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # 3. Live Epistemic Dependency / Revocation Check against ShardedDkSlotBank
    #    (Checked BEFORE decrypting/copying hundreds of MB of KV payload!)
    revoked: list[dict[str, str]] = []
    stale: list[dict[str, str]] = []
    deps = manifest.get("contributing_facts") or []
    for dep in deps:
        subj = str(dep.get("subject") or "")
        pred = str(dep.get("predicate") or "")
        val = str(dep.get("value") or "")
        chk = slot_bank.check_surprise(subj, pred, val)
        st = str((chk.get("status") if isinstance(chk, dict) else getattr(chk, "status", None)) or "UNKNOWN_OOD")
        if st == "UNKNOWN_OOD":
            revoked.append({"subject": subj, "predicate": pred, "status": st})
        elif st != "MATCH":
            stale.append({"subject": subj, "predicate": pred, "status": st})

    if revoked:
        return {
            "ok": False,
            "verdict": "REJECT_REVOKED_DEPENDENCY",
            "reason": f"Contributing fact(s) unlearned/revoked: {revoked}",
            "revoked_facts": revoked,
            "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if stale:
        return {
            "ok": False,
            "verdict": "REJECT_STALE_DEPENDENCY",
            "reason": f"Contributing fact(s) superseded/contradicted: {stale}",
            "stale_facts": stale,
            "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # 4. Decrypt per-chunk AEAD (if enabled) + verify chunked Merkle root
    blob = snapshot.get("blob")
    if not isinstance(blob, (bytes, bytearray)):
        return {
            "ok": False,
            "verdict": "REJECT_TAMPER",
            "reason": "Missing binary payload",
            "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    raw_bytes = bytes(blob)
    if manifest.get("encrypted_aead"):
        if aead_key is None:
            return {
                "ok": False,
                "verdict": "REJECT_MISSING_KEY",
                "reason": "Snapshot requires AES-256-GCM decryption key",
                "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        try:
            raw_bytes = decrypt_chunks_aead(
                raw_bytes,
                key=aead_key,
                nonce_prefix=bytes.fromhex(str(manifest.get("aead_nonce_prefix_hex") or "")),
                snapshot_id=str(manifest.get("snapshot_id") or ""),
                ledger_epoch=int(manifest.get("ledger_epoch") or 0),
                aead_alg=str(manifest.get("aead_alg") or "aes-256-gcm"),
            )
        except Exception as exc:
            return {
                "ok": False,
                "verdict": "REJECT_TAMPER",
                "reason": f"AEAD authentication failed: {exc}",
                "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    calc_root, calc_chunks = compute_chunked_merkle_root(
        raw_bytes,
        chunk_size=int(manifest.get("chunk_size") or 65536),
        max_workers=max_workers,
    )
    if calc_root != manifest.get("chunk_merkle_root") or calc_chunks != int(manifest.get("num_chunks") or 0):
        return {
            "ok": False,
            "verdict": "REJECT_TAMPER",
            "reason": f"Merkle root mismatch: calc={calc_root} vs manifest={manifest.get('chunk_merkle_root')}",
            "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    return {
        "ok": True,
        "verdict": "REUSE_OK",
        "snapshot_id": manifest.get("snapshot_id"),
        "checked_dependencies": len(deps),
        "restored_bytes": len(raw_bytes),
        "encrypted_aead": bool(manifest.get("encrypted_aead")),
        "restore_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "kv_payload": raw_bytes,
    }
