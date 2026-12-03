"""Dual-Algorithm DSSE 1.0 Verifier (`Ed25519` + Android StrongBox `ES256 / NIST P-256`) (`0 MiB` VRAM).

Zero external Python dependencies (pure Python stdlib + optional Deadkey Rust Ed25519):
  - Parses standard Android KeyStore / Knox Vault StrongBox `SubjectPublicKeyInfo` (SPKI) DER/PEM
    or raw 65-byte SEC1 uncompressed `0x04 || X || Y` NIST P-256 (`secp256r1`) public keys.
  - Verifies BOTH ASN.1 DER signatures (exact format returned by Android `Signature.getInstance("SHA256withECDSA")`)
    and raw 64-byte IEEE P1363 `(r || s)` signatures over canonical DSSE 1.0 PAE (`"DSSEv1" SP ...`).
  - Also accepts standard `Ed25519` DSSE envelopes (workstation/server keys), enabling true
    multi-signature hardware-rooted quorum approvals (`Colossus Ed25519` + `Android StrongBox P-256`).
"""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Mapping, Sequence

from .dsse_envelope import dsse_pae, verify_dsse as verify_dsse_ed25519

# NIST P-256 (secp256r1 / prime256v1) domain parameters (FIPS 186-4)
_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_A = (_P - 3) % _P
_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5

# Exact 26-byte X.509 SPKI DER header for id-ecPublicKey + prime256v1 (uncompressed 65B bitstring)
_P256_SPKI_PREFIX = bytes.fromhex(
    "3059301306072a8648ce3d020106082a8648ce3d030107034200"
)


def _on_curve(pt: tuple[int, int] | None) -> bool:
    if pt is None:
        return False
    x, y = pt
    if not (0 <= x < _P and 0 <= y < _P):
        return False
    return (y * y - (x * x * x + _A * x + _B)) % _P == 0


def _pt_add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _P == 0:
            return None
        lam = ((3 * x1 * x1 + _A) * pow((2 * y1) % _P, -1, _P)) % _P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % _P, -1, _P)) % _P
    x3 = (lam * lam - x1 - x2) % _P
    y3 = (lam * (x1 - x3) - y1) % _P
    return (x3, y3)


def _scalar_mul(k: int, pt: tuple[int, int]) -> tuple[int, int] | None:
    k = k % _N
    if k == 0:
        return None
    res: tuple[int, int] | None = None
    addend: tuple[int, int] | None = pt
    while k:
        if k & 1:
            res = _pt_add(res, addend)
        addend = _pt_add(addend, addend)
        k >>= 1
    return res


def parse_p256_pubkey(key_input: bytes | str) -> tuple[int, int]:
    """Parse PEM SPKI, DER SPKI (91 bytes), or raw uncompressed SEC1 (65 bytes) P-256 public key."""
    if isinstance(key_input, str):
        s = key_input.strip()
        if "BEGIN PUBLIC KEY" in s:
            lines = [ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("-----")]
            raw = base64.b64decode("".join(lines))
        else:
            try:
                raw = bytes.fromhex(s)
            except ValueError:
                raw = base64.b64decode(s)
    else:
        raw = bytes(key_input)

    if len(raw) == 91 and raw.startswith(_P256_SPKI_PREFIX):
        sec1 = raw[len(_P256_SPKI_PREFIX):]
    elif len(raw) == 65 and raw[0] == 0x04:
        sec1 = raw
    else:
        raise ValueError(f"Unsupported P-256 public key encoding ({len(raw)} bytes)")

    if len(sec1) != 65 or sec1[0] != 0x04:
        raise ValueError("Expected uncompressed 65-byte SEC1 P-256 point (0x04 || X || Y)")
    x = int.from_bytes(sec1[1:33], "big")
    y = int.from_bytes(sec1[33:65], "big")
    pt = (x, y)
    if not _on_curve(pt):
        raise ValueError("Public key point is NOT on NIST P-256 curve")
    return pt


def _parse_ecdsa_sig(sig_bytes: bytes) -> tuple[int, int]:
    """Parse strict ASN.1 DER ECDSA signature (Android `SHA256withECDSA`) or 64-byte IEEE P1363 `(r||s)`."""
    if len(sig_bytes) == 64:
        return int.from_bytes(sig_bytes[:32], "big"), int.from_bytes(sig_bytes[32:], "big")
    if len(sig_bytes) < 8 or sig_bytes[0] != 0x30:
        raise ValueError("Invalid ECDSA signature: expected 64B raw or ASN.1 DER SEQUENCE")
    seq_len = sig_bytes[1]
    if seq_len + 2 != len(sig_bytes):
        raise ValueError("Invalid ASN.1 DER ECDSA sequence length")
    pos = 2
    vals: list[int] = []
    for _ in range(2):
        if pos + 2 > len(sig_bytes) or sig_bytes[pos] != 0x02:
            raise ValueError("Invalid ASN.1 DER INTEGER tag in ECDSA signature")
        ilen = sig_bytes[pos + 1]
        pos += 2
        if ilen == 0 or pos + ilen > len(sig_bytes):
            raise ValueError("Invalid ASN.1 DER INTEGER length in ECDSA signature")
        ibytes = sig_bytes[pos : pos + ilen]
        pos += ilen
        if ibytes[0] & 0x80:
            raise ValueError("Negative ASN.1 DER INTEGER in ECDSA signature")
        vals.append(int.from_bytes(ibytes, "big"))
    if pos != len(sig_bytes):
        raise ValueError("Trailing bytes in ASN.1 DER ECDSA signature")
    return vals[0], vals[1]


def verify_ecdsa_p256_sha256(message: bytes, sig_bytes: bytes, pubkey: bytes | str) -> bool:
    """Verify ECDSA-P256-SHA256 (`ES256`) signature over raw `message` bytes (fail-closed)."""
    try:
        Q = parse_p256_pubkey(pubkey)
        r, s = _parse_ecdsa_sig(sig_bytes)
        if not (1 <= r < _N and 1 <= s < _N):
            return False
        z = int.from_bytes(hashlib.sha256(message).digest(), "big")
        w = pow(s, -1, _N)
        u1 = (z * w) % _N
        u2 = (r * w) % _N
        R = _pt_add(_scalar_mul(u1, (_GX, _GY)), _scalar_mul(u2, Q))
        if R is None:
            return False
        return (R[0] % _N) == r
    except Exception:
        return False


def verify_dsse_dual(
    envelope: Mapping[str, Any] | str,
    *,
    trusted_ed25519_pubkeys: Sequence[bytes] = (),
    trusted_p256_pubkeys: Sequence[bytes | str] = (),
) -> dict[str, Any]:
    """Verify a DSSE 1.0 envelope against trusted Ed25519 AND/OR Android StrongBox P-256 (`ES256`) keys."""
    if isinstance(envelope, str):
        try:
            env = json.loads(envelope)
        except Exception as exc:
            return {"ok": False, "error": f"invalid_json:{exc}", "algorithm": None}
    else:
        env = dict(envelope)

    payload_type = str(env.get("payloadType") or "")
    payload_b64 = str(env.get("payload") or "")
    sigs = env.get("signatures")
    if not payload_type or not payload_b64 or not isinstance(sigs, list) or not sigs:
        return {"ok": False, "error": "malformed_dsse_envelope", "algorithm": None}

    try:
        payload_bytes = base64.b64decode(payload_b64, validate=True)
    except Exception as exc:
        return {"ok": False, "error": f"invalid_payload_b64:{exc}", "algorithm": None}

    pae = dsse_pae(payload_type, payload_bytes)
    verified_signers: list[dict[str, Any]] = []

    # 1. Check Ed25519 trusted keys (via canonical Deadkey DSSE verifier)
    if trusted_ed25519_pubkeys:
        ed_res = verify_dsse_ed25519(env, list(trusted_ed25519_pubkeys))
        if ed_res.get("ok"):
            verified_signers.append({
                "algorithm": "Ed25519",
                "keyid": str(ed_res.get("keyid") or ""),
            })

    # 2. Check Android StrongBox NIST P-256 (`ES256`) trusted keys
    for entry in sigs:
        if not isinstance(entry, Mapping):
            continue
        sig_b64 = str(entry.get("sig") or "")
        keyid = str(entry.get("keyid") or "")
        try:
            sig_raw = base64.b64decode(sig_b64, validate=True)
        except Exception:
            continue
        for pk in trusted_p256_pubkeys:
            if verify_ecdsa_p256_sha256(pae, sig_raw, pk):
                verified_signers.append({
                    "algorithm": "ES256-P256",
                    "keyid": keyid,
                })
                break

    if not verified_signers:
        return {
            "ok": False,
            "error": "no_trusted_signature_verified",
            "verified_signers": [],
            "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        }

    try:
        statement = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        statement = None

    return {
        "ok": True,
        "verified_signers": verified_signers,
        "algorithms": [s["algorithm"] for s in verified_signers],
        "payload_type": payload_type,
        "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "statement": statement,
    }
