"""Deadkey Sealed KV (`DK-KV v1`) — Tamper-Evident, Memory-Epoch-Bound Integrity for `llama.cpp` KV Slot Files.

Zero external dependencies (Python 3.10+ standard library). Cross-platform (Linux, macOS, Windows).
Zero format breakage for stock `llama.cpp` `--slot-save-path` (`qsgg`) KV slot files.

Honest Threat Model & Security Scope:
  - What `DK-KV` defends against: tampering with KV slot files on disk, accidental disk corruption,
    restoring stale/rolled-back snapshots (`max_age_s`), restoring a snapshot into the wrong model
    or mismatched `control_vector_scale`, and restoring a snapshot after bi-temporal facts in
    `MemoryStore` have been updated or superseded (`memory_epoch_fp`).
  - What `DK-KV` does NOT defend against:
    * Prompt-injection / KV-poisoning attacks where the model *honestly computes* poisoned KV from
      attacker-influenced input text (`HijackKV`, `R2ECAP`, `Latent-in-the-Middle`) — `DK-KV` will
      seal honestly computed KV as valid.
    * Without `secret_key` (unkeyed default), the header tag is a plain hash: it detects accidental
      corruption only, NOT a deliberate attacker with write access who can simply re-seal the file.
    * With `secret_key` (>= 16 bytes), `DK-KV` provides **shared-key software integrity** (keyed
      BLAKE2s-128 MAC): anyone holding the shared key can seal a file (asymmetric signatures would
      be needed to prove which specific machine or user sealed it).
    * This is **NOT** GPU hardware TEE attestation (e.g. NVIDIA CC / TDX) and does **NOT** prove
      which model weights actually executed.
    * Between Deadkey's verification and `llama-server` reading the file path, a local attacker with
      write access to the slot directory retains a filesystem TOCTOU window.
    * BLAKE2s-128 provides 64-bit collision resistance (~2^64).

Binary layout of `.dkkv` sidecar (`192 + 16*N` bytes):
  [0..112)          : Authenticated metadata (`DKKV`, version=1, chunk geometry, file_size,
                      created_ms, slot_id, token_count, cvec_scale, half_life_s, 4 KiB qsgg
                      header_fp, model_fp, memory_epoch_fp, merkle_root)
  [112..128)        : header_mac = BLAKE2s-128("DKKVHDR:" || hdr[0..112), key=secret_key or unkeyed)
  [128..192)        : Embedded canonical 64-byte `DKFrameV2` (`deadkey.epistemic_ir_v2`)
  [192..192 + N*16) : Contiguous array of N x 16-byte BLAKE2s-128 chunk leaves:
                      leaf[i] = BLAKE2s-128("DKKVCHK:" || u32_le(i) || chunk_bytes[i])
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import hmac
import json
import math
import os
import secrets
import sqlite3
import struct
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

from ._native import get_native_core
from .epistemic_algebra import EpistemicOpinion, temporal_decay
from .epistemic_ir_v2 import (
    FLAG_CONFLICT,
    FLAG_CONFORMAL_OK,
    FLAG_DECAYED,
    FLAG_HAS_RECEIPT,
    FLAG_MERKLE_LOCKED,
    FLAG_STEER_ACTIVE,
    EpistemicFrameV2,
    ProvenanceLattice,
    blake2s_128,
    slot_fingerprint,
)

DKKV_MAGIC = b"DKKV"
DKKV_VERSION = 1
DKKV_DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB chunks
DKKV_HEADER_FP_BYTES = 4096
DKKV_MIN_SECRET_KEY_BYTES = 16

# 192-byte packed header layout:
#   4s I I I Q Q I I f f 16s 16s 16s 16s 16s 64s
DKKV_HEADER_PREFIX_STRUCT = struct.Struct("<4sIIIQQIIff16s16s16s16s")  # 112 bytes
DKKV_HEADER_STRUCT = struct.Struct("<4sIIIQQIIff16s16s16s16s16s64s")  # 192 bytes exact
if DKKV_HEADER_PREFIX_STRUCT.size != 112 or DKKV_HEADER_STRUCT.size != 192:
    raise RuntimeError("DKKV header struct layout mismatch")

DKKV_OK = 0
DKKV_ERR_INVALID_ARG = -1
DKKV_ERR_IO_KV = -2
DKKV_ERR_IO_SIDECAR = -3
DKKV_ERR_BAD_MAGIC = -4
DKKV_ERR_HEADER_MAC = -5
DKKV_ERR_MERKLE_ROOT = -6
DKKV_ERR_SIZE_MISMATCH = -7
DKKV_ERR_MODEL_MISMATCH = -8
DKKV_ERR_EPOCH_STALE = -9
DKKV_ERR_CVEC_MISMATCH = -10
DKKV_ERR_HEADER_FP = -11
DKKV_ERR_CHUNK_TAMPER = -12
DKKV_ERR_TRUNCATED = -13
DKKV_ERR_STALE_SEAL = -14

DKKV_STATUS_NAMES: dict[int, str] = {
    DKKV_OK: "ok",
    DKKV_ERR_INVALID_ARG: "invalid_arg",
    DKKV_ERR_IO_KV: "io_kv_error",
    DKKV_ERR_IO_SIDECAR: "io_sidecar_error",
    DKKV_ERR_BAD_MAGIC: "bad_magic_or_version",
    DKKV_ERR_HEADER_MAC: "header_mac_tamper",
    DKKV_ERR_MERKLE_ROOT: "merkle_root_tamper",
    DKKV_ERR_SIZE_MISMATCH: "file_size_mismatch",
    DKKV_ERR_MODEL_MISMATCH: "model_fingerprint_mismatch",
    DKKV_ERR_EPOCH_STALE: "memory_epoch_stale",
    DKKV_ERR_CVEC_MISMATCH: "cvec_scale_mismatch",
    DKKV_ERR_HEADER_FP: "qsgg_header_prefix_tamper",
    DKKV_ERR_CHUNK_TAMPER: "chunk_merkle_tamper",
    DKKV_ERR_TRUNCATED: "sidecar_truncated",
    DKKV_ERR_STALE_SEAL: "seal_age_exceeded",
}

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def sidecar_path_for(kv_path: str | Path) -> Path:
    return Path(str(Path(kv_path)) + ".dkkv")


def _validate_slot_filename(kv_dir: Path, filename: str) -> Path:
    """Reject directory traversal (`..`, `/`, `\\`) and ensure resolved path stays inside `kv_dir`."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or filename in (".", ".."):
        raise ValueError(f"Unsafe slot filename: {filename!r}")
    base = kv_dir.resolve()
    target = (base / filename).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Slot path escapes kv_dir: {filename!r}") from exc
    return target


def model_fingerprint(model_id: str) -> bytes:
    """Deterministic 16-byte BLAKE2s-128 fingerprint of model name / GGUF identifier."""
    s = (model_id or "").strip()
    if not s:
        return b"\x00" * 16
    return blake2s_128(b"DKMODEL:" + s.encode("utf-8"))


def _normalize_key(secret_key: Optional[bytes | str]) -> tuple[bytes, bool]:
    """Validate optional shared secret key.

    - `None`: unkeyed integrity mode (accidental corruption only, NOT adversarial MAC).
    - Non-None: MUST be >= 16 bytes; empty or short keys fail closed instead of silently downgrading.
    """
    if secret_key is None:
        return b"", True
    kb = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
    if len(kb) < DKKV_MIN_SECRET_KEY_BYTES:
        return b"", False
    if len(kb) > 32:
        return hashlib.blake2s(b"DKKVKEY:" + kb, digest_size=32).digest(), True
    return kb, True


def memory_epoch_fingerprint(store: Any, *, secret_key: Optional[bytes | str] = None) -> bytes:
    """Compute a 16-byte BLAKE2s-128 epoch fingerprint over ALL structural state of a `MemoryStore`.

    Security properties:
      - Covers ALL rows (no `LIMIT 512` truncation) across `core_blocks`, `semantic_facts`,
        and `entity_claims`.
      - Hashes structural identifiers, statuses, timestamps, and content hashes ONLY (never raw
        private fact text), preventing offline PII dictionary attacks against `.dkkv` sidecars.
      - Optional `secret_key` salts the digest via keyed BLAKE2s-128.
      - Fails closed (raises `RuntimeError` / `sqlite3.Error`) if the store is missing a DB
        connection or SQLite errors occur, tolerating only `no such table` for partial schemas.
    """
    if store is None:
        raise ValueError("store must not be None")
    conn = getattr(store, "conn", None)
    if conn is None:
        raise RuntimeError("MemoryStore has no active SQLite connection")
    key_b, key_ok = _normalize_key(secret_key)
    if not key_ok:
        raise ValueError(f"secret_key must be >= {DKKV_MIN_SECRET_KEY_BYTES} bytes")
    lock = getattr(store, "_lock", None)

    def _compute() -> bytes:
        h = hashlib.blake2s(b"DKMEMEPOCH_V2:", digest_size=16, key=key_b) if key_b else hashlib.blake2s(b"DKMEMEPOCH_V2:", digest_size=16)
        tables_seen = 0

        try:
            rows_cb = conn.execute(
                "SELECT block_key, sha256, updated_at FROM core_blocks ORDER BY block_key ASC"
            ).fetchall()
            tables_seen += 1
            h.update(f"CB_N:{len(rows_cb)}|".encode("ascii"))
            for r in rows_cb:
                h.update(f"CB:{r[0]}:{r[1]}:{r[2]}|".encode("utf-8", errors="ignore"))
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc).lower():
                raise

        try:
            rows_sf = conn.execute(
                "SELECT id, status, valid_from, valid_to, length(fact) FROM semantic_facts ORDER BY id ASC"
            ).fetchall()
            tables_seen += 1
            h.update(f"SF_N:{len(rows_sf)}|".encode("ascii"))
            for r in rows_sf:
                h.update(f"SF:{r[0]}:{r[1]}:{r[2]}:{r[3]}:{r[4]}|".encode("utf-8", errors="ignore"))
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc).lower():
                raise

        try:
            rows_ec = conn.execute(
                "SELECT id, status, value_hash, obs_count, updated_ts FROM entity_claims ORDER BY id ASC"
            ).fetchall()
            tables_seen += 1
            h.update(f"EC_N:{len(rows_ec)}|".encode("ascii"))
            for r in rows_ec:
                h.update(f"EC:{r[0]}:{r[1]}:{r[2]}:{r[3]}:{r[4]}|".encode("utf-8", errors="ignore"))
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc).lower():
                raise

        if tables_seen == 0:
            raise RuntimeError("Database contains none of core_blocks, semantic_facts, or entity_claims")
        return h.digest()

    if lock is not None:
        with lock:
            return _compute()
    return _compute()


def tier_a_interior_detection_prob(
    chunk_count: int,
    spot_chunks: int,
    tampered_interior_chunks: int = 1,
) -> float:
    """Exact probability that Tier A random interior spot-checks catch `m` corrupted interior chunks.

    Chunk 0 (header/prompt prefix) and chunk N-1 (tail) are always checked (`p = 1.0`).
    For interior chunks `1 .. N-2`, Tier A samples `k_int = max(0, min(spot_chunks, N) - 2)` chunks
    without replacement: `1 - C(n_int - m, k_int) / C(n_int, k_int)`.
    """
    n_int = max(0, int(chunk_count) - 2)
    if n_int == 0:
        return 1.0
    k_int = max(0, min(int(spot_chunks), int(chunk_count)) - 2)
    m = max(0, min(int(tampered_interior_chunks), n_int))
    if m == 0 or k_int == 0:
        return 0.0
    if k_int + m > n_int:
        return 1.0
    p_miss = math.comb(n_int - m, k_int) / math.comb(n_int, k_int)
    return round(1.0 - p_miss, 6)


def _compute_header_mac(prefix112: bytes, secret_key: bytes = b"") -> bytes:
    if secret_key:
        return hashlib.blake2s(b"DKKVHDR:" + prefix112, digest_size=16, key=secret_key).digest()
    return hashlib.blake2s(b"DKKVHDR:" + prefix112, digest_size=16).digest()


def _hash_chunk_leaf(chunk_idx: int, chunk_bytes: bytes) -> bytes:
    h = hashlib.blake2s(b"DKKVCHK:" + struct.pack("<I", int(chunk_idx)), digest_size=16)
    h.update(chunk_bytes)
    return h.digest()


def compute_merkle_root(leaves: list[bytes]) -> bytes:
    """ProvenanceLattice-compatible BLAKE2s-128 Merkle root over 16-byte chunk leaves."""
    if not leaves:
        return blake2s_128(b"DKEMPTY")
    if len(leaves) >= 8:
        native = get_native_core()
        if native is not None:
            return bytes(native.py_merkle_root(leaves))
    level = list(leaves)
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            l_node = level[i]
            r_node = level[i + 1] if (i + 1) < len(level) else l_node
            nxt.append(ProvenanceLattice.hash_pair(l_node, r_node))
        level = nxt
    return level[0]


def _build_conflict_frame(slot_fp: bytes, merkle_root: bytes, ts_ms: int) -> EpistemicFrameV2:
    return EpistemicFrameV2(
        opinion=EpistemicOpinion(belief=0.0, disbelief=0.99, uncertainty=0.01, base_rate=0.5, timestamp_ms=ts_ms),
        timestamp_ms=ts_ms,
        flags=FLAG_CONFLICT | FLAG_STEER_ACTIVE,
        conformal_tau=0.0,
        slot_fp=slot_fp if len(slot_fp) == 16 else (b"\x00" * 16),
        merkle_root=merkle_root if len(merkle_root) == 16 else (b"\x00" * 16),
    )


def _read_chunk_at(path: Path, offset: int, length: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(offset)
        return fh.read(length)


def _select_spot_chunks(chunk_count: int, spot_chunks: int, seed: int) -> list[int]:
    k = max(1, min(int(spot_chunks), int(chunk_count)))
    targets: list[int] = [0]
    if chunk_count > 1 and len(targets) < k:
        targets.append(chunk_count - 1)
    rng = int(seed) & 0xFFFFFFFFFFFFFFFF
    if rng == 0:
        rng = 0x9E3779B97F4A7C15
    guard = 0
    while len(targets) < k and guard < k * 16 + 64:
        rng ^= (rng >> 12) & 0xFFFFFFFFFFFFFFFF
        rng ^= (rng << 25) & 0xFFFFFFFFFFFFFFFF
        rng ^= (rng >> 27) & 0xFFFFFFFFFFFFFFFF
        r = (rng * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
        c = int(r % chunk_count)
        if c not in targets:
            targets.append(c)
        guard += 1
    for c in range(chunk_count):
        if len(targets) >= k:
            break
        if c not in targets:
            targets.append(c)
    return targets


def _frame_opinion_dict(frame: EpistemicFrameV2) -> dict[str, Any]:
    return {
        "b": round(frame.opinion.belief, 4),
        "d": round(frame.opinion.disbelief, 4),
        "u": round(frame.opinion.uncertainty, 4),
        "a": round(frame.opinion.base_rate, 4),
        "flags": frame.flags,
        "decision": frame.decision(),
        "steering_scale": frame.steering_scale,
    }


def read_kv_header(sidecar_path: str | Path, *, secret_key: Optional[bytes | str] = None) -> dict[str, Any]:
    """Read and constant-time MAC-validate a `.dkkv` 192-byte header (bounded read, no full-file OOM)."""
    key_b, key_ok = _normalize_key(secret_key)
    if not key_ok:
        return {"ok": False, "status_code": DKKV_ERR_INVALID_ARG, "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG]}
    p = Path(sidecar_path)
    try:
        if not p.is_file():
            return {"ok": False, "status_code": DKKV_ERR_IO_SIDECAR, "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_SIDECAR]}
        with p.open("rb") as fh:
            raw_hdr = fh.read(DKKV_HEADER_STRUCT.size)
    except OSError:
        return {"ok": False, "status_code": DKKV_ERR_IO_SIDECAR, "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_SIDECAR]}

    if len(raw_hdr) < DKKV_HEADER_STRUCT.size:
        return {"ok": False, "status_code": DKKV_ERR_TRUNCATED, "status": DKKV_STATUS_NAMES[DKKV_ERR_TRUNCATED]}

    (
        magic, version, chunk_size, chunk_count, file_size, created_ms,
        slot_id, token_count, cvec_scale, half_life_s,
        header_fp, model_fp, mem_epoch_fp, merkle_root, header_mac, frame_raw,
    ) = DKKV_HEADER_STRUCT.unpack_from(raw_hdr, 0)

    if magic != DKKV_MAGIC or version != DKKV_VERSION:
        return {"ok": False, "status_code": DKKV_ERR_BAD_MAGIC, "status": DKKV_STATUS_NAMES[DKKV_ERR_BAD_MAGIC]}
    if not (math.isfinite(cvec_scale) and math.isfinite(half_life_s)):
        return {"ok": False, "status_code": DKKV_ERR_INVALID_ARG, "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG]}

    calc_mac = _compute_header_mac(raw_hdr[:112], key_b)
    if not hmac.compare_digest(calc_mac, header_mac):
        return {"ok": False, "status_code": DKKV_ERR_HEADER_MAC, "status": DKKV_STATUS_NAMES[DKKV_ERR_HEADER_MAC]}

    return {
        "ok": True,
        "status_code": DKKV_OK,
        "status": "ok",
        "keyed_mac": bool(key_b),
        "version": int(version),
        "chunk_size": int(chunk_size),
        "chunk_count": int(chunk_count),
        "file_size": int(file_size),
        "created_ms": int(created_ms),
        "slot_id": int(slot_id),
        "token_count": int(token_count),
        "cvec_scale": round(float(cvec_scale), 4),
        "half_life_s": round(float(half_life_s), 1),
        "header_fp_hex": header_fp.hex(),
        "model_fp_hex": model_fp.hex(),
        "memory_epoch_fp_hex": mem_epoch_fp.hex(),
        "merkle_root_hex": merkle_root.hex(),
        "header_mac_hex": header_mac.hex(),
        "frame_hex": frame_raw.hex(),
    }


def seal_kv_file(
    kv_path: str | Path,
    *,
    sidecar_path: Optional[str | Path] = None,
    chunk_size: int = DKKV_DEFAULT_CHUNK_SIZE,
    slot_id: int = 0,
    token_count: int = 0,
    cvec_scale: float = 0.0,
    half_life_s: float = 14400.0,
    model_id: str = "",
    model_fp: Optional[bytes] = None,
    memory_epoch_fp: Optional[bytes] = None,
    tenant_id: str = "default",
    secret_key: Optional[bytes | str] = None,
    threads: int = 0,
) -> dict[str, Any]:
    """Seal a `llama.cpp` KV slot file with a Merkle-checked `.dkkv` sidecar (`192 + 16*N` bytes).

    Without `secret_key` (unkeyed), the header tag detects accidental corruption only.
    With `secret_key` (>= 16 bytes), provides shared-key software integrity (not GPU TEE attestation).
    """
    t0 = time.perf_counter()
    if not (math.isfinite(cvec_scale) and math.isfinite(half_life_s)):
        return {"ok": False, "status_code": DKKV_ERR_INVALID_ARG, "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG]}
    key_b, key_ok = _normalize_key(secret_key)
    if not key_ok:
        return {"ok": False, "status_code": DKKV_ERR_INVALID_ARG, "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG]}
    if memory_epoch_fp is not None and (len(memory_epoch_fp) != 16 or memory_epoch_fp == (b"\x00" * 16)):
        return {"ok": False, "status_code": DKKV_ERR_INVALID_ARG, "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG]}
    if model_fp is not None and len(model_fp) != 16:
        return {"ok": False, "status_code": DKKV_ERR_INVALID_ARG, "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG]}

    kv_p = Path(kv_path)
    sc_p = Path(sidecar_path) if sidecar_path else sidecar_path_for(kv_p)
    csize = max(4096, int(chunk_size))
    hl = float(half_life_s) if half_life_s > 0 else 14400.0
    mfp = model_fp if model_fp is not None else model_fingerprint(model_id)
    efp = memory_epoch_fp if memory_epoch_fp is not None else (b"\x00" * 16)
    sfp = (
        hashlib.blake2s(f"DKSLOT:{tenant_id}|kv_slot|slot_{slot_id}|{kv_p.name}".encode("utf-8"), digest_size=16, key=key_b).digest()
        if key_b
        else slot_fingerprint(tenant_id, "kv_slot", f"slot_{slot_id}", kv_p.name)
    )

    native = get_native_core()
    if native is not None:
        try:
            if not kv_p.is_file():
                return {"ok": False, "status_code": DKKV_ERR_IO_KV, "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_KV], "backend": "rust_pyo3"}
            tok_cnt = int(token_count)
            if tok_cnt == 0:
                head12 = _read_chunk_at(kv_p, 0, 12)
                if len(head12) >= 12 and head12[:4] == b"qsgg":
                    tok_cnt = int(struct.unpack_from("<I", head12, 8)[0])
        except OSError:
            return {"ok": False, "status_code": DKKV_ERR_IO_KV, "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_KV], "backend": "rust_pyo3"}

        r = native.py_seal_kv_file(
            str(kv_p),
            str(sc_p),
            chunk_size=csize,
            slot_id=int(slot_id),
            token_count=tok_cnt,
            cvec_scale=float(cvec_scale),
            half_life_s=hl,
            model_fp=mfp,
            memory_epoch_fp=efp,
            slot_fp=sfp,
            secret_key=key_b if key_b else None,
            num_threads=int(threads),
        )
        rc = int(r["status"])
        if not r["ok"]:
            return {
                "ok": False,
                "status_code": rc,
                "status": DKKV_STATUS_NAMES.get(rc, f"unknown_{rc}"),
                "backend": "rust_pyo3",
            }
        frame = EpistemicFrameV2.unpack(r["frame64"])
        sc_bytes = sc_p.stat().st_size if sc_p.is_file() else (192 + int(r["chunk_count"]) * 16)
        return {
            "ok": True,
            "status_code": DKKV_OK,
            "status": "ok",
            "backend": "rust_pyo3",
            "integrity_model": "shared_key_blake2s_mac" if key_b else "unkeyed_blake2s_merkle",
            "epoch_bound": efp != (b"\x00" * 16),
            "kv_path": str(kv_p),
            "sidecar_path": str(sc_p),
            "sidecar_bytes": sc_bytes,
            "file_size": int(r["file_size"]),
            "chunk_size": csize,
            "chunk_count": int(r["chunk_count"]),
            "chunks_verified": int(r["chunks_verified"]),
            "chunks_failed": int(r["chunks_failed"]),
            "token_count": tok_cnt,
            "threads_used": int(r["threads_used"]),
            "elapsed_ms": round(float(r["elapsed_ms"]), 3),
            "throughput_gb_s": round(float(r["throughput_gb_s"]), 3),
            "merkle_root_hex": bytes(r["merkle_root"]).hex(),
            "frame_hex": frame.pack().hex(),
            "opinion": _frame_opinion_dict(frame),
        }

    try:
        if not kv_p.is_file():
            return {"ok": False, "status_code": DKKV_ERR_IO_KV, "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_KV]}
        fsize = kv_p.stat().st_size
        n_chunks = 1 if fsize == 0 else ((fsize + csize - 1) // csize)
        n_threads = max(1, min(int(threads) if threads > 0 else (os.cpu_count() or 4), 16, n_chunks))

        head_bytes = _read_chunk_at(kv_p, 0, min(DKKV_HEADER_FP_BYTES, fsize)) if fsize > 0 else b""
        header_fp = blake2s_128(head_bytes)
        tok_cnt = int(token_count)
        if tok_cnt == 0 and len(head_bytes) >= 12 and head_bytes[:4] == b"qsgg":
            tok_cnt = int(struct.unpack_from("<I", head_bytes, 8)[0])

        # Partition chunk indices per worker so each worker opens the file ONCE (not 382 times!)
        leaves: list[bytes] = [b""] * n_chunks

        def _hash_range(indices: list[int]) -> None:
            with kv_p.open("rb") as fh:
                for idx in indices:
                    off = idx * csize
                    length = min(csize, max(0, fsize - off))
                    if length > 0:
                        fh.seek(off)
                        data = fh.read(length)
                    else:
                        data = b""
                    leaves[idx] = _hash_chunk_leaf(idx, data)

        if n_threads == 1:
            _hash_range(list(range(n_chunks)))
        else:
            buckets: list[list[int]] = [list(range(t, n_chunks, n_threads)) for t in range(n_threads)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
                list(ex.map(_hash_range, buckets))
    except OSError:
        return {"ok": False, "status_code": DKKV_ERR_IO_KV, "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_KV]}

    mroot = compute_merkle_root(leaves)
    ts_ms = int(time.time() * 1000)

    prefix112 = DKKV_HEADER_PREFIX_STRUCT.pack(
        DKKV_MAGIC, DKKV_VERSION, csize, n_chunks, fsize, ts_ms,
        int(slot_id), tok_cnt, float(cvec_scale), hl,
        header_fp, mfp, efp, mroot,
    )
    hdr_mac = _compute_header_mac(prefix112, key_b)
    # Keep frame.merkle_root equal to the canonical chunk Merkle root so success/failure/witness agree!
    frame = EpistemicFrameV2(
        opinion=EpistemicOpinion(belief=0.96, disbelief=0.0, uncertainty=0.04, base_rate=0.5, timestamp_ms=ts_ms),
        timestamp_ms=ts_ms,
        flags=FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK,
        conformal_tau=0.0,
        slot_fp=sfp,
        merkle_root=mroot,
    )
    header_bytes = prefix112 + hdr_mac + frame.pack()
    if len(header_bytes) != 192:
        raise ValueError(f"Expected 192B DKKV header, got {len(header_bytes)}")

    tmp_p = Path(str(sc_p) + f".{os.getpid()}.tmp")
    try:
        sc_p.parent.mkdir(parents=True, exist_ok=True)
        with tmp_p.open("wb") as fh:
            fh.write(header_bytes)
            fh.write(b"".join(leaves))
            fh.flush()
            os.fsync(fh.fileno())
        tmp_p.replace(sc_p)
        sc_bytes = sc_p.stat().st_size
    except OSError:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        return {"ok": False, "status_code": DKKV_ERR_IO_SIDECAR, "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_SIDECAR]}

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gb_s = (fsize / (elapsed_ms * 1e6)) if elapsed_ms > 0 else 0.0
    return {
        "ok": True,
        "status_code": DKKV_OK,
        "status": "ok",
        "backend": "pure_python",
        "integrity_model": "shared_key_blake2s_mac" if key_b else "unkeyed_blake2s_merkle",
        "epoch_bound": efp != (b"\x00" * 16),
        "kv_path": str(kv_p),
        "sidecar_path": str(sc_p),
        "sidecar_bytes": sc_bytes,
        "file_size": fsize,
        "chunk_size": csize,
        "chunk_count": n_chunks,
        "chunks_verified": n_chunks,
        "chunks_failed": 0,
        "token_count": tok_cnt,
        "threads_used": n_threads,
        "elapsed_ms": round(elapsed_ms, 3),
        "throughput_gb_s": round(gb_s, 3),
        "merkle_root_hex": mroot.hex(),
        "frame_hex": frame.pack().hex(),
        "opinion": _frame_opinion_dict(frame),
    }


def _load_and_validate_metadata(
    kv_p: Path,
    sc_p: Path,
    *,
    expected_model_id: str,
    expected_model_fp: Optional[bytes],
    expected_memory_epoch_fp: Optional[bytes],
    expected_cvec_scale: float,
    max_age_s: float,
    ts_now: int,
    secret_key: bytes,
) -> tuple[int, Optional[dict[str, Any]], list[bytes]]:
    if not math.isfinite(expected_cvec_scale) or not math.isfinite(max_age_s):
        return DKKV_ERR_INVALID_ARG, None, []
    if expected_memory_epoch_fp is not None and (len(expected_memory_epoch_fp) != 16 or expected_memory_epoch_fp == (b"\x00" * 16)):
        return DKKV_ERR_INVALID_ARG, None, []
    if expected_model_fp is not None and len(expected_model_fp) != 16:
        return DKKV_ERR_INVALID_ARG, None, []

    try:
        if not sc_p.is_file():
            return DKKV_ERR_IO_SIDECAR, None, []
        sc_size = sc_p.stat().st_size
        if sc_size < DKKV_HEADER_STRUCT.size:
            return DKKV_ERR_TRUNCATED, None, []
        with sc_p.open("rb") as fh:
            raw_hdr = fh.read(DKKV_HEADER_STRUCT.size)
            if len(raw_hdr) < DKKV_HEADER_STRUCT.size:
                return DKKV_ERR_TRUNCATED, None, []
            (
                magic, version, chunk_size, chunk_count, file_size, created_ms,
                slot_id, token_count, cvec_scale, half_life_s,
                header_fp, model_fp, mem_epoch_fp, merkle_root, header_mac, frame_raw,
            ) = DKKV_HEADER_STRUCT.unpack_from(raw_hdr, 0)

            # Authenticate magic + finite floats + constant-time header MAC BEFORE reading leaf table!
            if magic != DKKV_MAGIC or version != DKKV_VERSION or chunk_size == 0 or chunk_count == 0:
                return DKKV_ERR_BAD_MAGIC, None, []
            if not (math.isfinite(cvec_scale) and math.isfinite(half_life_s)):
                return DKKV_ERR_INVALID_ARG, None, []
            if not hmac.compare_digest(_compute_header_mac(raw_hdr[:112], secret_key), header_mac):
                # Pre-MAC failure returns meta=None so attacker NEVER controls slot_fp in conflict frame!
                return DKKV_ERR_HEADER_MAC, None, []

            expected_sc_size = DKKV_HEADER_STRUCT.size + chunk_count * 16
            if sc_size != expected_sc_size:
                return DKKV_ERR_TRUNCATED, None, []
            leaf_bytes = fh.read(chunk_count * 16)
            if len(leaf_bytes) != chunk_count * 16:
                return DKKV_ERR_TRUNCATED, None, []
    except OSError:
        return DKKV_ERR_IO_SIDECAR, None, []

    try:
        embedded_frame = EpistemicFrameV2.unpack(frame_raw)
    except Exception:
        return DKKV_ERR_BAD_MAGIC, None, []

    meta = {
        "chunk_size": int(chunk_size),
        "chunk_count": int(chunk_count),
        "file_size": int(file_size),
        "created_ms": int(created_ms),
        "slot_id": int(slot_id),
        "token_count": int(token_count),
        "cvec_scale": float(cvec_scale),
        "half_life_s": float(half_life_s),
        "header_fp": header_fp,
        "model_fp": model_fp,
        "memory_epoch_fp": mem_epoch_fp,
        "merkle_root": merkle_root,
        "header_mac": header_mac,
        "slot_fp": embedded_frame.slot_fp,
    }
    leaves = [leaf_bytes[i * 16 : (i + 1) * 16] for i in range(chunk_count)]

    if not hmac.compare_digest(compute_merkle_root(leaves), merkle_root):
        return DKKV_ERR_MERKLE_ROOT, meta, leaves

    if max_age_s > 0.0 and (ts_now - created_ms) > int(max_age_s * 1000.0):
        return DKKV_ERR_STALE_SEAL, meta, leaves

    exp_mfp = expected_model_fp if expected_model_fp is not None else (
        model_fingerprint(expected_model_id) if expected_model_id else None
    )
    if exp_mfp and exp_mfp != (b"\x00" * 16) and not hmac.compare_digest(exp_mfp, model_fp):
        return DKKV_ERR_MODEL_MISMATCH, meta, leaves
    if expected_memory_epoch_fp is not None:
        if not hmac.compare_digest(expected_memory_epoch_fp, mem_epoch_fp):
            return DKKV_ERR_EPOCH_STALE, meta, leaves
    if expected_cvec_scale >= 0.0 and abs(float(expected_cvec_scale) - float(cvec_scale)) > 1e-3:
        return DKKV_ERR_CVEC_MISMATCH, meta, leaves

    try:
        if not kv_p.is_file():
            return DKKV_ERR_IO_KV, meta, leaves
        actual_size = kv_p.stat().st_size
        if actual_size != file_size:
            return DKKV_ERR_SIZE_MISMATCH, meta, leaves
        exp_chunks = 1 if file_size == 0 else ((file_size + chunk_size - 1) // chunk_size)
        if exp_chunks != chunk_count:
            return DKKV_ERR_SIZE_MISMATCH, meta, leaves
        head_bytes = _read_chunk_at(kv_p, 0, min(DKKV_HEADER_FP_BYTES, actual_size)) if actual_size > 0 else b""
    except OSError:
        return DKKV_ERR_IO_KV, meta, leaves

    if not hmac.compare_digest(blake2s_128(head_bytes), header_fp):
        return DKKV_ERR_HEADER_FP, meta, leaves

    return DKKV_OK, meta, leaves


def verify_kv_lazy(
    kv_path: str | Path,
    *,
    sidecar_path: Optional[str | Path] = None,
    expected_model_id: str = "",
    expected_model_fp: Optional[bytes] = None,
    expected_memory_epoch_fp: Optional[bytes] = None,
    expected_cvec_scale: float = -1.0,
    max_age_s: float = 0.0,
    secret_key: Optional[bytes | str] = None,
    spot_chunks: int = 4,
    challenge_seed: int = 0,
    now_ms: int = 0,
    threads: int = 4,
) -> dict[str, Any]:
    """Tier A fast pre-gate: checks header MAC, Merkle root, epoch/model/cvec/age, 4 KiB prefix, and K spot chunks.

    Note: Tier A on its own is a fast pre-gate, NOT a full guarantee; `interior_single_chunk_catch_prob`
    and `verified_byte_fraction` are always returned explicitly.
    """
    t0 = time.perf_counter()
    kv_p = Path(kv_path)
    sc_p = Path(sidecar_path) if sidecar_path else sidecar_path_for(kv_p)
    ts_now = int(now_ms) if now_ms > 0 else int(time.time() * 1000)
    key_b, key_ok = _normalize_key(secret_key)
    if (
        not key_ok
        or not math.isfinite(expected_cvec_scale)
        or not math.isfinite(max_age_s)
        or (expected_memory_epoch_fp is not None and (len(expected_memory_epoch_fp) != 16 or expected_memory_epoch_fp == (b"\x00" * 16)))
        or (expected_model_fp is not None and len(expected_model_fp) != 16)
    ):
        cf = _build_conflict_frame(b"\x00" * 16, b"\x00" * 16, ts_now)
        return {
            "ok": False, "tier": "tier_a_lazy", "status_code": DKKV_ERR_INVALID_ARG,
            "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG], "elapsed_ms": 0.0,
            "frame_hex": cf.pack().hex(), "opinion": _frame_opinion_dict(cf),
        }

    native = get_native_core()
    if native is not None:
        exp_mfp = expected_model_fp if expected_model_fp is not None else (
            model_fingerprint(expected_model_id) if expected_model_id else None
        )
        if exp_mfp == (b"\x00" * 16):
            exp_mfp = None
        seed_used = int(challenge_seed) if challenge_seed else secrets.randbits(64)
        r = native.py_verify_kv_lazy(
            str(kv_p),
            str(sc_p),
            expected_model_fp=exp_mfp,
            expected_epoch_fp=expected_memory_epoch_fp,
            expected_cvec_scale=float(expected_cvec_scale) if expected_cvec_scale >= 0.0 else None,
            spot_chunks=max(1, int(spot_chunks)),
            challenge_seed=seed_used,
            max_age_s=float(max_age_s) if max_age_s > 0.0 else None,
            now_ms=ts_now,
            secret_key=key_b if key_b else None,
        )
        rc = int(r["status"])
        frame = EpistemicFrameV2.unpack(r["frame64"])
        fsize = int(r["file_size"])
        n_chunks = int(r["chunk_count"])
        chunks_ver = int(r["chunks_verified"])
        bytes_checked = int(r["bytes_checked"])
        verified_byte_frac = (bytes_checked / float(fsize)) if fsize > 0 else 1.0
        out: dict[str, Any] = {
            "ok": bool(r["ok"]),
            "tier": "tier_a_lazy",
            "backend": "rust_pyo3",
            "status_code": rc,
            "status": DKKV_STATUS_NAMES.get(rc, f"unknown_{rc}"),
            "file_size": fsize,
            "chunk_count": n_chunks,
            "chunks_verified": chunks_ver,
            "chunks_failed": int(r["chunks_failed"]),
            "first_bad_chunk": int(r["first_bad_chunk"]),
            "first_bad_offset": int(r["first_bad_offset"]),
            "challenge_seed": seed_used,
            "elapsed_ms": round(float(r["elapsed_ms"]), 3),
            "throughput_gb_s": round(float(r["throughput_gb_s"]), 3),
            "merkle_root_hex": bytes(r["merkle_root"]).hex(),
            "frame_hex": frame.pack().hex(),
            "opinion": _frame_opinion_dict(frame),
        }
        if r["ok"]:
            out["verified_byte_fraction"] = round(verified_byte_frac, 6)
            out["interior_single_chunk_catch_prob"] = tier_a_interior_detection_prob(n_chunks, chunks_ver, 1)
        return out

    rc, meta, leaves = _load_and_validate_metadata(
        kv_p, sc_p,
        expected_model_id=expected_model_id,
        expected_model_fp=expected_model_fp,
        expected_memory_epoch_fp=expected_memory_epoch_fp,
        expected_cvec_scale=expected_cvec_scale,
        max_age_s=max_age_s,
        ts_now=ts_now,
        secret_key=key_b,
    )
    if rc != DKKV_OK or meta is None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cf = _build_conflict_frame(
            meta["slot_fp"] if meta else (b"\x00" * 16),
            meta["merkle_root"] if meta else (b"\x00" * 16),
            ts_now,
        )
        return {
            "ok": False,
            "tier": "tier_a_lazy",
            "status_code": rc,
            "status": DKKV_STATUS_NAMES.get(rc, f"unknown_{rc}"),
            "file_size": meta["file_size"] if meta else 0,
            "chunk_count": meta["chunk_count"] if meta else 0,
            "chunks_verified": 0,
            "chunks_failed": 0,
            "first_bad_chunk": -1,
            "first_bad_offset": 0,
            "elapsed_ms": round(elapsed_ms, 3),
            "frame_hex": cf.pack().hex(),
            "opinion": _frame_opinion_dict(cf),
        }

    n_chunks = meta["chunk_count"]
    csize = meta["chunk_size"]
    fsize = meta["file_size"]
    seed_used = int(challenge_seed) if challenge_seed else secrets.randbits(64)
    targets = _select_spot_chunks(n_chunks, spot_chunks, seed_used)
    n_threads = max(1, min(int(threads) if threads > 0 else 4, len(targets)))

    try:
        def _check_bucket(indices: list[int]) -> list[tuple[int, bool, int]]:
            res_b: list[tuple[int, bool, int]] = []
            with kv_p.open("rb") as fh:
                for idx in indices:
                    off = idx * csize
                    length = min(csize, max(0, fsize - off))
                    if length > 0:
                        fh.seek(off)
                        data = fh.read(length)
                    else:
                        data = b""
                    res_b.append((idx, hmac.compare_digest(_hash_chunk_leaf(idx, data), leaves[idx]), length))
            return res_b

        if n_threads == 1:
            checks = _check_bucket(targets)
        else:
            buckets = [targets[t::n_threads] for t in range(n_threads)]
            checks = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
                for part in ex.map(_check_bucket, buckets):
                    checks.extend(part)
    except OSError:
        cf = _build_conflict_frame(meta["slot_fp"], meta["merkle_root"], ts_now)
        return {
            "ok": False, "tier": "tier_a_lazy", "status_code": DKKV_ERR_IO_KV,
            "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_KV], "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "frame_hex": cf.pack().hex(), "opinion": _frame_opinion_dict(cf),
        }

    bad = sorted(idx for idx, ok_c, _ in checks if not ok_c)
    bytes_checked = sum(ln for _, _, ln in checks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gb_s = (bytes_checked / (elapsed_ms * 1e6)) if elapsed_ms > 0 else 0.0
    verified_byte_frac = (bytes_checked / float(fsize)) if fsize > 0 else 1.0

    if bad:
        cf = _build_conflict_frame(meta["slot_fp"], meta["merkle_root"], ts_now)
        return {
            "ok": False,
            "tier": "tier_a_lazy",
            "status_code": DKKV_ERR_CHUNK_TAMPER,
            "status": DKKV_STATUS_NAMES[DKKV_ERR_CHUNK_TAMPER],
            "file_size": fsize,
            "chunk_count": n_chunks,
            "chunks_verified": len(targets),
            "chunks_failed": len(bad),
            "first_bad_chunk": bad[0],
            "first_bad_offset": bad[0] * csize,
            "challenge_seed": seed_used,
            "elapsed_ms": round(elapsed_ms, 3),
            "throughput_gb_s": round(gb_s, 3),
            "merkle_root_hex": meta["merkle_root"].hex(),
            "frame_hex": cf.pack().hex(),
            "opinion": _frame_opinion_dict(cf),
        }

    base_op = EpistemicOpinion(belief=0.96, disbelief=0.0, uncertainty=0.04, base_rate=0.5, timestamp_ms=meta["created_ms"])
    elapsed_s = max(0.0, (ts_now - meta["created_ms"]) / 1000.0)
    dec_op = temporal_decay(base_op, elapsed_seconds=elapsed_s, half_life_seconds=meta["half_life_s"]) if meta["half_life_s"] > 0 else base_op
    # Epistemically honest lazy uncertainty: reflects actual unverified byte fraction (never claims near-certainty on 1% checked!)
    unverified_byte_frac = max(0.0, min(1.0, 1.0 - verified_byte_frac))
    u_lazy = max(0.0, min(1.0, max(dec_op.uncertainty, 0.04 + 0.60 * unverified_byte_frac)))
    b_lazy = max(0.0, min(1.0, 1.0 - dec_op.disbelief - u_lazy))
    flags = FLAG_HAS_RECEIPT
    if len(targets) == n_chunks:
        flags |= FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK
    if elapsed_s > 60.0 and dec_op.uncertainty > base_op.uncertainty + 1e-3:
        flags |= FLAG_DECAYED
    if u_lazy > 0.25:
        flags |= FLAG_STEER_ACTIVE

    frame = EpistemicFrameV2(
        opinion=EpistemicOpinion(belief=b_lazy, disbelief=dec_op.disbelief, uncertainty=u_lazy, base_rate=0.5, timestamp_ms=ts_now),
        timestamp_ms=ts_now,
        flags=flags,
        conformal_tau=0.0,
        slot_fp=meta["slot_fp"],
        merkle_root=meta["merkle_root"],
    )
    return {
        "ok": True,
        "tier": "tier_a_lazy",
        "backend": "pure_python",
        "status_code": DKKV_OK,
        "status": "ok",
        "file_size": fsize,
        "chunk_count": n_chunks,
        "chunks_verified": len(targets),
        "chunks_failed": 0,
        "first_bad_chunk": -1,
        "first_bad_offset": 0,
        "challenge_seed": seed_used,
        "verified_byte_fraction": round(verified_byte_frac, 6),
        "interior_single_chunk_catch_prob": tier_a_interior_detection_prob(n_chunks, len(targets), 1),
        "elapsed_ms": round(elapsed_ms, 3),
        "throughput_gb_s": round(gb_s, 3),
        "merkle_root_hex": meta["merkle_root"].hex(),
        "frame_hex": frame.pack().hex(),
        "opinion": _frame_opinion_dict(frame),
    }


def verify_kv_full(
    kv_path: str | Path,
    *,
    sidecar_path: Optional[str | Path] = None,
    expected_model_id: str = "",
    expected_model_fp: Optional[bytes] = None,
    expected_memory_epoch_fp: Optional[bytes] = None,
    expected_cvec_scale: float = -1.0,
    max_age_s: float = 0.0,
    secret_key: Optional[bytes | str] = None,
    now_ms: int = 0,
    threads: int = 0,
) -> dict[str, Any]:
    """Tier B full hash check: every chunk (`0..N-1`) is hash-checked against its Merkle leaf."""
    t0 = time.perf_counter()
    kv_p = Path(kv_path)
    sc_p = Path(sidecar_path) if sidecar_path else sidecar_path_for(kv_p)
    ts_now = int(now_ms) if now_ms > 0 else int(time.time() * 1000)
    key_b, key_ok = _normalize_key(secret_key)
    if (
        not key_ok
        or not math.isfinite(expected_cvec_scale)
        or not math.isfinite(max_age_s)
        or (expected_memory_epoch_fp is not None and (len(expected_memory_epoch_fp) != 16 or expected_memory_epoch_fp == (b"\x00" * 16)))
        or (expected_model_fp is not None and len(expected_model_fp) != 16)
    ):
        cf = _build_conflict_frame(b"\x00" * 16, b"\x00" * 16, ts_now)
        return {
            "ok": False, "tier": "tier_b_full", "status_code": DKKV_ERR_INVALID_ARG,
            "status": DKKV_STATUS_NAMES[DKKV_ERR_INVALID_ARG], "elapsed_ms": 0.0,
            "frame_hex": cf.pack().hex(), "opinion": _frame_opinion_dict(cf),
        }

    native = get_native_core()
    if native is not None:
        exp_mfp = expected_model_fp if expected_model_fp is not None else (
            model_fingerprint(expected_model_id) if expected_model_id else None
        )
        if exp_mfp == (b"\x00" * 16):
            exp_mfp = None
        st_before = None
        try:
            if kv_p.is_file():
                st_before = kv_p.stat()
        except OSError:
            st_before = None
        r = native.py_verify_kv_full(
            str(kv_p),
            str(sc_p),
            expected_model_fp=exp_mfp,
            expected_epoch_fp=expected_memory_epoch_fp,
            expected_cvec_scale=float(expected_cvec_scale) if expected_cvec_scale >= 0.0 else None,
            max_age_s=float(max_age_s) if max_age_s > 0.0 else None,
            now_ms=ts_now,
            secret_key=key_b if key_b else None,
            num_threads=int(threads),
        )
        rc = int(r["status"])
        frame = EpistemicFrameV2.unpack(r["frame64"])
        if r["ok"] and st_before is not None:
            try:
                st_after = kv_p.stat()
                if (st_before.st_ino, st_before.st_size, st_before.st_mtime_ns) != (
                    st_after.st_ino,
                    st_after.st_size,
                    st_after.st_mtime_ns,
                ):
                    cf = _build_conflict_frame(frame.slot_fp, frame.merkle_root, ts_now)
                    return {
                        "ok": False,
                        "tier": "tier_b_full",
                        "backend": "rust_pyo3",
                        "status_code": DKKV_ERR_CHUNK_TAMPER,
                        "status": "kv_modified_during_check",
                        "elapsed_ms": round(float(r["elapsed_ms"]), 3),
                        "frame_hex": cf.pack().hex(),
                        "opinion": _frame_opinion_dict(cf),
                    }
            except OSError:
                cf = _build_conflict_frame(frame.slot_fp, frame.merkle_root, ts_now)
                return {
                    "ok": False,
                    "tier": "tier_b_full",
                    "backend": "rust_pyo3",
                    "status_code": DKKV_ERR_IO_KV,
                    "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_KV],
                    "elapsed_ms": round(float(r["elapsed_ms"]), 3),
                    "frame_hex": cf.pack().hex(),
                    "opinion": _frame_opinion_dict(cf),
                }
        return {
            "ok": bool(r["ok"]),
            "tier": "tier_b_full",
            "backend": "rust_pyo3",
            "status_code": rc,
            "status": DKKV_STATUS_NAMES.get(rc, f"unknown_{rc}"),
            "file_size": int(r["file_size"]),
            "chunk_count": int(r["chunk_count"]),
            "chunks_verified": int(r["chunks_verified"]),
            "chunks_failed": int(r["chunks_failed"]),
            "first_bad_chunk": int(r["first_bad_chunk"]),
            "first_bad_offset": int(r["first_bad_offset"]),
            "threads_used": int(r["threads_used"]),
            "elapsed_ms": round(float(r["elapsed_ms"]), 3),
            "throughput_gb_s": round(float(r["throughput_gb_s"]), 3),
            "merkle_root_hex": bytes(r["merkle_root"]).hex(),
            "frame_hex": frame.pack().hex(),
            "opinion": _frame_opinion_dict(frame),
        }

    rc, meta, leaves = _load_and_validate_metadata(
        kv_p, sc_p,
        expected_model_id=expected_model_id,
        expected_model_fp=expected_model_fp,
        expected_memory_epoch_fp=expected_memory_epoch_fp,
        expected_cvec_scale=expected_cvec_scale,
        max_age_s=max_age_s,
        ts_now=ts_now,
        secret_key=key_b,
    )
    if rc != DKKV_OK or meta is None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cf = _build_conflict_frame(
            meta["slot_fp"] if meta else (b"\x00" * 16),
            meta["merkle_root"] if meta else (b"\x00" * 16),
            ts_now,
        )
        return {
            "ok": False,
            "tier": "tier_b_full",
            "status_code": rc,
            "status": DKKV_STATUS_NAMES.get(rc, f"unknown_{rc}"),
            "file_size": meta["file_size"] if meta else 0,
            "chunk_count": meta["chunk_count"] if meta else 0,
            "chunks_verified": 0,
            "chunks_failed": 0,
            "first_bad_chunk": -1,
            "first_bad_offset": 0,
            "elapsed_ms": round(elapsed_ms, 3),
            "frame_hex": cf.pack().hex(),
            "opinion": _frame_opinion_dict(cf),
        }

    n_chunks = meta["chunk_count"]
    csize = meta["chunk_size"]
    fsize = meta["file_size"]
    n_threads = max(1, min(int(threads) if threads > 0 else (os.cpu_count() or 4), 16, n_chunks))

    try:
        st_before = kv_p.stat()

        def _check_bucket(indices: list[int]) -> list[tuple[int, bool, int]]:
            res_b: list[tuple[int, bool, int]] = []
            with kv_p.open("rb") as fh:
                for idx in indices:
                    off = idx * csize
                    length = min(csize, max(0, fsize - off))
                    if length > 0:
                        fh.seek(off)
                        data = fh.read(length)
                    else:
                        data = b""
                    res_b.append((idx, hmac.compare_digest(_hash_chunk_leaf(idx, data), leaves[idx]), length))
            return res_b

        if n_threads == 1:
            checks = _check_bucket(list(range(n_chunks)))
        else:
            buckets = [list(range(t, n_chunks, n_threads)) for t in range(n_threads)]
            checks = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
                for part in ex.map(_check_bucket, buckets):
                    checks.extend(part)

        st_after = kv_p.stat()
        if (st_before.st_ino, st_before.st_size, st_before.st_mtime_ns) != (st_after.st_ino, st_after.st_size, st_after.st_mtime_ns):
            cf = _build_conflict_frame(meta["slot_fp"], meta["merkle_root"], ts_now)
            return {
                "ok": False, "tier": "tier_b_full", "status_code": DKKV_ERR_CHUNK_TAMPER,
                "status": "kv_modified_during_check", "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "frame_hex": cf.pack().hex(), "opinion": _frame_opinion_dict(cf),
            }
    except OSError:
        cf = _build_conflict_frame(meta["slot_fp"], meta["merkle_root"], ts_now)
        return {
            "ok": False, "tier": "tier_b_full", "status_code": DKKV_ERR_IO_KV,
            "status": DKKV_STATUS_NAMES[DKKV_ERR_IO_KV], "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "frame_hex": cf.pack().hex(), "opinion": _frame_opinion_dict(cf),
        }

    bad = sorted(idx for idx, ok_c, _ in checks if not ok_c)
    bytes_checked = sum(ln for _, _, ln in checks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gb_s = (bytes_checked / (elapsed_ms * 1e6)) if elapsed_ms > 0 else 0.0

    if bad:
        cf = _build_conflict_frame(meta["slot_fp"], meta["merkle_root"], ts_now)
        return {
            "ok": False,
            "tier": "tier_b_full",
            "status_code": DKKV_ERR_CHUNK_TAMPER,
            "status": DKKV_STATUS_NAMES[DKKV_ERR_CHUNK_TAMPER],
            "file_size": fsize,
            "chunk_count": n_chunks,
            "chunks_verified": n_chunks,
            "chunks_failed": len(bad),
            "first_bad_chunk": bad[0],
            "first_bad_offset": bad[0] * csize,
            "threads_used": n_threads,
            "elapsed_ms": round(elapsed_ms, 3),
            "throughput_gb_s": round(gb_s, 3),
            "merkle_root_hex": meta["merkle_root"].hex(),
            "frame_hex": cf.pack().hex(),
            "opinion": _frame_opinion_dict(cf),
        }

    base_op = EpistemicOpinion(belief=0.96, disbelief=0.0, uncertainty=0.04, base_rate=0.5, timestamp_ms=meta["created_ms"])
    elapsed_s = max(0.0, (ts_now - meta["created_ms"]) / 1000.0)
    dec_op = temporal_decay(base_op, elapsed_seconds=elapsed_s, half_life_seconds=meta["half_life_s"]) if meta["half_life_s"] > 0 else base_op
    flags = FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK
    if elapsed_s > 60.0 and dec_op.uncertainty > base_op.uncertainty + 1e-3:
        flags |= FLAG_DECAYED
    if dec_op.uncertainty > 0.25:
        flags |= FLAG_STEER_ACTIVE

    frame = EpistemicFrameV2(
        opinion=dec_op,
        timestamp_ms=ts_now,
        flags=flags,
        conformal_tau=0.0,
        slot_fp=meta["slot_fp"],
        merkle_root=meta["merkle_root"],
    )
    return {
        "ok": True,
        "tier": "tier_b_full",
        "backend": "pure_python",
        "status_code": DKKV_OK,
        "status": "ok",
        "file_size": fsize,
        "chunk_count": n_chunks,
        "chunks_verified": n_chunks,
        "chunks_failed": 0,
        "first_bad_chunk": -1,
        "first_bad_offset": 0,
        "threads_used": n_threads,
        "elapsed_ms": round(elapsed_ms, 3),
        "throughput_gb_s": round(gb_s, 3),
        "merkle_root_hex": meta["merkle_root"].hex(),
        "frame_hex": frame.pack().hex(),
        "opinion": _frame_opinion_dict(frame),
    }


def _post_slot(llm_url: str, slot_id: int, action: str, body: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    url = f"{llm_url.rstrip('/')}/slots/{int(slot_id)}?action={action}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def save_sealed_slot(
    llm_url: str,
    kv_dir: str | Path,
    filename: str,
    *,
    slot_id: int = 0,
    model_id: str = "",
    model_fp: Optional[bytes] = None,
    memory_epoch_fp: Optional[bytes] = None,
    cvec_scale: float = 0.0,
    half_life_s: float = 14400.0,
    chunk_size: int = DKKV_DEFAULT_CHUNK_SIZE,
    tenant_id: str = "default",
    secret_key: Optional[bytes | str] = None,
    threads: int = 0,
) -> dict[str, Any]:
    """Save a `llama-server` slot KV blob and immediately seal its `.dkkv` Merkle sidecar."""
    t0 = time.perf_counter()
    try:
        kv_path = _validate_slot_filename(Path(kv_dir), filename)
    except ValueError as exc:
        return {"ok": False, "status_code": DKKV_ERR_INVALID_ARG, "status": "invalid_arg", "error": str(exc)}

    save_resp = _post_slot(llm_url, slot_id, "save", {"filename": filename})
    save_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    seal = seal_kv_file(
        kv_path,
        chunk_size=chunk_size,
        slot_id=slot_id,
        token_count=int(save_resp.get("n_saved") or 0),
        cvec_scale=cvec_scale,
        half_life_s=half_life_s,
        model_id=model_id,
        model_fp=model_fp,
        memory_epoch_fp=memory_epoch_fp,
        tenant_id=tenant_id,
        secret_key=secret_key,
        threads=threads,
    )
    return {
        "ok": bool(seal["ok"]),
        "action": "save_sealed",
        "slot_id": slot_id,
        "filename": filename,
        "save_ms": save_ms,
        "seal_ms": seal.get("elapsed_ms", 0.0),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "llama_response": save_resp,
        "seal": seal,
    }


def restore_sealed_slot(
    llm_url: str,
    kv_dir: str | Path,
    filename: str,
    *,
    slot_id: int = 0,
    expected_model_id: str = "",
    expected_model_fp: Optional[bytes] = None,
    expected_memory_epoch_fp: Optional[bytes] = None,
    expected_cvec_scale: float = -1.0,
    max_age_s: float = 0.0,
    secret_key: Optional[bytes | str] = None,
    spot_chunks: int = 4,
    lazy_overlap: bool = False,
    wait_for_full_check: bool = True,
    auto_evict_on_tamper: bool = True,
    join_timeout_s: float = 60.0,
    threads: int = 0,
) -> dict[str, Any]:
    """Sealed KV Restore with fail-closed default (`lazy_overlap=False`: full chunk hash check BEFORE VRAM load).

    - Default (`lazy_overlap=False`): checks every chunk BEFORE calling `POST /slots/{id}?action=restore`.
      Zero tampered bytes ever enter VRAM on mismatch.
    - Opt-in (`lazy_overlap=True`, single-tenant slot-locked callers only): runs Tier A pre-gate, then
      overlaps Tier B full check with `action=restore`. This is **post-restore recovery** (tampered bytes
      can sit in VRAM briefly until Tier B finishes and triggers `action=erase`; if `wait_for_full_check=False`
      and the caller reuses the same slot before Tier B completes, a late erase can wipe the newer restore;
      a Tier B timeout also erases conservatively even if the file is clean).
    - Fail-closed behaviour: NEVER returns `ok=True` unless Tier B actually finishes with `tier_b["ok"] == True`
      (exceptions, timeouts, or `wait_for_full_check=False` all return `ok=False`, `verified=False`).
    """
    t0 = time.perf_counter()
    try:
        kv_path = _validate_slot_filename(Path(kv_dir), filename)
    except ValueError as exc:
        return {
            "ok": False, "verified": False, "action": "restore_sealed",
            "phase": "invalid_filename", "vram_touched": False, "evicted": False, "error": str(exc),
        }

    # Mode 1 (SAFE DEFAULT): Strict verify-before-restore (zero tampered bytes touch VRAM!)
    if not lazy_overlap:
        tier_b = verify_kv_full(
            kv_path,
            expected_model_id=expected_model_id,
            expected_model_fp=expected_model_fp,
            expected_memory_epoch_fp=expected_memory_epoch_fp,
            expected_cvec_scale=expected_cvec_scale,
            max_age_s=max_age_s,
            secret_key=secret_key,
            threads=threads,
        )
        if not tier_b["ok"]:
            return {
                "ok": False,
                "verified": False,
                "action": "restore_sealed",
                "phase": "tier_b_sync_rejected",
                "slot_id": slot_id,
                "filename": filename,
                "lazy_overlap": False,
                "evicted": False,
                "vram_touched": False,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "tier_a": None,
                "tier_b": tier_b,
            }
        t_r0 = time.perf_counter()
        restore_resp = _post_slot(llm_url, slot_id, "restore", {"filename": filename})
        restore_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "verified": True,
            "action": "restore_sealed",
            "phase": "merkle_locked",
            "slot_id": slot_id,
            "filename": filename,
            "lazy_overlap": False,
            "evicted": False,
            "vram_touched": True,
            "restore_ms": restore_ms,
            "ready_ms": total_ms,
            "total_ms": total_ms,
            "llama_response": restore_resp,
            "tier_a": None,
            "tier_b": tier_b,
            "eviction": None,
        }

    # Mode 2 (OPT-IN): Tier A pre-gate + overlapped Tier B post-restore recovery
    tier_a = verify_kv_lazy(
        kv_path,
        expected_model_id=expected_model_id,
        expected_model_fp=expected_model_fp,
        expected_memory_epoch_fp=expected_memory_epoch_fp,
        expected_cvec_scale=expected_cvec_scale,
        max_age_s=max_age_s,
        secret_key=secret_key,
        spot_chunks=spot_chunks,
        threads=min(4, threads) if threads else 4,
    )
    if not tier_a["ok"]:
        return {
            "ok": False,
            "verified": False,
            "action": "restore_sealed",
            "phase": "tier_a_lazy_rejected",
            "slot_id": slot_id,
            "filename": filename,
            "lazy_overlap": True,
            "evicted": False,
            "vram_touched": False,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tier_a": tier_a,
            "tier_b": None,
        }

    restore_done = threading.Event()
    tier_b_holder: dict[str, Any] = {}
    evict_holder: dict[str, Any] = {}
    evict_lock = threading.Lock()

    def _evict_once() -> dict[str, Any]:
        with evict_lock:
            if "res" in evict_holder:
                return evict_holder["res"]
            try:
                ev_t0 = time.perf_counter()
                ev_resp = _post_slot(llm_url, slot_id, "erase", {})
                evict_holder["res"] = {
                    "ok": True,
                    "elapsed_ms": round((time.perf_counter() - ev_t0) * 1000.0, 2),
                    "response": ev_resp,
                }
            except Exception as exc:
                evict_holder["res"] = {"ok": False, "error": str(exc)}
            return evict_holder["res"]

    def _run_tier_b() -> None:
        try:
            tb = verify_kv_full(
                kv_path,
                expected_model_id=expected_model_id,
                expected_model_fp=expected_model_fp,
                expected_memory_epoch_fp=expected_memory_epoch_fp,
                expected_cvec_scale=expected_cvec_scale,
                max_age_s=max_age_s,
                secret_key=secret_key,
                threads=threads,
            )
        except BaseException as exc:
            tb = {
                "ok": False,
                "tier": "tier_b_full",
                "status_code": DKKV_ERR_IO_KV,
                "status": "tier_b_exception",
                "error": str(exc),
            }
        tier_b_holder["res"] = tb
        if not tb.get("ok") and auto_evict_on_tamper:
            # Wait until restore POST finishes so erase never races ahead of restore, even when wait_for_full_check=False!
            restore_done.wait(timeout=30.0)
            _evict_once()

    bg = threading.Thread(target=_run_tier_b, name="deadkey_kv_tier_b", daemon=True)
    bg.start()

    t_r0 = time.perf_counter()
    try:
        restore_resp = _post_slot(llm_url, slot_id, "restore", {"filename": filename})
    finally:
        restore_done.set()
    restore_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)
    ready_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if wait_for_full_check:
        bg.join(timeout=max(0.01, float(join_timeout_s)))

    tier_b = tier_b_holder.get("res")
    evict_res = evict_holder.get("res")
    incomplete = bg.is_alive() or tier_b is None

    if incomplete:
        # Fail-closed: NEVER return ok=True if Tier B has not finished!
        if wait_for_full_check and auto_evict_on_tamper:
            evict_res = _evict_once()
        return {
            "ok": False,
            "verified": False,
            "action": "restore_sealed",
            "phase": "tier_b_timeout" if wait_for_full_check else "tier_b_inflight_unverified",
            "slot_id": slot_id,
            "filename": filename,
            "lazy_overlap": True,
            "vram_touched": True,
            "evicted": bool(evict_res and evict_res.get("ok")),
            "restore_ms": restore_ms,
            "ready_ms": ready_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "llama_response": restore_resp,
            "tier_a": tier_a,
            "tier_b": tier_b,
            "eviction": evict_res,
        }

    tampered = not bool(tier_b.get("ok"))
    if tampered and auto_evict_on_tamper and evict_res is None:
        evict_res = _evict_once()

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": not tampered,
        "verified": not tampered,
        "action": "restore_sealed",
        "phase": "tier_b_tamper_evicted" if tampered else "merkle_locked",
        "slot_id": slot_id,
        "filename": filename,
        "lazy_overlap": True,
        "vram_touched": True,
        "evicted": bool(tampered and evict_res and evict_res.get("ok")),
        "restore_ms": restore_ms,
        "ready_ms": ready_ms,
        "total_ms": total_ms,
        "llama_response": restore_resp,
        "tier_a": tier_a,
        "tier_b": tier_b,
        "eviction": evict_res,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Deadkey Sealed KV (`deadkey-kv`) — Tamper-evident, memory-epoch-bound KV snapshots for llama.cpp"
    )
    ap.add_argument("action", choices=("seal", "verify-lazy", "verify-full", "inspect", "save", "restore"))
    ap.add_argument("path", help="KV file path (for seal/verify/inspect) or filename (for save/restore)")
    ap.add_argument("--kv-dir", default=".")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--model-id", default="")
    ap.add_argument("--tenant-id", default="default")
    ap.add_argument("--cvec-scale", type=float, default=-1.0)
    ap.add_argument("--max-age-s", type=float, default=0.0, help="Reject seals older than N seconds (0=no age limit)")
    ap.add_argument("--store-db", default="", help="Path to Deadkey MemoryStore SQLite DB for memory-epoch binding")
    ap.add_argument("--memory-epoch-hex", default="", help="Explicit 32-char hex memory_epoch_fp (alternative to --store-db)")
    ap.add_argument("--spot-chunks", type=int, default=4)
    ap.add_argument("--secret-key-env", default="", help="Env var holding >=16-byte shared key for BLAKE2s-128 MAC")
    ap.add_argument("--overlap", action="store_true", help="Opt-in overlapped Tier A + Tier B restore (post-restore recovery; default is strict verify-before-restore)")
    args = ap.parse_args(argv)

    key_opt: Optional[str] = None
    if args.secret_key_env:
        key_opt = os.environ.get(args.secret_key_env, "")

    epoch_fp: Optional[bytes] = None
    if args.memory_epoch_hex:
        try:
            epoch_fp = bytes.fromhex(args.memory_epoch_hex.strip())
        except ValueError:
            print(json.dumps({"ok": False, "status": "invalid_arg", "error": "Invalid --memory-epoch-hex"}))
            return 1
    elif args.store_db:
        db_p = Path(args.store_db)
        if not db_p.is_file():
            print(json.dumps({"ok": False, "status": "invalid_arg", "error": f"--store-db does not exist: {db_p}"}))
            return 1
        from .memory_store import MemoryStore
        st = MemoryStore(db_p)
        try:
            epoch_fp = memory_epoch_fingerprint(st, secret_key=key_opt)
        finally:
            st.close()

    if args.action == "inspect":
        p = Path(args.path)
        sc = p if p.suffix == ".dkkv" else sidecar_path_for(p)
        res = read_kv_header(sc, secret_key=key_opt)
    elif args.action == "seal":
        res = seal_kv_file(
            args.path,
            slot_id=args.slot,
            model_id=args.model_id,
            memory_epoch_fp=epoch_fp,
            cvec_scale=max(0.0, args.cvec_scale),
            tenant_id=args.tenant_id,
            secret_key=key_opt,
        )
    elif args.action == "verify-lazy":
        res = verify_kv_lazy(
            args.path,
            expected_model_id=args.model_id,
            expected_memory_epoch_fp=epoch_fp,
            expected_cvec_scale=args.cvec_scale,
            max_age_s=args.max_age_s,
            spot_chunks=args.spot_chunks,
            secret_key=key_opt,
        )
    elif args.action == "verify-full":
        res = verify_kv_full(
            args.path,
            expected_model_id=args.model_id,
            expected_memory_epoch_fp=epoch_fp,
            expected_cvec_scale=args.cvec_scale,
            max_age_s=args.max_age_s,
            secret_key=key_opt,
        )
    elif args.action == "save":
        res = save_sealed_slot(
            args.url,
            args.kv_dir,
            args.path,
            slot_id=args.slot,
            model_id=args.model_id,
            memory_epoch_fp=epoch_fp,
            cvec_scale=max(0.0, args.cvec_scale),
            tenant_id=args.tenant_id,
            secret_key=key_opt,
        )
    else:
        res = restore_sealed_slot(
            args.url,
            args.kv_dir,
            args.path,
            slot_id=args.slot,
            expected_model_id=args.model_id,
            expected_memory_epoch_fp=epoch_fp,
            expected_cvec_scale=args.cvec_scale,
            max_age_s=args.max_age_s,
            secret_key=key_opt,
            spot_chunks=args.spot_chunks,
            lazy_overlap=bool(args.overlap),
        )

    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
