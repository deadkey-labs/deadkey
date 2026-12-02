"""Deadkey `kv-seal/v1` — Scoped Bi-Temporal Epoch & Merkle-Signed LMCache Storage Plugin.

Wraps any LMCache `StorageBackendInterface` (or compatible KV storage backend) to defend
offloaded KV-cache shards against:
  1. Silent bit-rot or adversarial KV poisoning (`MERKLE_MAC_MISMATCH` via keyed BLAKE2s-128)
  2. Forged metadata or untrusted cache injectors (`BAD_SIGNATURE` via RFC 8032 Ed25519)
  3. Cross-tenant / cross-model cache bleed (`TENANT_MISMATCH`, `MODEL_MISMATCH`)
  4. Stale bi-temporal memory reuse (`STALE_SCOPED_EPOCH`) — bound strictly to the
     `(tenant_id, memory_ids)` snapshot actually read into the prompt, NEVER a global
     counter, so unrelated memory updates cause ZERO false cache invalidations!
  5. Torn writes and async load-completion / buffer-reclaim races (`PAYLOAD_LEN_MISMATCH`,
     `GENERATION_RACE`, addressing LMCache Issue #5375 class races) by verifying at BOTH
     admission (`batched_submit_put_task`) and sync/async load completion (`get_blocking`,
     `batched_get_blocking`, `batched_get_non_blocking`).

Zero GPU VRAM overhead (`0 MiB`). Automatically uses Rust `_deadkey_core` (`ed25519-dalek`
+ `blake2s`) when installed, with bit-exact pure-Python stdlib fallback.

Honest Security Boundary:
  - `kv-seal/v1` provides cryptographic integrity, origin authentication (Ed25519 mediator),
    and scoped bi-temporal freshness over KV-cache payloads in CPU/NVMe/remote offload tiers.
  - It is NOT hardware TEE attestation (NVIDIA Confidential Computing / Intel TDX) and does
    not sanitize adversarial prompt text prior to KV computation.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence

from ._native import get_native_core
from .commit_ledger import CommitLedger, Ed25519Keypair, ed25519_sign, ed25519_verify

KV_SEAL_VERSION = "kv-seal/v1.1"
KV_SEAL_SUPPORTED_VERSIONS = ("kv-seal/v1", "kv-seal/v1.1")
KV_SEAL_MAC_DOMAIN = b"DEADKEY-KV-SEAL-V1-LEAF\x00"
KV_SEAL_NODE_DOMAIN = b"DEADKEY-KV-SEAL-V1-NODE\x00"
KV_SEAL_SIG_DOMAIN = b"DEADKEY-KV-SEAL-V1-SIG\x00"
DEFAULT_SEAL_CHUNK_BYTES = 1 * 1024 * 1024  # 1 MiB Merkle chunks (fine-grained for 4–64 MiB KV shards)
_MERKLE_POOL: Optional[ThreadPoolExecutor] = None
_MERKLE_POOL_LOCK = threading.Lock()


def compute_layout_signature(
    *,
    dtype: str | None = "bf16",
    endianness: str | None = "little",
    dim_order: Sequence[str] | None = ("layer", "kv", "block", "head", "dim"),
    page_size_tokens: int | None = 16,
    block_size: int | None = 16,
    num_kv_heads: int | None = 8,
    head_dim: int | None = 128,
    scale_mode: str | None = "none",
    tp_rank: int | None = 0,
    tp_world_size: int | None = 1,
    q_group_interleave_stride: int | None = 1,
    rope_theta: float | None = 1000000.0,
    quant_group_size: int | None = 0,
    state_kind: str | None = "paged_kv",
    pack_format: str | None = "v1",
) -> str:
    """Consumer-independent canonical digest of packed KV tensor layout.

    Raises `ValueError("LAYOUT_UNDERIVABLE: ...")` if any required parameter is None/missing
    so a consumer NEVER silently assumes defaults (LMCache #4463 / Dynamo #14416 class).
    """
    fields = {
        "dtype": dtype,
        "endianness": endianness,
        "dim_order": list(dim_order) if dim_order is not None else None,
        "page_size_tokens": page_size_tokens,
        "block_size": block_size,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "scale_mode": scale_mode,
        "tp_rank": tp_rank,
        "tp_world_size": tp_world_size,
        "q_group_interleave_stride": q_group_interleave_stride,
        "rope_theta": rope_theta,
        "quant_group_size": quant_group_size,
        "state_kind": state_kind,
        "pack_format": pack_format,
    }
    missing = [k for k, v in fields.items() if v is None or v == ""]
    if missing:
        raise ValueError(f"LAYOUT_UNDERIVABLE: missing consumer layout parameters {missing}")
    if fields["endianness"] not in ("little", "big"):
        raise ValueError(f"LAYOUT_UNDERIVABLE: explicit endianness required, got {fields['endianness']!r}")
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2s(canonical, digest_size=16, person=b"DKKVLAY1").hexdigest()


def keyed_blake2s_merkle_tree(
    payload: bytes | bytearray | memoryview,
    mac_key: bytes,
    *,
    chunk_size: int = DEFAULT_SEAL_CHUNK_BYTES,
) -> tuple[bytes, list[bytes]]:
    """Return `(root_16_bytes, leaf_hashes)` enabling O(touched_leaves) partial-restore proofs."""
    if not mac_key:
        raise ValueError("mac_key must be non-empty for keyed KV-Seal MAC")
    key_32 = hashlib.blake2s(mac_key, digest_size=32, person=b"DKKVKEY1").digest()
    mv = memoryview(payload).cast("B")
    n = len(mv)
    if n == 0:
        leaf = hashlib.blake2s(
            KV_SEAL_MAC_DOMAIN + b"\x00\x00\x00\x00",
            digest_size=16,
            key=key_32,
        ).digest()
        return leaf, [leaf]

    offsets = list(range(0, n, chunk_size))

    def _hash_leaf(item: tuple[int, int]) -> bytes:
        idx, off = item
        h = hashlib.blake2s(digest_size=16, key=key_32)
        h.update(KV_SEAL_MAC_DOMAIN)
        h.update(idx.to_bytes(4, "little"))
        h.update(mv[off : off + chunk_size])
        return h.digest()

    if len(offsets) >= 2 and n >= 512 * 1024:
        leaves = list(_get_merkle_pool().map(_hash_leaf, enumerate(offsets)))
    else:
        leaves = [_hash_leaf((idx, off)) for idx, off in enumerate(offsets)]

    level = list(leaves)
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            h = hashlib.blake2s(digest_size=16, key=key_32)
            h.update(KV_SEAL_NODE_DOMAIN)
            h.update(left)
            h.update(right)
            nxt.append(h.digest())
        level = nxt
    return level[0], leaves


def verify_merkle_partial_leaves(
    payload: bytes | bytearray | memoryview,
    mac_key: bytes,
    leaf_hashes_ref: Sequence[bytes],
    expected_root: bytes,
    leaf_indices: Sequence[int],
    *,
    chunk_size: int = DEFAULT_SEAL_CHUNK_BYTES,
) -> tuple[bool, int]:
    """Verify ONLY `leaf_indices` against `expected_root` in O(|leaf_indices|) bytes touched.

    Returns `(ok, bytes_hashed)`. Beats full-buffer CRC32 structurally on partial prefix restores.
    """
    if not leaf_hashes_ref or not leaf_indices:
        return False, 0
    key_32 = hashlib.blake2s(mac_key, digest_size=32, person=b"DKKVKEY1").digest()
    mv = memoryview(payload).cast("B")
    leaves = list(leaf_hashes_ref)
    bytes_hashed = 0
    for idx in leaf_indices:
        if idx < 0 or idx >= len(leaves):
            return False, bytes_hashed
        off = idx * chunk_size
        chunk = mv[off : off + chunk_size]
        bytes_hashed += len(chunk)
        h = hashlib.blake2s(digest_size=16, key=key_32)
        h.update(KV_SEAL_MAC_DOMAIN)
        h.update(idx.to_bytes(4, "little"))
        h.update(chunk)
        leaves[idx] = h.digest()

    level = leaves
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            h = hashlib.blake2s(digest_size=16, key=key_32)
            h.update(KV_SEAL_NODE_DOMAIN)
            h.update(left)
            h.update(right)
            nxt.append(h.digest())
        level = nxt
    return hmac.compare_digest(level[0], expected_root), bytes_hashed


def _get_merkle_pool() -> ThreadPoolExecutor:
    global _MERKLE_POOL
    if _MERKLE_POOL is None:
        with _MERKLE_POOL_LOCK:
            if _MERKLE_POOL is None:
                _MERKLE_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="dk-kvseal")
    return _MERKLE_POOL


# Optional real LMCache base class when running inside vLLM / LMCache environments
try:  # pragma: no cover - exercised on Linux LMCache node
    from lmcache.inprocess.v1.storage_backend.abstract_backend import (  # type: ignore[import-not-found]
        StorageBackendInterface as _LMCacheBase,
    )
    HAS_LMCACHE = True
except Exception:  # pragma: no cover - standalone mode
    _LMCacheBase = object  # type: ignore[assignment,misc]
    HAS_LMCACHE = False


def _extract_view(mem_obj: Any) -> memoryview:
    """Zero-copy contiguous memoryview over an LMCache MemoryObj, memoryview, bytes, or bytearray."""
    if mem_obj is None:
        return memoryview(b"")
    if isinstance(mem_obj, memoryview):
        return mem_obj.cast("B")
    if isinstance(mem_obj, (bytes, bytearray)):
        return memoryview(mem_obj)
    ba = getattr(mem_obj, "byte_array", None)
    if ba is not None:
        return memoryview(ba).cast("B")
    tensor = getattr(mem_obj, "tensor", None)
    if tensor is not None:
        if hasattr(tensor, "detach"):
            t = tensor.detach().cpu().contiguous()
            return memoryview(t.numpy()).cast("B")
        if hasattr(tensor, "tobytes"):
            return memoryview(bytes(tensor.tobytes()))
    raw = getattr(mem_obj, "data", None)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return memoryview(raw).cast("B")
    raise TypeError(f"Unsupported KV payload object: {type(mem_obj).__name__}")


def _extract_bytes(mem_obj: Any) -> bytes:
    """Copy contiguous raw bytes from a KV payload object (used when snapshotting at admission)."""
    return _extract_view(mem_obj).tobytes()


def _canonical_key_str(key: Any) -> str:
    """Canonical deterministic string key for LMCache CacheEngineKey or plain str/bytes."""
    if isinstance(key, str):
        return key
    if isinstance(key, bytes):
        return key.hex()
    # LMCache CacheEngineKey exposes to_string() or structured attributes
    to_s = getattr(key, "to_string", None)
    if callable(to_s):
        return str(to_s())
    return str(key)


def compute_scoped_epoch(
    tenant_id: str,
    memory_snapshots: Sequence[tuple[str, str]],
) -> tuple[str, str]:
    """Compute a scoped bi-temporal epoch digest strictly over the read memory subset.

    Args:
        tenant_id: Tenant or workspace isolation identifier.
        memory_snapshots: Sequence of `(record_id, version_fingerprint)` pairs representing
            ONLY the bi-temporal memory records actually read into the prompt prefix.

    Returns:
        `(scoped_epoch_hex, memory_ids_hash_hex)` — both 32-char lowercase BLAKE2s-128 hex strings.
        Mutating any record NOT in `memory_snapshots` leaves both hashes bit-identical!
    """
    norm_pairs = sorted((str(rid), str(ver)) for rid, ver in memory_snapshots)
    h_ids = hashlib.blake2s(digest_size=16, person=b"DKSCPID1")
    h_ep = hashlib.blake2s(digest_size=16, person=b"DKSCPEP1")
    h_ids.update(tenant_id.encode("utf-8"))
    h_ep.update(tenant_id.encode("utf-8"))
    for rid, ver in norm_pairs:
        rb = rid.encode("utf-8")
        vb = ver.encode("utf-8")
        h_ids.update(b"\x1f" + rb)
        h_ep.update(b"\x1f" + rb + b"\x1e" + vb)
    return h_ep.hexdigest(), h_ids.hexdigest()


def compute_scoped_epoch_from_store(
    store: Any,
    tenant_id: str,
    record_ids: Sequence[str],
) -> tuple[str, str]:
    """Derive a scoped epoch directly from a `MemoryStore` for ONLY `record_ids`.

    Queries each record's live `(status, valid_from, valid_to, content_hash)` from SQLite
    (`semantic_facts`, `entity_claims`, `journal`), so superseding any referenced
    record flips the scoped epoch immediately while unrelated writes cause ZERO churn.
    """
    snaps: list[tuple[str, str]] = []
    conn = getattr(store, "conn", None) or getattr(store, "_conn", None)
    if conn is None:
        return compute_scoped_epoch(tenant_id, [(rid, "missing") for rid in record_ids])
    for rid in sorted({str(r) for r in record_ids}):
        ver = "absent"
        for tbl, id_col, cols in (
            ("semantic_facts", "id", "status, valid_from, valid_to, fact"),
            ("entity_claims", "id", "status, valid_from, valid_to, value_hash, superseded_by"),
            ("journal", "id", "status, valid_from, valid_to, observation"),
        ):
            try:
                row = conn.execute(f"SELECT {cols} FROM {tbl} WHERE {id_col} = ?", (rid,)).fetchone()
            except Exception:
                row = None
            if row is not None:
                raw_txt = "|".join([tbl] + [str(x) for x in row]).encode("utf-8")
                ver = hashlib.blake2s(raw_txt, digest_size=16).hexdigest()
                break
        snaps.append((rid, ver))
    return compute_scoped_epoch(tenant_id, snaps)


def keyed_blake2s_merkle_root(
    payload: bytes | bytearray | memoryview,
    mac_key: bytes,
    *,
    chunk_size: int = DEFAULT_SEAL_CHUNK_BYTES,
) -> tuple[bytes, int]:
    """Compute a keyed BLAKE2s-128 Merkle root over `payload` split into `chunk_size` blocks.

    Uses zero-copy `memoryview` slices and GIL-released parallel C `hashlib.blake2s` across
    multi-chunk shards for multi-GB/s throughput with zero external dependencies.
    Returns `(root_16_bytes, num_chunks)`.
    """
    if not mac_key:
        raise ValueError("mac_key must be non-empty for keyed KV-Seal MAC")
    key_32 = hashlib.blake2s(mac_key, digest_size=32, person=b"DKKVKEY1").digest()
    mv = memoryview(payload).cast("B")
    n = len(mv)
    if n == 0:
        leaf = hashlib.blake2s(
            KV_SEAL_MAC_DOMAIN + b"\x00\x00\x00\x00",
            digest_size=16,
            key=key_32,
        ).digest()
        return leaf, 1

    offsets = list(range(0, n, chunk_size))
    num_chunks = len(offsets)

    def _hash_leaf(item: tuple[int, int]) -> bytes:
        idx, off = item
        h = hashlib.blake2s(digest_size=16, key=key_32)
        h.update(KV_SEAL_MAC_DOMAIN)
        h.update(idx.to_bytes(4, "little"))
        h.update(mv[off : off + chunk_size])
        return h.digest()

    if num_chunks >= 2 and n >= 512 * 1024:
        pool = _get_merkle_pool()
        leaves = list(pool.map(_hash_leaf, enumerate(offsets)))
    else:
        leaves = [_hash_leaf((idx, off)) for idx, off in enumerate(offsets)]

    level = leaves
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            h = hashlib.blake2s(digest_size=16, key=key_32)
            h.update(KV_SEAL_NODE_DOMAIN)
            h.update(left)
            h.update(right)
            nxt.append(h.digest())
        level = nxt
    return level[0], num_chunks


@dataclass(frozen=True)
class KvSealEnvelope:
    """Cryptographic integrity, consumer-compatibility, and scoped-epoch envelope for one KV shard."""

    version: str
    chunk_key: str
    tenant_id: str
    model_id: str
    scoped_epoch_hex: str
    memory_ids_hash_hex: str
    payload_len: int
    chunk_size: int
    num_chunks: int
    merkle_root_hex: str
    generation_id: int
    admitted_at_ns: int
    mediator_pubkey_hex: str
    ed25519_sig_hex: str
    # v1.1 consumer-derived compatibility fields (SGLang #26792 weight revision + LMCache #4463 layout)
    model_revision: str = ""
    layout_signature: str = ""
    steering_signature: str = ""

    def signing_message(self) -> bytes:
        body: dict[str, Any] = {
            "version": self.version,
            "chunk_key": self.chunk_key,
            "tenant_id": self.tenant_id,
            "model_id": self.model_id,
            "scoped_epoch_hex": self.scoped_epoch_hex,
            "memory_ids_hash_hex": self.memory_ids_hash_hex,
            "payload_len": self.payload_len,
            "chunk_size": self.chunk_size,
            "num_chunks": self.num_chunks,
            "merkle_root_hex": self.merkle_root_hex,
            "generation_id": self.generation_id,
            "admitted_at_ns": self.admitted_at_ns,
            "mediator_pubkey_hex": self.mediator_pubkey_hex,
        }
        if self.version != "kv-seal/v1" or self.model_revision or self.layout_signature or self.steering_signature:
            body["model_revision"] = self.model_revision
            body["layout_signature"] = self.layout_signature
            body["steering_signature"] = self.steering_signature
        canonical = json.dumps(
            body,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return KV_SEAL_SIG_DOMAIN + canonical

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "chunk_key": self.chunk_key,
            "tenant_id": self.tenant_id,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "layout_signature": self.layout_signature,
            "steering_signature": self.steering_signature,
            "scoped_epoch_hex": self.scoped_epoch_hex,
            "memory_ids_hash_hex": self.memory_ids_hash_hex,
            "payload_len": self.payload_len,
            "chunk_size": self.chunk_size,
            "num_chunks": self.num_chunks,
            "merkle_root_hex": self.merkle_root_hex,
            "generation_id": self.generation_id,
            "admitted_at_ns": self.admitted_at_ns,
            "mediator_pubkey_hex": self.mediator_pubkey_hex,
            "ed25519_sig_hex": self.ed25519_sig_hex,
        }


@dataclass
class KvSealCheckResult:
    ok: bool
    code: str
    detail: str
    elapsed_ms: float
    chunk_key: str
    payload_len: int = 0
    generation_id: int = 0
    merkle_root_hex: str = ""
    native_ed25519: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "code": self.code,
            "detail": self.detail,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "chunk_key": self.chunk_key,
            "payload_len": self.payload_len,
            "generation_id": self.generation_id,
            "merkle_root_hex": self.merkle_root_hex,
            "native_ed25519": self.native_ed25519,
        }


class KvSealEngine:
    """Stateless-capable cryptographic sealer/verifier for `kv-seal/v1` shards."""

    def __init__(
        self,
        *,
        mac_key: bytes,
        mediator_keypair: Ed25519Keypair,
        trusted_pubkeys_hex: Optional[Iterable[str]] = None,
        chunk_size: int = DEFAULT_SEAL_CHUNK_BYTES,
    ) -> None:
        if not mac_key:
            raise ValueError("mac_key is required")
        self.mac_key = bytes(mac_key)
        self.keypair = mediator_keypair
        self.chunk_size = int(chunk_size)
        trusted = {mediator_keypair.public_key.hex().lower()}
        if trusted_pubkeys_hex:
            trusted.update(pk.lower() for pk in trusted_pubkeys_hex)
        self.trusted_pubkeys_hex = trusted
        self._native = get_native_core() is not None

    def seal(
        self,
        key: Any,
        payload: bytes,
        *,
        tenant_id: str,
        model_id: str,
        scoped_epoch_hex: str,
        memory_ids_hash_hex: str = "",
        generation_id: int = 1,
        model_revision: str = "",
        layout_signature: str = "",
        steering_signature: str = "",
    ) -> KvSealEnvelope:
        k_str = _canonical_key_str(key)
        root_b, num_chunks = keyed_blake2s_merkle_root(
            payload, self.mac_key, chunk_size=self.chunk_size
        )
        draft = KvSealEnvelope(
            version=KV_SEAL_VERSION,
            chunk_key=k_str,
            tenant_id=tenant_id,
            model_id=model_id,
            scoped_epoch_hex=scoped_epoch_hex,
            memory_ids_hash_hex=memory_ids_hash_hex,
            payload_len=len(payload),
            chunk_size=self.chunk_size,
            num_chunks=num_chunks,
            merkle_root_hex=root_b.hex(),
            generation_id=int(generation_id),
            admitted_at_ns=time.time_ns(),
            mediator_pubkey_hex=self.keypair.public_key.hex(),
            ed25519_sig_hex="",
            model_revision=str(model_revision),
            layout_signature=str(layout_signature),
            steering_signature=str(steering_signature),
        )
        sig = ed25519_sign(self.keypair.seed, draft.signing_message())
        return KvSealEnvelope(
            version=draft.version,
            chunk_key=draft.chunk_key,
            tenant_id=draft.tenant_id,
            model_id=draft.model_id,
            scoped_epoch_hex=draft.scoped_epoch_hex,
            memory_ids_hash_hex=draft.memory_ids_hash_hex,
            payload_len=draft.payload_len,
            chunk_size=draft.chunk_size,
            num_chunks=draft.num_chunks,
            merkle_root_hex=draft.merkle_root_hex,
            generation_id=draft.generation_id,
            admitted_at_ns=draft.admitted_at_ns,
            mediator_pubkey_hex=draft.mediator_pubkey_hex,
            ed25519_sig_hex=sig.hex(),
            model_revision=draft.model_revision,
            layout_signature=draft.layout_signature,
            steering_signature=draft.steering_signature,
        )

    def verify(
        self,
        key: Any,
        payload: bytes | bytearray | memoryview,
        envelope: Optional[KvSealEnvelope],
        *,
        expected_tenant_id: str,
        expected_model_id: str,
        current_scoped_epoch_hex: str,
        expected_generation_id: Optional[int] = None,
        expected_model_revision: Optional[str] = None,
        expected_layout_signature: Optional[str] = None,
        expected_steering_signature: Optional[str] = None,
    ) -> KvSealCheckResult:
        t0 = time.perf_counter()
        k_str = _canonical_key_str(key)
        if envelope is None:
            return KvSealCheckResult(
                ok=False,
                code="MISSING_ENVELOPE",
                detail="No kv-seal/v1.1 envelope found for shard",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                native_ed25519=self._native,
            )

        if envelope.version not in KV_SEAL_SUPPORTED_VERSIONS or envelope.chunk_key != k_str:
            return KvSealCheckResult(
                ok=False,
                code="KEY_OR_VERSION_MISMATCH",
                detail=f"Envelope key/version mismatch ({envelope.version}, {envelope.chunk_key})",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )

        # 1. Verify mediator trust + RFC 8032 Ed25519 signature BEFORE trusting any metadata
        pub_hex = envelope.mediator_pubkey_hex.lower()
        if pub_hex not in self.trusted_pubkeys_hex:
            return KvSealCheckResult(
                ok=False,
                code="UNTRUSTED_MEDIATOR",
                detail=f"Mediator pubkey {pub_hex[:16]}... is not in trusted_pubkeys_hex",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )
        try:
            pub_b = bytes.fromhex(envelope.mediator_pubkey_hex)
            sig_b = bytes.fromhex(envelope.ed25519_sig_hex)
            sig_ok = ed25519_verify(pub_b, envelope.signing_message(), sig_b)
        except Exception:
            sig_ok = False
        if not sig_ok:
            return KvSealCheckResult(
                ok=False,
                code="BAD_SIGNATURE",
                detail="RFC 8032 Ed25519 mediator signature verification failed",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )

        # 2. Tenant, model, and scoped bi-temporal epoch checks (constant-time comparisons)
        if not hmac.compare_digest(envelope.tenant_id, expected_tenant_id):
            return KvSealCheckResult(
                ok=False,
                code="TENANT_MISMATCH",
                detail=f"Tenant mismatch: shard={envelope.tenant_id} expected={expected_tenant_id}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )
        if not hmac.compare_digest(envelope.model_id, expected_model_id):
            return KvSealCheckResult(
                ok=False,
                code="MODEL_MISMATCH",
                detail=f"Model mismatch: shard={envelope.model_id} expected={expected_model_id}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )
        # 2b. Consumer-derived weight revision, packed KV layout, and steering checks
        #     (SGLang #26792 online weight-update zombie hit & LMCache #4463 / Dynamo #14416 layout mismatch)
        if expected_model_revision is not None and not hmac.compare_digest(
            envelope.model_revision, expected_model_revision
        ):
            return KvSealCheckResult(
                ok=False,
                code="MODEL_REVISION_MISMATCH",
                detail=(
                    f"Weight/adapter revision changed (SGLang #26792 class): "
                    f"shard={envelope.model_revision} expected={expected_model_revision}"
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )
        if expected_layout_signature is not None and not hmac.compare_digest(
            envelope.layout_signature, expected_layout_signature
        ):
            return KvSealCheckResult(
                ok=False,
                code="LAYOUT_MISMATCH",
                detail=(
                    f"Packed KV layout/dtype/rank mismatch (LMCache #4463 / Dynamo #14416 class): "
                    f"shard={envelope.layout_signature} expected={expected_layout_signature}"
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )
        if expected_steering_signature is not None and not hmac.compare_digest(
            envelope.steering_signature, expected_steering_signature
        ):
            return KvSealCheckResult(
                ok=False,
                code="STEERING_MISMATCH",
                detail=(
                    f"Control-vector / steering config mismatch: "
                    f"shard={envelope.steering_signature} expected={expected_steering_signature}"
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )
        if not hmac.compare_digest(envelope.scoped_epoch_hex, current_scoped_epoch_hex):
            return KvSealCheckResult(
                ok=False,
                code="STALE_SCOPED_EPOCH",
                detail=(
                    f"Scoped bi-temporal memory epoch changed: shard={envelope.scoped_epoch_hex[:16]} "
                    f"live={current_scoped_epoch_hex[:16]}"
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )

        # 3. Late-completion / buffer-reclaim generation fence (LMCache Issue #5375 class)
        if expected_generation_id is not None and envelope.generation_id != expected_generation_id:
            return KvSealCheckResult(
                ok=False,
                code="GENERATION_RACE",
                detail=f"Stale async generation: envelope={envelope.generation_id} expected={expected_generation_id}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )

        # 4. Payload length & keyed BLAKE2s-128 Merkle MAC check (torn-write / bit-flip / poisoning)
        if len(payload) != envelope.payload_len:
            return KvSealCheckResult(
                ok=False,
                code="PAYLOAD_LEN_MISMATCH",
                detail=f"Torn payload length: got={len(payload)} expected={envelope.payload_len}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                native_ed25519=self._native,
            )

        root_b, _ = keyed_blake2s_merkle_root(
            payload, self.mac_key, chunk_size=envelope.chunk_size
        )
        if not hmac.compare_digest(root_b.hex(), envelope.merkle_root_hex):
            return KvSealCheckResult(
                ok=False,
                code="MERKLE_MAC_MISMATCH",
                detail=f"Keyed BLAKE2s-128 Merkle MAC mismatch: got={root_b.hex()[:16]} expected={envelope.merkle_root_hex[:16]}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                chunk_key=k_str,
                payload_len=len(payload),
                generation_id=envelope.generation_id,
                merkle_root_hex=root_b.hex(),
                native_ed25519=self._native,
            )

        return KvSealCheckResult(
            ok=True,
            code="OK",
            detail="kv-seal/v1 verified (Ed25519 + scoped epoch + generation + keyed BLAKE2s-128 Merkle)",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            chunk_key=k_str,
            payload_len=len(payload),
            generation_id=envelope.generation_id,
            merkle_root_hex=root_b.hex(),
            native_ed25519=self._native,
        )


@dataclass
class ScopeContext:
    """Active consumer-derived tenant, model, weight revision, KV layout, steering & scoped epoch."""

    tenant_id: str
    model_id: str
    scoped_epoch_hex: str
    memory_ids_hash_hex: str = ""
    model_revision: str = ""
    layout_signature: str = ""
    steering_signature: str = ""


class KvSealLMCacheBackend(_LMCacheBase):  # type: ignore[misc,valid-type]
    """Drop-in LMCache `StorageBackendInterface` wrapper enforcing `kv-seal/v1`.

    Verifies at BOTH:
      - **Admission (`batched_submit_put_task`):** snapshots payload bytes, increments monotonic
        per-key `generation_id`, seals with keyed BLAKE2s-128 Merkle MAC + Ed25519 mediator
        signature bound to the active `ScopeContext`, and re-checks byte integrity against
        concurrent buffer mutation before committing the envelope.
      - **Load completion (`get_blocking`, `batched_get_blocking`, `batched_get_non_blocking`):**
        verifies Ed25519 signature, tenant/model isolation, live scoped bi-temporal epoch,
        generation fence (blocking late async completions / reclaimed-buffer races), payload
        length, and keyed Merkle MAC. Fails closed on ANY mismatch by evicting the shard from
        `real_backend` and returning a cache miss (`None` / omitted) for clean recomputation.
    """

    def __init__(
        self,
        real_backend: Any,
        seal_engine: KvSealEngine,
        *,
        scope_resolver: Callable[[Any], ScopeContext],
        audit_ledger: Optional[CommitLedger] = None,
        evict_on_fail: bool = True,
    ) -> None:
        if HAS_LMCACHE and hasattr(real_backend, "dst_device"):
            super().__init__(dst_device=real_backend.dst_device)
        self.real_backend = real_backend
        self.engine = seal_engine
        self.scope_resolver = scope_resolver
        self.audit_ledger = audit_ledger
        self.evict_on_fail = evict_on_fail
        self._lock = threading.RLock()
        self._envelopes: dict[str, KvSealEnvelope] = {}
        self._generations: dict[str, int] = {}
        self._stats: dict[str, int] = {
            "admitted": 0,
            "admit_race_rejected": 0,
            "verified_hits": 0,
            "rejected_tamper": 0,
            "rejected_stale_epoch": 0,
            "rejected_generation_race": 0,
            "rejected_other": 0,
        }
        self._last_results: list[KvSealCheckResult] = []

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def get_envelope(self, key: Any) -> Optional[KvSealEnvelope]:
        with self._lock:
            return self._envelopes.get(_canonical_key_str(key))

    def inject_envelope_for_test(self, key: Any, env: KvSealEnvelope) -> None:
        """Test hook to inject a forged/stale envelope without bypassing verification."""
        with self._lock:
            self._envelopes[_canonical_key_str(key)] = env

    def _record_rejection(self, key: Any, res: KvSealCheckResult) -> None:
        with self._lock:
            if res.code in ("MERKLE_MAC_MISMATCH", "PAYLOAD_LEN_MISMATCH", "BAD_SIGNATURE", "UNTRUSTED_MEDIATOR"):
                self._stats["rejected_tamper"] += 1
            elif res.code == "STALE_SCOPED_EPOCH":
                self._stats["rejected_stale_epoch"] += 1
            elif res.code == "GENERATION_RACE":
                self._stats["rejected_generation_race"] += 1
            else:
                self._stats["rejected_other"] += 1
            self._last_results.append(res)
            if len(self._last_results) > 128:
                self._last_results = self._last_results[-64:]
            self._envelopes.pop(_canonical_key_str(key), None)
        if self.evict_on_fail and hasattr(self.real_backend, "remove"):
            try:
                self.real_backend.remove(key, free_obj=True)
            except Exception:
                pass
        if self.audit_ledger is not None:
            self.audit_ledger.append(
                self.engine.keypair,
                action="kv_seal.reject",
                target=res.chunk_key,
                decision="REFUSE",
                metadata=res.to_dict(),
            )

    def _verify_loaded(self, key: Any, mem_obj: Any, expected_gen: Optional[int] = None) -> Optional[Any]:
        if mem_obj is None:
            return None
        k_str = _canonical_key_str(key)
        with self._lock:
            env = self._envelopes.get(k_str)
            live_gen = self._generations.get(k_str)
        scope = self.scope_resolver(key)
        payload = _extract_view(mem_obj)
        check_gen = expected_gen if expected_gen is not None else live_gen
        res = self.engine.verify(
            key,
            payload,
            env,
            expected_tenant_id=scope.tenant_id,
            expected_model_id=scope.model_id,
            current_scoped_epoch_hex=scope.scoped_epoch_hex,
            expected_generation_id=check_gen,
            expected_model_revision=scope.model_revision if scope.model_revision else None,
            expected_layout_signature=scope.layout_signature if scope.layout_signature else None,
            expected_steering_signature=scope.steering_signature if scope.steering_signature else None,
        )
        if not res.ok:
            self._record_rejection(key, res)
            return None
        with self._lock:
            self._stats["verified_hits"] += 1
            self._last_results.append(res)
            if len(self._last_results) > 128:
                self._last_results = self._last_results[-64:]
        return mem_obj

    # --- LMCache StorageBackendInterface methods ---

    def contains(self, key: Any, pin: bool = False) -> bool:
        k_str = _canonical_key_str(key)
        with self._lock:
            env = self._envelopes.get(k_str)
        if env is None:
            return False
        scope = self.scope_resolver(key)
        if not (
            hmac.compare_digest(env.tenant_id, scope.tenant_id)
            and hmac.compare_digest(env.model_id, scope.model_id)
            and hmac.compare_digest(env.scoped_epoch_hex, scope.scoped_epoch_hex)
            and (not scope.model_revision or hmac.compare_digest(env.model_revision, scope.model_revision))
            and (not scope.layout_signature or hmac.compare_digest(env.layout_signature, scope.layout_signature))
            and (not scope.steering_signature or hmac.compare_digest(env.steering_signature, scope.steering_signature))
        ):
            # Fast-path scoped epoch / compatibility eviction before touching NVMe/network!
            if not hmac.compare_digest(env.tenant_id, scope.tenant_id):
                code = "TENANT_MISMATCH"
            elif scope.model_revision and not hmac.compare_digest(env.model_revision, scope.model_revision):
                code = "MODEL_REVISION_MISMATCH"
            elif scope.layout_signature and not hmac.compare_digest(env.layout_signature, scope.layout_signature):
                code = "LAYOUT_MISMATCH"
            elif scope.steering_signature and not hmac.compare_digest(env.steering_signature, scope.steering_signature):
                code = "STEERING_MISMATCH"
            else:
                code = "STALE_SCOPED_EPOCH"
            self._record_rejection(
                key,
                KvSealCheckResult(
                    ok=False,
                    code=code,
                    detail=f"Fast-path contains() rejected incompatible or stale shard ({code})",
                    elapsed_ms=0.0,
                    chunk_key=k_str,
                    generation_id=env.generation_id,
                    native_ed25519=self.engine._native,
                ),
            )
            return False
        return bool(self.real_backend.contains(key, pin))

    def exists_in_put_tasks(self, key: Any) -> bool:
        return bool(self.real_backend.exists_in_put_tasks(key))

    def batched_submit_put_task(
        self,
        keys: Sequence[Any],
        memory_objs: List[Any],
        transfer_spec: Any = None,
        on_complete_callback: Optional[Callable[[Any], None]] = None,
    ) -> None:
        admit_keys: list[Any] = []
        admit_objs: list[Any] = []
        admit_envs: list[tuple[str, int, KvSealEnvelope]] = []

        for key, obj in zip(keys, memory_objs):
            k_str = _canonical_key_str(key)
            scope = self.scope_resolver(key)
            snap_before = _extract_bytes(obj)
            with self._lock:
                gen = self._generations.get(k_str, 0) + 1
                self._generations[k_str] = gen
            env = self.engine.seal(
                key,
                snap_before,
                tenant_id=scope.tenant_id,
                model_id=scope.model_id,
                scoped_epoch_hex=scope.scoped_epoch_hex,
                memory_ids_hash_hex=scope.memory_ids_hash_hex,
                generation_id=gen,
                model_revision=scope.model_revision,
                layout_signature=scope.layout_signature,
                steering_signature=scope.steering_signature,
            )
            # Re-read buffer to catch concurrent mutation / torn-write during admission!
            snap_after = _extract_bytes(obj)
            if snap_after != snap_before:
                with self._lock:
                    self._stats["admit_race_rejected"] += 1
                continue
            admit_keys.append(key)
            admit_objs.append(obj)
            admit_envs.append((k_str, gen, env))

        if not admit_keys:
            return

        with self._lock:
            for k_str, _gen, env in admit_envs:
                self._envelopes[k_str] = env
                self._stats["admitted"] += 1

        self.real_backend.batched_submit_put_task(
            admit_keys, admit_objs, transfer_spec, on_complete_callback
        )

    def get_blocking(self, key: Any) -> Optional[Any]:
        k_str = _canonical_key_str(key)
        with self._lock:
            start_gen = self._generations.get(k_str)
        obj = self.real_backend.get_blocking(key)
        return self._verify_loaded(key, obj, expected_gen=start_gen)

    def batched_get_blocking(self, keys: List[Any]) -> List[Optional[Any]]:
        with self._lock:
            start_gens = [self._generations.get(_canonical_key_str(k)) for k in keys]
        objs = self.real_backend.batched_get_blocking(keys)
        return [
            self._verify_loaded(k, o, expected_gen=g)
            for k, o, g in zip(keys, objs, start_gens)
        ]

    async def batched_get_non_blocking(
        self,
        lookup_id: str,
        keys: list[Any],
        transfer_spec: Any = None,
    ) -> list[Any]:
        """Async load-completion gate protecting against Issue #5375 buffer-reclaim & late-write races."""
        with self._lock:
            start_gens = [self._generations.get(_canonical_key_str(k)) for k in keys]
        objs = await self.real_backend.batched_get_non_blocking(lookup_id, keys, transfer_spec)
        verified: list[Any] = []
        for k, o, start_gen in zip(keys, objs, start_gens):
            k_str = _canonical_key_str(k)
            with self._lock:
                end_gen = self._generations.get(k_str)
            # If generation moved while async I/O was in flight, fail closed!
            if start_gen is None or end_gen != start_gen:
                self._record_rejection(
                    k,
                    KvSealCheckResult(
                        ok=False,
                        code="GENERATION_RACE",
                        detail=f"Async load generation shifted mid-flight ({start_gen} -> {end_gen})",
                        elapsed_ms=0.0,
                        chunk_key=k_str,
                        generation_id=end_gen or 0,
                        native_ed25519=self.engine._native,
                    ),
                )
                continue
            checked = self._verify_loaded(k, o, expected_gen=start_gen)
            if checked is not None:
                verified.append(checked)
        return verified

    async def batched_async_contains(
        self,
        lookup_id: str,
        keys: list[Any],
        pin: bool = False,
    ) -> int:
        valid_prefix: list[Any] = []
        for k in keys:
            if not self.contains(k, pin=False):
                break
            valid_prefix.append(k)
        if not valid_prefix:
            return 0
        return int(await self.real_backend.batched_async_contains(lookup_id, valid_prefix, pin))

    def pin(self, key: Any) -> bool:
        return bool(self.real_backend.pin(key))

    def unpin(self, key: Any) -> bool:
        return bool(self.real_backend.unpin(key))

    def remove(self, key: Any, free_obj: bool = True) -> bool:
        with self._lock:
            k_str = _canonical_key_str(key)
            self._envelopes.pop(k_str, None)
            self._generations[k_str] = self._generations.get(k_str, 0) + 1
        return bool(self.real_backend.remove(key, free_obj))

    def batched_remove(self, keys: list[Any], free_obj: bool = True) -> int:
        with self._lock:
            for k in keys:
                k_str = _canonical_key_str(k)
                self._envelopes.pop(k_str, None)
                self._generations[k_str] = self._generations.get(k_str, 0) + 1
        return int(self.real_backend.batched_remove(keys, free_obj))

    def get_allocator_backend(self):  # type: ignore[no-untyped-def]
        return self.real_backend.get_allocator_backend()

    def close(self) -> None:
        self.real_backend.close()
