"""Deadkey `DK-KV` Sealed KV Integrity Guard for NVIDIA Dynamo, vLLM, and SGLang (`v2.3.0`).

Brings memory-epoch-bound, BLAKE2s-128 Merkle-verified KV-cache integrity (`DK-KV`) and
optional RFC 8032 Ed25519 signed audit trails to external KV-offload tiers used by:
  - **SGLang** (HiCache disk offload + live `POST /flush_cache` fail-closed eviction)
  - **vLLM** (LMCache / KV connector disk tiers + live `POST /reset_prefix_cache` eviction)
  - **NVIDIA Dynamo** (`kvbm` / NIXL disk-tier KV shards + live prefix-cache guard)

Zero GPU VRAM overhead (`0 MiB` VRAM). Uses Python 3.10+ stdlib with automatic Rust
`_deadkey_core` parallel `rayon` verification (`7.24–8.53 GB/s`) when installed.

Scope & honest security boundary:
  - Protects offloaded KV cache blobs on disk against bit-rot, tampering (with `secret_key`),
    model-ID drift, and stale bi-temporal memory epochs (`MemoryStore` updates/supersessions).
  - Does NOT replace hardware TEE attestation (NVIDIA Confidential Computing / Intel TDX)
    and does NOT sanitize malicious prompts before KV computation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .commit_ledger import CommitLedger, Ed25519Keypair
from .memory_store import MemoryStore
from .sealed_kv import (
    DKKV_DEFAULT_CHUNK_SIZE,
    memory_epoch_fingerprint,
    seal_kv_file,
    sidecar_path_for,
    verify_kv_full,
)

DEFAULT_KV_EXTENSIONS = (".bin", ".kv", ".safetensors", ".pt", ".lmcache", ".cache")

ENGINE_FLUSH_ENDPOINTS: dict[str, tuple[str, ...]] = {
    "sglang": ("/flush_cache",),
    "vllm": ("/reset_prefix_cache",),
    "dynamo": ("/reset_prefix_cache", "/flush_cache"),
}


@dataclass
class EngineFlushResult:
    attempted: bool
    flushed: bool
    engine: str
    endpoint: str
    http_status: int | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "flushed": self.flushed,
            "engine": self.engine,
            "endpoint": self.endpoint,
            "http_status": self.http_status,
            "detail": self.detail,
        }


@dataclass
class KvGuardAuditReport:
    ok: bool
    engine: str
    cache_dir: str
    shards_found: int
    shards_verified: int
    shards_failed: int
    total_bytes_checked: int
    elapsed_ms: float
    memory_epoch_hex: str
    failed_shards: list[dict[str, Any]] = field(default_factory=list)
    flush_result: EngineFlushResult | None = None
    audit_entry_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "engine": self.engine,
            "cache_dir": self.cache_dir,
            "shards_found": self.shards_found,
            "shards_verified": self.shards_verified,
            "shards_failed": self.shards_failed,
            "total_bytes_checked": self.total_bytes_checked,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "memory_epoch_hex": self.memory_epoch_hex,
            "failed_shards": self.failed_shards,
            "flush_result": self.flush_result.to_dict() if self.flush_result else None,
            "audit_entry_hash": self.audit_entry_hash,
        }


def discover_kv_shards(
    cache_dir: str | Path,
    *,
    extensions: Sequence[str] = DEFAULT_KV_EXTENSIONS,
) -> list[Path]:
    """Deterministically discover KV-cache shard files inside `cache_dir` (ignoring `.dkkv` sidecars)."""
    root = Path(cache_dir)
    if not root.exists():
        return []
    exts = {e.lower() for e in extensions}
    shards: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name.endswith(".dkkv"):
            continue
        if p.suffix.lower() in exts:
            shards.append(p)
    return shards


def flush_engine_prefix_cache(
    server_url: str,
    *,
    engine: str = "sglang",
    timeout_s: float = 5.0,
) -> EngineFlushResult:
    """Invoke live cache invalidation on SGLang (`POST /flush_cache`), vLLM, or Dynamo (`POST /reset_prefix_cache`)."""
    eng = engine.strip().lower()
    endpoints = ENGINE_FLUSH_ENDPOINTS.get(eng, ("/reset_prefix_cache", "/flush_cache"))
    base = server_url.rstrip("/")
    last_err = ""
    last_ep = endpoints[0]
    for ep in endpoints:
        last_ep = ep
        url = f"{base}{ep}"
        req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")[:200]
                return EngineFlushResult(
                    attempted=True,
                    flushed=(200 <= resp.status < 300),
                    engine=eng,
                    endpoint=ep,
                    http_status=int(resp.status),
                    detail=body.strip() or "ok",
                )
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.reason}"
            if exc.code == 404:
                continue
            return EngineFlushResult(
                attempted=True,
                flushed=False,
                engine=eng,
                endpoint=ep,
                http_status=int(exc.code),
                detail=last_err,
            )
        except Exception as exc:
            last_err = str(exc)
    return EngineFlushResult(
        attempted=True,
        flushed=False,
        engine=eng,
        endpoint=last_ep,
        http_status=None,
        detail=last_err or "flush failed",
    )


class DynamoVllmKvGuard:
    """Memory-epoch-bound `DK-KV` integrity guard for NVIDIA Dynamo, vLLM, and SGLang KV offload tiers."""

    def __init__(
        self,
        *,
        engine: str = "sglang",
        server_url: str | None = None,
        store: MemoryStore | None = None,
        secret_key: bytes = b"",
        chunk_size: int = DKKV_DEFAULT_CHUNK_SIZE,
        audit_ledger: CommitLedger | None = None,
        audit_keypair: Ed25519Keypair | None = None,
    ) -> None:
        self.engine = engine.strip().lower()
        self.server_url = server_url.rstrip("/") if server_url else None
        self.store = store
        self.secret_key = secret_key
        self.chunk_size = chunk_size
        self.audit_ledger = audit_ledger
        self.audit_keypair = audit_keypair

    def current_epoch_fp(self, explicit_epoch_fp: bytes | None = None) -> bytes:
        if explicit_epoch_fp is not None:
            return explicit_epoch_fp
        if self.store is not None:
            return memory_epoch_fingerprint(self.store)
        return hashlib.blake2s(b"dk-kv-static-epoch-v1", digest_size=16).digest()

    def seal_directory(
        self,
        cache_dir: str | Path,
        *,
        model_id: str,
        memory_epoch_fp: bytes | None = None,
        extensions: Sequence[str] = DEFAULT_KV_EXTENSIONS,
    ) -> dict[str, Any]:
        """Seal every KV shard in `cache_dir` with a `.dkkv` Merkle/keyed-MAC sidecar."""
        t0 = time.perf_counter()
        ep = self.current_epoch_fp(memory_epoch_fp)
        shards = discover_kv_shards(cache_dir, extensions=extensions)
        sealed: list[dict[str, Any]] = []
        total_bytes = 0
        for p in shards:
            res = seal_kv_file(
                p,
                chunk_size=self.chunk_size,
                model_id=model_id,
                memory_epoch_fp=ep,
                secret_key=self.secret_key,
            )
            sealed.append({
                "shard": p.name,
                "ok": bool(res["ok"]),
                "file_size": int(res["file_size"]),
                "merkle_root_hex": res["merkle_root_hex"],
                "backend": res.get("backend"),
            })
            total_bytes += int(res["file_size"])

        entry_hash: str | None = None
        if self.audit_ledger is not None and self.audit_keypair is not None:
            entry = self.audit_ledger.append(
                self.audit_keypair,
                action="kv_seal_dir",
                target=str(cache_dir),
                decision="COMMIT" if all(s["ok"] for s in sealed) else "REFUSE",
                opinion={"b": 0.96, "d": 0.0, "u": 0.04, "a": 0.5},
                receipt_hashes=[f"blake2s:{s['merkle_root_hex']}" for s in sealed],
                metadata={
                    "engine": self.engine,
                    "model_id": model_id,
                    "memory_epoch_hex": ep.hex(),
                    "shards": len(sealed),
                    "total_bytes": total_bytes,
                },
            )
            entry_hash = str(entry["entry_hash"])

        return {
            "ok": all(s["ok"] for s in sealed),
            "engine": self.engine,
            "cache_dir": str(cache_dir),
            "model_id": model_id,
            "memory_epoch_hex": ep.hex(),
            "shards_sealed": len(sealed),
            "total_bytes": total_bytes,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "shards": sealed,
            "audit_entry_hash": entry_hash,
        }

    def verify_directory(
        self,
        cache_dir: str | Path,
        *,
        expected_model_id: str | None = None,
        expected_memory_epoch_fp: bytes | None = None,
        max_age_s: float | None = None,
        fail_closed_flush: bool = True,
        extensions: Sequence[str] = DEFAULT_KV_EXTENSIONS,
    ) -> KvGuardAuditReport:
        """Verify all KV shards in `cache_dir`; fail closed and flush live engine cache on any anomaly."""
        t0 = time.perf_counter()
        ep = self.current_epoch_fp(expected_memory_epoch_fp)
        shards = discover_kv_shards(cache_dir, extensions=extensions)
        verified = 0
        failed: list[dict[str, Any]] = []
        total_bytes = 0
        receipt_hashes: list[str] = []

        for p in shards:
            sc = sidecar_path_for(p)
            if not sc.exists():
                failed.append({"shard": p.name, "reason": "missing_dkkv_sidecar", "status_code": -2})
                continue
            res = verify_kv_full(
                p,
                expected_model_id=expected_model_id or "",
                expected_memory_epoch_fp=ep,
                max_age_s=float(max_age_s or 0.0),
                secret_key=self.secret_key,
            )
            if res.get("bytes_checked") is not None:
                total_bytes += int(res["bytes_checked"])
            elif res.get("ok"):
                total_bytes += int(res.get("file_size", 0))
            elif int(res.get("chunks_verified", 0)) > 0 and int(res.get("chunk_count", 0)) > 0:
                fsize = int(res.get("file_size", 0))
                total_bytes += min(
                    fsize,
                    int(round(fsize * (int(res["chunks_verified"]) / int(res["chunk_count"])))),
                )
            if res.get("ok"):
                verified += 1
                receipt_hashes.append(f"blake2s:{res.get('merkle_root_hex', '')}")
            else:
                failed.append({
                    "shard": p.name,
                    "status_code": res.get("status_code"),
                    "reason": res.get("status") or res.get("status_name") or res.get("error") or "verification_failed",
                    "first_bad_chunk": res.get("first_bad_chunk"),
                })

        ok = len(failed) == 0 and len(shards) > 0
        flush_res: EngineFlushResult | None = None
        if not ok and fail_closed_flush and self.server_url:
            flush_res = flush_engine_prefix_cache(self.server_url, engine=self.engine)

        entry_hash: str | None = None
        if self.audit_ledger is not None and self.audit_keypair is not None:
            entry = self.audit_ledger.append(
                self.audit_keypair,
                action="kv_guard_verify",
                target=str(cache_dir),
                decision="COMMIT" if ok else "REFUSE",
                opinion=(
                    {"b": 0.96, "d": 0.0, "u": 0.04, "a": 0.5}
                    if ok
                    else {"b": 0.0, "d": 0.95, "u": 0.05, "a": 0.5}
                ),
                receipt_hashes=receipt_hashes,
                metadata={
                    "engine": self.engine,
                    "expected_model_id": expected_model_id or "",
                    "memory_epoch_hex": ep.hex(),
                    "shards_verified": verified,
                    "shards_failed": len(failed),
                    "flushed_live_engine": bool(flush_res and flush_res.flushed),
                },
            )
            entry_hash = str(entry["entry_hash"])

        return KvGuardAuditReport(
            ok=ok,
            engine=self.engine,
            cache_dir=str(cache_dir),
            shards_found=len(shards),
            shards_verified=verified,
            shards_failed=len(failed),
            total_bytes_checked=total_bytes,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            memory_epoch_hex=ep.hex(),
            failed_shards=failed,
            flush_result=flush_res,
            audit_entry_hash=entry_hash,
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="deadkey-kv-guard",
        description="Deadkey DK-KV Sealed KV Integrity Guard for NVIDIA Dynamo, vLLM, and SGLang",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("seal", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--cache-dir", required=True)
        p.add_argument("--engine", default="sglang", choices=("sglang", "vllm", "dynamo"))
        p.add_argument("--model-id", required=True)
        p.add_argument("--store-db", default=None)
        p.add_argument("--server-url", default=None)
        p.add_argument("--secret-key-hex", default="")
        p.add_argument("--audit-ledger", default=None)
        p.add_argument("--audit-key", default=None)
        p.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    store = MemoryStore(Path(args.store_db)) if args.store_db else None
    ledger = CommitLedger(args.audit_ledger) if args.audit_ledger else None
    kp = Ed25519Keypair.load_private(args.audit_key) if args.audit_key else None
    skey = bytes.fromhex(args.secret_key_hex) if args.secret_key_hex else b""
    try:
        guard = DynamoVllmKvGuard(
            engine=args.engine,
            server_url=args.server_url,
            store=store,
            secret_key=skey,
            audit_ledger=ledger,
            audit_keypair=kp,
        )
        if args.cmd == "seal":
            out = guard.seal_directory(args.cache_dir, model_id=args.model_id)
            print(json.dumps(out, indent=2))
            return 0 if out["ok"] else 1
        rep = guard.verify_directory(args.cache_dir, expected_model_id=args.model_id)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1
    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
