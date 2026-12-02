"""Zero-dependency unittest suite for Deadkey `kv-seal/v1` scoped-epoch LMCache plugin."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence

from deadkey.commit_ledger import CommitLedger, Ed25519Keypair
from deadkey.kv_seal import (
    KvSealEngine,
    KvSealLMCacheBackend,
    ScopeContext,
    compute_scoped_epoch,
    compute_scoped_epoch_from_store,
)
from deadkey.memory_store import MemoryStore


@dataclass
class _DummyMemObj:
    byte_array: bytearray


class _InMemoryBackend:
    dst_device = "cpu"

    def __init__(self) -> None:
        self.store: dict[str, _DummyMemObj] = {}
        self.async_hook = None

    def contains(self, key: Any, pin: bool = False) -> bool:
        return str(key) in self.store

    def exists_in_put_tasks(self, key: Any) -> bool:
        return False

    def batched_submit_put_task(
        self,
        keys: Sequence[Any],
        memory_objs: List[Any],
        transfer_spec: Any = None,
        on_complete_callback=None,
    ) -> None:
        for k, obj in zip(keys, memory_objs):
            self.store[str(k)] = obj
            if on_complete_callback:
                on_complete_callback(k)

    def get_blocking(self, key: Any) -> Optional[Any]:
        return self.store.get(str(key))

    def batched_get_blocking(self, keys: List[Any]) -> List[Optional[Any]]:
        return [self.store.get(str(k)) for k in keys]

    async def batched_get_non_blocking(
        self, lookup_id: str, keys: list[Any], transfer_spec: Any = None
    ) -> list[Any]:
        if self.async_hook is not None:
            await self.async_hook()
        return [self.store[str(k)] for k in keys if str(k) in self.store]

    async def batched_async_contains(
        self, lookup_id: str, keys: list[Any], pin: bool = False
    ) -> int:
        n = 0
        for k in keys:
            if str(k) in self.store:
                n += 1
            else:
                break
        return n

    def pin(self, key: Any) -> bool:
        return str(key) in self.store

    def unpin(self, key: Any) -> bool:
        return str(key) in self.store

    def remove(self, key: Any, free_obj: bool = True) -> bool:
        return self.store.pop(str(key), None) is not None

    def batched_remove(self, keys: list[Any], free_obj: bool = True) -> int:
        return sum(1 for k in keys if self.remove(k, free_obj))

    def get_allocator_backend(self):
        return None

    def close(self) -> None:
        self.store.clear()


class TestKvSealV1(unittest.TestCase):
    def test_scoped_epoch_zero_thrash_on_unrelated_memory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dk_kvseal_t1_") as td:
            store = MemoryStore(Path(td) / "mem.db")
            try:
                r1 = store.add_semantic_fact("Policy A: max_retries=3", category="policy")
                r2 = store.add_semantic_fact("Policy B: region=us-east", category="policy")
                ep_before, ids_before = compute_scoped_epoch_from_store(store, "tenant-alpha", [r1])

                # Mutate UNRELATED record r2 -> scoped epoch for [r1] MUST stay bit-identical!
                store.supersede(target_id=r2, correction="Policy B: region=eu-west")
                ep_unrelated, ids_unrelated = compute_scoped_epoch_from_store(store, "tenant-alpha", [r1])
                self.assertEqual(ep_unrelated, ep_before)
                self.assertEqual(ids_unrelated, ids_before)

                # Supersede REFERENCED record r1 -> scoped epoch MUST flip immediately!
                store.supersede(target_id=r1, correction="Policy A: max_retries=7")
                ep_after, _ = compute_scoped_epoch_from_store(store, "tenant-alpha", [r1])
                self.assertNotEqual(ep_after, ep_before)
            finally:
                store.close()

    def test_kv_seal_clean_hit_tamper_stale_and_async_race(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dk_kvseal_t2_") as td:
            kp = Ed25519Keypair.generate()
            engine = KvSealEngine(mac_key=b"deadkey-test-secret-32b", mediator_keypair=kp, chunk_size=65536)
            ledger = CommitLedger(Path(td) / "kv_seal_audit.jsonl")
            raw_be = _InMemoryBackend()

            ep1, ids1 = compute_scoped_epoch("tenant-a", [("SF-1", "v1")])
            active_scope = {"ctx": ScopeContext("tenant-a", "qwen3-8b", ep1, ids1)}
            wrapped = KvSealLMCacheBackend(
                raw_be,
                engine,
                scope_resolver=lambda _k: active_scope["ctx"],
                audit_ledger=ledger,
            )

            # 1. Clean admit + verified hit
            buf = bytearray(b"\x5a" * (256 * 1024))
            wrapped.batched_submit_put_task(["chunk-0"], [_DummyMemObj(buf)])
            self.assertTrue(wrapped.contains("chunk-0"))
            hit = wrapped.get_blocking("chunk-0")
            self.assertIsNotNone(hit)
            self.assertEqual(len(hit.byte_array), 256 * 1024)

            # 2. 1-bit silent tamper -> MERKLE_MAC_MISMATCH + fail-closed eviction!
            buf[131072] ^= 0x01
            self.assertIsNone(wrapped.get_blocking("chunk-0"))
            self.assertNotIn("chunk-0", raw_be.store)
            self.assertEqual(wrapped.stats["rejected_tamper"], 1)

            # 3. Stale scoped epoch -> STALE_SCOPED_EPOCH + eviction!
            buf2 = bytearray(b"\xa5" * (128 * 1024))
            wrapped.batched_submit_put_task(["chunk-1"], [_DummyMemObj(buf2)])
            ep2, ids2 = compute_scoped_epoch("tenant-a", [("SF-1", "v2")])
            active_scope["ctx"] = ScopeContext("tenant-a", "qwen3-8b", ep2, ids2)
            self.assertFalse(wrapped.contains("chunk-1"))
            self.assertNotIn("chunk-1", raw_be.store)

            # 4. Async Issue #5375 buffer-reclaim / generation-shift race -> GENERATION_RACE!
            buf3 = bytearray(b"\x3c" * (128 * 1024))
            wrapped.batched_submit_put_task(["chunk-2"], [_DummyMemObj(buf3)])

            async def _simulate_midflight_reclaim() -> None:
                wrapped.remove("chunk-2")
                raw_be.store["chunk-2"] = _DummyMemObj(bytearray(b"\x99" * (128 * 1024)))

            raw_be.async_hook = _simulate_midflight_reclaim
            res_async = asyncio.run(wrapped.batched_get_non_blocking("lookup-1", ["chunk-2"]))
            self.assertEqual(res_async, [])
            self.assertGreaterEqual(wrapped.stats["rejected_generation_race"], 1)

            # 5. Ledger cryptographically valid
            audit = ledger.verify()
            self.assertTrue(audit.ok)
            self.assertGreaterEqual(audit.entries_checked, 3)


if __name__ == "__main__":
    unittest.main()
