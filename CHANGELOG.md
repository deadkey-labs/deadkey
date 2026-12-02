# Changelog

## 2.3.1 (2026-12-01) — `kv-seal/v1` Scoped-Epoch LMCache Plugin, 3-Arch `LongMemEval-V2`, 4-Bit KV Study & CI Decouple
- **Added `deadkey.kv_seal` (`KvSealEngine`, `KvSealLMCacheBackend`, `compute_scoped_epoch_from_store`):**
  - Drop-in `LMCache` `StorageBackendInterface` wrapper binding KV shards to **scoped bi-temporal memory epochs** (strictly the `(tenant_id, memory_ids)` subset read into the prompt — `0%` false invalidation on unrelated memory writes), keyed BLAKE2s-128 parallel Merkle MAC (`2.96 GiB/s` on 16 MiB shards), RFC 8032 Ed25519 mediator signatures, and admission + async load-completion generation fences (`LMCache` Issue `#5375` class torn-write / buffer-reclaim races).
  - Bundled 4-arm poisoned/stale shard receipt (`data/stage2_kv_seal_v1_lmcache_bench.json`): `5/5` attack classes caught vs `AES-256-GCM 3/5`, `CRC32 1/5`, `STOCK 0/5` on real `lmcache 0.5.7.post1` + Linux Rust `_deadkey_core`.
- **Multi-Arch Empirical Receipts & 300-DPI Charts (`assets/deadkey_chart_7..10_*.png`):**
  - 3-Architecture `LongMemEval-V2 test_sealed` (`N=399` paired trials across Gemma-4-31B, Qwen3.8-27B-NVFP4, Nemotron-74B-A9B): `36.3% → 46.9%` (`+10.5 pp`, `79W/37L`, aggregate `p=0.000120`; `data/sprint4_lmev2_test_sealed_multiarch_v1.json`).
  - 5-Architecture Sealed CB3 v3.2 rescue (`240/240 = 100.0%, 0 fc, 0 fr`), 4-Bit Quant & `Q4_0` KV drift study (`N=180`), Multi-Arch Agent Efficiency + 9950X3D affinity (`data/sprint2_agent_efficiency_affinity_v1.json`), live `vLLM` `/reset_prefix_cache` parity (`data/phase3b_live_vllm_dkkv_guard_v1.json`), and Rust Ed25519 batch benchmark (`589,970.5 sigs/s`, `1,177.6×`).
- **CI Reliability Fix:** Decoupled Apple Silicon builds into dedicated `.github/workflows/macos.yml` so `ci.yml` & `wheels.yml` Linux+Windows matrix stays green without hosted macOS queue starvation.

## 2.3.0 (2026-12-01) — Ed25519 Signed Commit Ledger, Rust `_deadkey_core v0.2.0` & Dynamo/vLLM/SGLang Guard
- Added zero-dependency RFC 8032 Ed25519 + SHA-256 hash-chained `CommitLedger`, detached offline `.dkreceipt.json`, and `deadkey-audit` CLI (`deadkey/commit_ledger.py`) with transparent Rust `ed25519-dalek` v2 + `rayon` acceleration (`_deadkey_core v0.2.0`).
- Added `DynamoVllmKvGuard` (`deadkey/vllm_sglang_kv.py`, `deadkey-kv-guard`) with live `POST /flush_cache` (SGLang) and `POST /reset_prefix_cache` (vLLM/Dynamo) eviction.

## 2.2.0 (2026-11-30) — Open-World Sub-Symbolic Verifier, Dynamic Steering & TTL Leases
- Added `deadkey/subsymbolic_verifier.py` (`ABSTAIN_OOD` open-world silence), `deadkey/dynamic_steering.py`, and `deadkey/lab_leases.py`.

## 2.0.0 (2026-11-29) — Sealed KV & Receipt-Bound Inference
- **Added `deadkey.sealed_kv` + `deadkey-kv` CLI:** Tamper-evident, memory-epoch-bound `.dkkv` Merkle sidecars (`192 + 16*N` bytes) for stock `llama.cpp` `--slot-save-path` (`qsgg`) KV slot files.
  - Supports optional shared-key BLAKE2s-128 MAC (`secret_key >= 16` bytes, constant-time `hmac.compare_digest`), bi-temporal `MemoryStore` epoch invalidation (`memory_epoch_fingerprint`, `--store-db` / `--memory-epoch-hex`), `cvec_scale` & `model_fp` binding, and `max_age_s` seal freshness bounds.
  - Safe default `restore_sealed_slot(..., lazy_overlap=False)` hash-checks every chunk before VRAM restore; opt-in `lazy_overlap=True` (`--overlap`) provides post-restore recovery with fail-closed completion checks and automatic `POST /slots/{id}?action=erase` on tamper.
- **Added `[Experimental] deadkey.epistemic_quorum`:** Correlation-discounted Subjective Logic fusion (`averaging_fuse`, `correlated_fuse`), thread-safe per-peer monotonic replay deduplication (`QuorumSession`), and authenticated persistent off-box witness ledger (`QuorumWitnessLedger`).
- **Added `examples/sealed_kv_demo.py`** and expanded unit tests (`tests/test_sealed_kv_and_quorum.py`).

## 1.3.0 (2026-11-29)
- Added 64-byte `DK-v2` cache-line binary IR (`deadkey/epistemic_ir_v2.py`), `ProvenanceLattice`, `ConformalEpistemicCalibrator`, `uncertainty_to_cvec_scale`, `deadkey-compile`, 4,096-bit bitwise HDC (`deadkey/hdc_index.py`), 11-tool MCP server, and wheel-bundled NeMo Relay assets.

## 1.2.0 (2026-11-29)
- Added Schema v2 typed bi-temporal `entity_claims`, Turn-0 `recall_hybrid`, live gRPC-verified `deadkey-relay-worker`, and headless package cleanup.

## 1.1.0 (2026-11-28)
- Added NVIDIA NIM / TensorRT-LLM `deadkey-proxy` presets with loopback API-key guard and 28-byte `DK` wire headers.

## 1.0.1 (2026-11-28)
- Hardened Tier-1 `EpistemicCommitGate` against forged `[VERIFIED RECEIPT ...]` outputs, multiline newline-bleed false positives, and contrast/refutation false positives.

## 1.0.0 (2026-11-28)
- Added non-Boolean Subjective Logic `(b, d, u, a)` opinions, Cumulative Fusion, temporal decay, 28-byte binary wire frames, 7-tool MCP server, and `deadkey-init`.
