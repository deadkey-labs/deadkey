# Changelog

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
