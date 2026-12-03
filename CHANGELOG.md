# Changelog

## 2.5.0 (2026-12-02) — Single-Source Rust 4-Language Spine, Revocation-Aware `.dkkv`, Tier-1 `DKSLOT:` Fast-Weight Banks & StrongBox `ES256` DSSE
- **Added `deadkey.revocation_dkkv` (`KvCompatContract`, `FactDependency`, `create_revocation_aware_dkkv`, `verify_and_restore_dkkv`):**
  - Dependency-bound, per-64 KiB AEAD + parallel Merkle `.dkkv` KV snapshot verification that prevents **deleted-fact resurrection** even on validly signed KV caches (`0%` false invalidation on unrelated fact churn, `0.557 ms` fast `REJECT_REVOKED_DEPENDENCY` when any contributing fact is unlearned or superseded).
- **Added `deadkey.dkslot_fwb` (`DkSlotFastWeightBank`, `ShardedDkSlotBank`, `SurpriseVerdict`, optional `deadkey[fwb]`):**
  - Canonical `DKSLOT:{subject}|{predicate}` fast-weight banks solving frozen-LLM hidden-state cone anisotropy (`100%` clean & noisy `σ=0.05` recall at exact `4.00 MiB`, `0` training, `0 MiB` GPU VRAM), exact `fp64` Schur-complement unlearning (`1.305e-15` rel Frobenius error), `16 × 4 MiB` BLAKE2s-sharded scaling (`N=4,096` slots, `0.21 ms` `O(1)` lookup, `1.245e-15` unlearning), and canonical entity alias pre-resolver.
- **Added `deadkey.strongbox_dsse` (`verify_ecdsa_p256_sha256`, `verify_dsse_dual`):**
  - Zero-dependency pure-Python NIST P-256 (`ES256`) + `Ed25519` dual-quorum DSSE 1.0 PAE verifier supporting both ASN.1 DER (`SHA256withECDSA` from Android Keystore / StrongBox) and IEEE P1363 signatures, cross-verified against `OpenSSL 3.5.7`.
- **Single-Source Rust Core Across 4 Languages (`rust/deadkey-cabi` + `rust/deadkey-uniffi`):**
  - Added `rust/deadkey-cabi` (`deadkey_cabi.dll` + C ABI header) and `rust/deadkey-uniffi` (`UniFFI 0.33.0`, 16 KiB-page-aligned Android `arm64-v8a` bindings + bare-metal `probe_mobile_silicon` benchmark), verified `64/64 B` bit-exact across `Python == Rust == C ABI == Kotlin` (`data/dk_v2_golden_vectors.json`).
- **Expanded Industrial Proof Bundle (`data/` & `docs/TECHNICAL_REPORT_2026-12-02_BREAKTHROUGHS.md`):**
  - Added `smartgrid_mcp_chaos_fuzzer_v1.json` (`10,000/10,000 PASS`, `p50=0.0604 ms`), `inward_audit_dkslot_scaling_v1.json`, `dk_fwb_v2_correlated_key_hill_climb_v1.json`, `associative_brain_c1_c3_hardening_v1.json`, `shared_5090_3cartridge_mixed_trace_v1.json`, and `lux_v2_live_diffusion_turntable_dsse_v1.json`.

## 2.4.0 (2026-12-02) — DSSE `in-toto` v1 Envelopes, Pre-Execution MCP TOFU Latch & `kv-seal/v1.1` Restore Eligibility
- **Added `deadkey.dsse_envelope` (`sign_dsse`, `verify_dsse`, `create_git_commit_receipt`, `verify_git_commit_receipt`):**
  - Standard **DSSE 1.0 PAE + `in-toto` v1** Ed25519 envelopes verifiable offline with zero Deadkey dependencies — independently verified on a second Linux machine using raw **`OpenSSL 3.5.5`** (`openssl pkeyutl -verify -pubin -rawin`, rejecting `payloadType` tamper, 1-byte payload tamper, and untrusted keys; `data/v240_killshot_step1_fuzzer_interop_v1.json`).
  - Real Git bare-remote `pre-receive` enforcement: accepts Tree A (`6e2d0d78...`) with matching DSSE receipt and refuses sneaky Tree B (`2607ec80...`) with `TREE_OID_MISMATCH`.
- **Added `deadkey.mcp_latch` (`McpToolLatch`, `LatchPolicy`, `ToolSchemaPinStore`, `compute_tool_schema_hash`):**
  - Pre-execution Trust-On-First-Use (TOFU) tool-schema pinning, secret/exfil argument blocking (`.env`, private keys, raw token leaks), and stale bi-temporal memory epoch gating with signed receipts (`2,500/2,500` chaos mutations blocked, `0` FN / `0` FP, p50 `0.0373 ms`).
  - *Explicit scope:* schema-pinning + TOFU + secret-arg guard, NOT an OS/syscall capability sandbox.
- **Upgraded `deadkey.kv_seal` to `kv-seal/v1.1` (`compute_layout_signature`, `keyed_blake2s_merkle_tree`, `verify_merkle_partial_leaves`, `model_revision`, `steering_vector_sha256`):**
  - Consumer-derived restore eligibility blocking **`6/6` consumer-side KV attacks** (`A1` bitflip, `A2` packed GQA layout disagreement `LMCache #4463 / Dynamo #14416`, `A3` post-weight-update zombie hit `SGLang #26792`, `A4` LoRA/steering drift, `A5` arch-twin aliasing, `A6` cross-epoch replay) on real `lmcache 0.5.7.post1` (`data/stage1_doom_real_lmcache_v11_v2.json`).
  - **Live `vLLM 0.34.0` + `LMCache 0.5.7.post1` 4-Policy TTFT & Restore Trace (`data/v240_step2_live_vllm_4policy_ttft_v1.json`, `Qwen/Qwen3-8B-AWQ`, `VLLM_SERVER_DEV_MODE=1`):** `16 MiB` disk shard verify overhead `8.11 ms` pure-Python (`0.63%` of `1,279.80 ms` cold TTFT; `50.45 ms` effective warm TTFT = **`99.3%` of warm TTFT savings kept**); live two-arm restore trace rejected `#4463` layout mismatch (`LAYOUT_MISMATCH`) and `#26792` weight revision (`MODEL_REVISION_MISMATCH`), firing live `POST /reset_prefix_cache HTTP 200` and bit-matching cold recompute.
  - **Honest `A7` Producer-Bug Disclosure:** Single unchecked restores have `0%` cryptographic guarantee against an honest same-manifest producer bug; persistent `A7` bugs are bounded statistically across `B` **faulty restores** ($1 - (1 - p)^B$: at `p=1%`, `99.9%` detection requires `B=688` faulty restores; at `p=1/256`, `B=1,765`).
- **Hardened `deadkey.mcp_server`:** Enforced UTF-8 stdio streams on Windows (`PYTHONUTF8=0` safe).
- **Testing & Fuzzing:** `56/56` `unittest` cases pass in both Rust `_deadkey_core` and `DEADKEY_PURE_PYTHON=1`; `10,000`-trial chaos fuzzer (`7,500` random mutations + `2,500` clean controls) hit `100.0%` detection (`0` FN, `0` FP).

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
