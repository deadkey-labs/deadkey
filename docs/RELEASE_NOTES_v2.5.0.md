# Deadkey `v2.5.0` Release Notes (`2026-12-02`)

> **Release:** `v2.5.0` (Apache-2.0, zero-dependency Python 3.10+ stdlib core + optional `deadkey[fwb]` / `deadkey[native]` Rust core).
> **Includes:** Revocation-Aware `.dkkv` (`deadkey.revocation_dkkv`), Single-Source Rust 4-Language Spine (`PyO3` / `C ABI` / `UniFFI 0.33`), Tier-1 `DKSLOT:` Fast-Weight Banks (`deadkey.dkslot_fwb`), and Android StrongBox `ES256` Dual-Quorum DSSE (`deadkey.strongbox_dsse`).

## Highlights (`[measured]`)
1. **Single-Source Rust Core Across 4 Languages (`Python == Rust == C ABI == Kotlin`):**
   - Added `rust/deadkey-cabi` (`deadkey_cabi.dll` + `deadkey_core.h`) and `rust/deadkey-uniffi` (`UniFFI 0.33.0`, `arm64-v8a` `libdeadkey_uniffi.so`, Kotlin bindings).
   - Verified `64/64 B` bit-exact parity across `5/5` golden `DK-v2` frames + cumulative fusion (`data/dk_v2_golden_vectors.json`, `8/8` Rust tests, `2/2` live Kotlin JVM tests).
2. **Tier-1 `DKSLOT:` -> Tier-2 `DK-FWB` Fast-Weight Banks (`deadkey/dkslot_fwb.py` + Rust `DkSlotBank`):**
   - Solves frozen-LLM hidden-state cone anisotropy (`eff_rank ~ 1-2`) with canonical `DKSLOT:{subject}|{predicate}` keys (`100%` clean & noisy `sigma=0.05` recall at exact `4.00 MiB`, `0` training, `0 MiB` GPU VRAM).
   - Dual-Gram Schur-complement `fp64` exact unlearning (`1.305e-15` relative Frobenius error vs from-scratch rebuild, with `abs(g_ii) < 1e-9` ill-conditioning fallback).
   - `ShardedDkSlotBank` (`16 x 4 MiB` BLAKE2s-routed shards) eliminates the single-bank `N/d >= 0.35` OOD phase transition (`data/inward_audit_dkslot_scaling_v1.json`, `N = 4,096`: `100%` MATCH/CONTRADICTION/OOD, `0.21 ms` `O(1)` CPU lookup, `1.245e-15` unlearning).
3. **Dual-Quorum `Ed25519` + Android StrongBox `ES256 (NIST P-256)` DSSE Verifier (`deadkey/strongbox_dsse.py`):**
   - Zero-dependency pure-Python verifier supporting both ASN.1 DER (`SHA256withECDSA`) and 64-byte IEEE P1363 signatures over canonical DSSE 1.0 PAE, cross-verified against `OpenSSL 3.5.7`.
4. **Expanded Industrial MCP Security Proof (`data/smartgrid_mcp_chaos_fuzzer_v1.json`):**
   - `10,000/10,000 PASS` (`0 FN / 0 FP`, `p50 = 0.0604 ms`, `6,451.6 trials/s`) across 10 SCADA/industrial attack classes (description rug-pulls, hidden param injection, required constraint drops, Unicode homoglyphs, secret exfil, stale epochs, root traversal, DSSE PAE 1-bit tamper).
