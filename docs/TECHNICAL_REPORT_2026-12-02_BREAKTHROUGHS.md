# Deadkey Labs Technical Report — Three Measured Verification & Memory Breakthroughs (`2026-12-02`)

> **Status:** Staged locally for public review (`0` auto-pushes). Every metric below is `[measured]` on local hardware (`RTX 5090 32 GB`, `Ryzen 9 9950X3D`, `OpenSSL 3.5.7`) and bound to immutable SHA-256 receipt bundles in `data/`.
> **Core Principle:** One Sacred Epistemic Spine (`DSSE 1.0 in-toto v1` · `kv-seal/v1.1` · `64 B DK-v2` frames · bi-temporal SQLite) shared by every consumer.

---

## 1. DK-FWB v2 — Curing Correlated-Key Collapse at Zero Extra State Bytes (`4.00 MiB` Exact)

In `DK-FWB v1`, linear delta-rule fast weights outperformed a matched `4.00 MiB` KV baseline on uncorrelated recall (`N=2048`: `99.90%` vs `25.49%`), exact algebraic unlearning (`fp64` residual `1.575e-13`), and zero-head surprise detection (`AUROC=1.0000`), while honestly losing our pre-registered `L1` rank-16 correlated-key loss guard (`45.31%` at `N=64`).

**1-Variable Increment (`v2`):** Fixed Atlas degree-2 polynomial key lifting (`phi_2(k)` projected into the exact same `4.00 MiB` `W` matrix, `0` extra state bytes) tested on RTX 5090 (`3` seeds, `133.28 MiB` peak VRAM, `14.05 s`, `4/4` pre-registered gates `TRUE`; receipt: `data/dk_fwb_v2_correlated_key_hill_climb_v1.json`, `sha256=55a9c1bd2ed4473f...`).

| Regime (`3` seeds, median accuracy) | `v1` Linear Delta (`4.00 MiB`) | `v2` Atlas Deg-2 Poly (`4.00 MiB`, `0` extra B) | `v2` Poly + Diag IA (`4.004 MiB`) | Ridge Ceiling |
|---|---:|---:|---:|---:|
| **`L1` rank-16 `N=64` (clean)** | `45.31%` | **`100.00%` (`+54.69 pp`, `8.16 ms`)** | `98.44%` (`10.33 ms`) | `100.00%` |
| **`L1` rank-16 `N=128` (clean)** | `24.22%` | **`94.53%` (`+70.31 pp`, `15.65 ms`)** | `86.72%` (`19.94 ms`) | `100.00%` |
| **`L1` rank-16 `N=64` (noisy `sigma=0.05`)** | `43.75%` | **`98.44%` (`+54.69 pp`, `7.90 ms`)** | `89.06%` (`10.12 ms`) | `100.00%` |
| **`T1` uncorrelated `N=1024` (regression check)** | `99.90%` (`N=2048`) | **`100.00%`** (`iqr=0.0`) | — | — |

**Preserved Cryptographic & Epistemic Invariants (`[measured]`):**
- **Exact Algebraic Unlearning (`fp64` Sherman–Morrison, `N=128`, rank-16):** relative Frobenius residual **`1.989e-13 <= 1e-12`** (`14.28 ms`), target cosine dropped **`0.9921 -> -0.0510`** without touching retained facts.
- **Zero-Head Free Surprise Detection:** **`AUROC = 1.0000`** (`iqr=0.0`) on both `value_contradiction` and `unknown_key_ood`.

**Explicit Non-Claim:** `DK-FWB v2` cures rank-16 correlated-key interference, NOT multi-hop symbolic composition (`L2`). Multi-hop lineage and exact relational facts remain owned by Tier 1 (`AssociativeBrain` + bi-temporal SQLite).

---

## 2. Live 3-Cartridge Shared-GPU Mixed-Load Trace (`kv-seal/v1.1` + Selective Slot Eviction + OpenSSL 3.5.7)

Consumer Blackwell GPUs (`RTX 5090`) have no hardware MIG or vGPU partitioning. We validate the single-process, multi-slot serving pattern (`llama.cpp b12909-cu135`, `Gemma-4-31B-NVFP4 + Assistant MTP Q8_0`, `-np 3 -c 24576 -fa on`, peak `25,304 MiB` -> `0 MiB` idle) hosting three isolated cartridges (`Voice` Slot 0, `Operator 4,128-tok` Slot 1, `Media Studio` Slot 2) with 256-bit HMAC-derived secret `cache_salt`s and Rust `_deadkey_core` `kv-seal/v1.1` (`5/5` gates `TRUE`; receipt: `data/shared_5090_3cartridge_mixed_trace_v1.json`, `sha256=91628669314fc708...`).

### Phase A — Isolated Absolute TTFTs (`[measured]`, `4 MiB` Rust `kv-seal/v1.1`)

| Cartridge Slot | Prompt Tokens | Cold TTFT | Warm Unchecked TTFT | `kv-seal/v1.1` Verify | Warm Sealed Effective TTFT |
|---|---:|---:|---:|---:|---:|
| **Voice (Slot 0)** | `75` | `122.40 ms` | `68.04 ms` | `2.61 ms` | **`70.65 ms`** |
| **Operator (Slot 1)** | `4,128` | `1,055.02 ms` | `222.61 ms` | `2.56 ms` | **`225.17 ms`** |
| **Media Studio (Slot 2)** | `~400` | `357.75 ms` | `80.97 ms` | `3.12 ms` | **`84.09 ms`** |

### Phase B — Concurrent 3-Way Contention (`Voice x5` colliding with `Operator 4.1K` + `Media Studio`)
- **Voice (`N=5` turns):** **`p50 = 70.46 ms`**, honest worst-case prefill-collision spike **`p95 = 493.57 ms`** (`496.19 ms` sealed, `max_ITL = 121.77 ms`; turns 3–5 settled at `64.23–70.46 ms`).
- **Concurrent Accuracy:** Both `Operator` (`478.60 ms` TTFT) and `Media Studio` (`479.15 ms` TTFT) achieved **`exact_match = True`** against isolated references.

### Phase C — Live Supersession, C3 Cascade & Selective Eviction (`0.0%` Unrelated Thrash)
- Superseding an Operator policy claim (`900 -> 300`, `EC-fc02350bd9 -> EC-6f173f3611`) fired `AssociativeBrain` C3 (`EC-6340b7543c` flagged live) -> `kv-seal/v1.1` returned **`STALE_SCOPED_EPOCH`** -> runtime fired **`POST /slots/1?action=erase HTTP 200`** (`4,135` tokens erased in `11.27 ms`) -> cold recompute returned fresh **`300`** (`729.49 ms`).
- **Zero Unrelated Thrash (`0.0%`):** Voice (`tokens_cached = 66`, `kv_seal_ok = True`) and Media Studio (`tokens_cached = 72`, `kv_seal_ok = True`) stayed warm HITs.
- **Cross-Salt Isolation:** Replaying one cartridge's sealed KV under another's 256-bit secret `cache_salt` failed closed with **`TENANT_MISMATCH`**.
- **Zero-Deadkey Cryptographic Verification:** The run's DSSE `in-toto` v1 envelope verified via Rust `_deadkey_core` (`0.155 ms`) AND raw **`OpenSSL 3.5.7`** (`Signature Verified Successfully`).

**Explicit Non-Claim:** Single-process `cache_salt` isolation prevents cross-tenant prefix confusion and stale-epoch replay; it is NOT a hardware memory boundary against a compromised inference process.

---

## 3. AssociativeBrain v1.1 Real-DB C1/C3 Hardening & LUX v2 Geometry-Locked DSSE Turntable

### 3A. AssociativeBrain v1.1 — Eliminating Real-DB Prose Storms (`0.0 MiB` VRAM)
Replaying `AssociativeBrain v1.0` on live noisy engineering databases revealed two failure modes: coarse prose C1 alerts and duplicate/weak lexical C3 cascades. `v1.1` enforces four deterministic rules: (1) typed-only C1 (`claim_kind='entity_claim'`), (2) self & already-superseded twin-mirror exclusion, (3) `(canonical_group, root_supersession_id)` chain deduplication, and (4) `<=10%` DF rare-anchor IDF gating (`>=3` rare anchors for lexical prose; explicit `causal` lineage always fires). Receipt: `data/associative_brain_c1_c3_hardening_v1.json` (`source_receipt_sha256=9b8d8a14cb2c1425...`, `6/6` gates `TRUE`, `0.0 MiB` VRAM).

| Real SQLite WAL Database | C1 Alerts (`v1.0 -> v1.1`) | C3 Alerts (`v1.0 -> v1.1`) | C3 ID/Mirror Dups | Known Lexical FP | 3-Hop Latency (`p50 / p99`) |
|---|---:|---:|---:|---:|---:|
| **Workspace Engineering DB (`112` recs, `4` real supersessions)** | **`152 -> 0`** | **`17 -> 1`** | `6/7 -> 0/0` | `True -> False` | **`0.515 / 0.924 ms`** |
| **Operator Agent DB (`122` recs, `3` sim probes)** | **`79 -> 0`** | **`10 -> 1`** | `1/1 -> 0/0` | `False -> False` | **`0.473 / 0.782 ms`** |

Adversarial unit controls passed (`legacy C1 4 -> hardened 1`, `legacy C3 8 -> hardened 2` catching both causal & valid lexical targets), preserving synthetic 2-hop recall (`60/60`), typed C1 (`10/10`), and causal C3 (`20/20`).

### 3B. LUX v2 Live Diffusion 3-Angle Turntable + OpenSSL 3.5.7 DSSE Provenance
Demonstrating a non-text consumer riding the exact same epistemic spine, headless Blender 4.5.3 (`768x768`, `832–875 ms`/angle, `0 MiB` VRAM) drove live ComfyUI `cu130` `Qwen-Image-Edit 2511 INT8 4-Step` (`29.85 s` cold, **`7.73 s / 7.70 s` warm**, peak `20,532 MiB`, `POST /free` -> **`0 MiB` idle**) across `0° / 120° / 240°`. Upgrading the 0-VRAM geometric critic to albedo-invariant `85%` foreground-silhouette + `15%` Sobel-edge cosine locked **`3/3` real diffusion angles** (`receipt: data/lux_v2_live_diffusion_turntable_dsse_v1.json`, `source_receipt_sha256=b44550e76c0568f4...`):

- **`Depth-IoU`:** `0.9325` (`0°`), `0.9687` (`120°`), `0.9152` (`240°`) — **mean `0.9388`** (`>= 0.70` bar)
- **Albedo-Invariant `orient_cos2`:** `0.8127` (`0°`), `0.8611` (`120°`), `0.7968` (`240°`) — **mean `0.8235`** (`3/3` mirror-flip self-tests caught)
- **Cross-Angle Continuity:** **mean `0.9845`**
- **Asset Provenance Manifest:** Signed DSSE `in-toto` v1 envelope + embedded 64-byte `DK-v2` frame verified by Rust `_deadkey_core` (`0.134 ms`) AND zero-Deadkey **`OpenSSL 3.5.7`** (`Signature Verified Successfully`).

---

## Reproducibility & Integrity Index

| Artifact (Staged in `data/`) | Source Receipt SHA-256 Prefix | Gates |
|---|---|---|
| `data/dk_fwb_v2_correlated_key_hill_climb_v1.json` | `55a9c1bd2ed4473f` | `4/4 TRUE` |
| `data/shared_5090_3cartridge_mixed_trace_v1.json` | `91628669314fc708` | `5/5 TRUE` |
| `data/associative_brain_c1_c3_hardening_v1.json` | `9b8d8a14cb2c1425` | `6/6 TRUE` |
| `data/lux_v2_live_diffusion_turntable_dsse_v1.json` | `b44550e76c0568f4` | `3/3 locked + OpenSSL OK` |
