# Deadkey Threat Model, Consumer Contract & Audit Evidence Guide (`v2.5.0`)

> **Scope:** Formal security architecture, attacker model, pre-use consumer admission contract, explicit non-claims, and compliance control mapping for **Deadkey KV-Seal** (`kv-seal/v1.1` + `revocation_dkkv`) and **Deadkey Latch** (`mcp_latch` + `dsse_envelope`).
> **Verification Principle:** Every security claim below states *what is cryptographically enforced*, *what is bounded statistically*, and *what is explicitly out of scope*.

---

## 1. System Overview & Trust Boundaries

Deadkey verifies state crossing a trust boundary **before** an inference engine promotes cached KV tensors into decode or an agent runtime executes a tool call:

```text
[ Untrusted / Shared Storage or Disaggregated Prefill Transport ]
        │  (LMCache / POSIX / Object Store / NIXL RDMA / External MCP Server)
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  DEADKEY PRE-USE ADMISSION GATE (Consumer-Side, Fail-Closed)            │
│  1. Consumer-Derived Identity: model_sha, quant, kv_layout, rope,       │
│     flash_attn, adapter_sha, steering_sha, tenant cache_salt            │
│  2. Scoped Dependency & Epoch Check: tracked facts unrevoked/current    │
│  3. Cryptographic Integrity: DSSE 1.0 PAE (Ed25519 / StrongBox ES256)   │
│     + per-64 KiB AEAD (AES-256-GCM / BLAKE2s-EtM) + Merkle root         │
└─────────────────────────────────────────────────────────────────────────┘
        │  ACCEPT (receipt emitted)  │  REJECT (reason code + cold recompute / abort)
        ▼                            ▼
[ Decode Worker / Tool Executor ]   [ Evict / Reset Prefix Cache + Signed Audit Log ]
```

### Trust Assumptions
- **Trusted:** The consumer inference process (decode worker) executing the admission check, the key management root (KMS/HSM/Vault or pinned StrongBox public key) used to validate DSSE signatures, and the authoritative revocation state / bi-temporal ledger.
- **Untrusted:** Shared L2/L3 KV storage (disk, NVMe, Redis, object store), network transit across disaggregated prefill-decode links, external MCP servers and tool-schema registries, and untrusted user/document data planes entering prompts.

---

## 2. Attacker Model & Failure Classes

| Class | Threat / Failure Mode | Real-World Precedent / Regression Class | Deadkey Control | Verdict Code on Failure |
|---|---|---|---|---|
| **A1** | Storage / transit payload corruption (1-bit flip, truncated slab, torn write) | Silent bitrot / async write races (`LMCache #5375` class) | Per-64 KiB chunk AEAD + keyed BLAKE2s/BLAKE3 Merkle tree + generation fence | `CHUNK_INTEGRITY_MISMATCH` / `RACE_GENERATION_MISMATCH` |
| **A2** | Packed/fused tensor layout disagreement between producer and consumer | Historical `LMCache #4463` / `Dynamo #14416` GQA layout mismatch regressions | **Consumer-derived** `compute_layout_signature()` (`kv_layout`, `quant`, `rope_config`, `flash_attn`, `state_format_version`) — never trusts producer-only string | `LAYOUT_MISMATCH` / `COMPAT_MISMATCH` |
| **A3** | Post-weight-update / LoRA swap zombie KV hit | Historical `SGLang #26792` (closed) persistent page surviving online weight update | Consumer binds `model_sha256` / `model_revision` + `adapter_sha256` + `steering_vector_sha256` | `MODEL_REVISION_MISMATCH` / `STEERING_MISMATCH` |
| **A4** | Cross-tenant KV cache leakage / prefix-probing bleed | 2026 disaggregated P/D cross-tenant bleed disclosures; timing probes (*PROMPTPEEK*/*InputSnatch*) | 256-bit HMAC-derived per-tenant `cache_salt` + tenant-bound AAD (`snapshot_id\|epoch\|chunk_idx\|len`) | `TENANT_SALT_MISMATCH` / `AEAD_AUTH_FAILED` |
| **A5** | Stale memory replay & **deleted-fact resurrection** | Validly signed KV prefix retains influence of a deleted/superseded fact after memory unlearning | Scoped bi-temporal epochs + `revocation_dkkv` DSSE Dependency Manifest (`FactDependency[]`) checked against live `ShardedDkSlotBank` / `MemoryStore` (`0%` thrash on unrelated edits) | `STALE_SCOPED_EPOCH` / `REJECT_REVOKED_DEPENDENCY` / `REJECT_STALE_DEPENDENCY` |
| **A6** | MCP tool-schema rug-pull, secret argument exfiltration, data-plane receipt spoofing | Malicious/drifted MCP server altering descriptions or stealing `.env`/tokens; indirect prompt injection | `McpToolLatch` TOFU SHA-256 schema pin + secret-arg guard + `DataPlaneGuard` per-turn nonce tag sanitization (`0` failures across `10,000` declared adversarial cases) | `SCHEMA_DRIFT_BLOCKED` / `SECRET_ARG_BLOCKED` |
| **A7** | **Honest same-manifest producer computation bug** (buggy kernel signs wrong KV tensors with valid key & valid schema) | Silent GPU kernel miscomputation on trusted prefill node | **Cryptographically undetectable on a single unchecked restore.** Bounded statistically via randomized cold-recompute audit sampling at rate $p$ | `A7_AUDIT_DIVERGENCE` (statistical bound) |

---

## 3. Enforceable Pre-Use Consumer Contract

1. **Consumer-Derived Eligibility:** The decode consumer MUST compute `expected_compat` locally from its own loaded model weights, quantization format, RoPE/attention flags, and active LoRA/steering state. It MUST NOT accept compatibility fields asserted solely inside an unsigned header.
2. **Pre-Promotion Boundary:** Verification MUST complete **before** KV block pointers become visible to attention kernels. On any `REJECT_*` verdict, the consumer MUST refuse promotion, trigger engine cache eviction (`POST /reset_prefix_cache` on vLLM, `POST /flush_cache` on SGLang, or `POST /slots/{id}?action=erase` on `llama.cpp`), and fall back to cold recompute.
3. **Separation of Manifest vs. Payload Cost:**
   - **Manifest & Revocation Gate (`O(deps)`):** Verifies DSSE signature, compatibility digest, and tracked fact dependencies in `<1 ms` CPU. Revoked or mismatched snapshots are rejected **before reading bulk tensor slabs**.
   - **Payload Authentication (`O(size)`):** Authenticates chunked `64 KiB` / `4 MiB` AEAD + Merkle leaves. On multi-hundred-MiB slabs, operators MUST measure full-payload acceptance latency separately from manifest rejection latency (see Section 5).
4. **Revocation Burst Protection:** A mass revocation event (e.g., revoking `1,000–10,000` facts simultaneously) can induce a cold-recompute queue storm. Production deployments MUST pair Deadkey admission with a bounded recompute concurrency semaphore and circuit breaker (configurable `max_concurrent_cold_recomputes`) so safe rejection never cascades into a fleet-wide latency outage.
5. **Fail-Closed Partition Behavior:** If the revocation authority or KMS keyset is unreachable beyond the configured staleness window (`max_staleness_ms`), the consumer MUST default to `REJECT_AUTHORITY_UNAVAILABLE` (safe cold recompute) rather than silently admitting unverified cached state.

---

## 4. Explicit Non-Claims & Honest Boundaries

Security reviewers and auditors should rely ONLY on the guarantees explicitly stated above. Deadkey **does NOT** claim:
- **Not a Hardware TEE:** Software-signed `.dkkv` and `kv-seal` protect integrity, provenance, and revocation eligibility across untrusted storage/transit; they do not replace NVIDIA Confidential Computing (H100/Blackwell CC + Intel TDX / AMD SEV-SNP) against a root-compromised host reading live HBM. *(Deadkey composes cleanly WITH Confidential Computing to authenticate state leaving/entering a TEE.)*
- **Not Physical Storage Erasure:** `REJECT_REVOKED_DEPENDENCY` provably prevents *future reuse* of a KV snapshot whose tracked contributing facts were deleted or superseded. Physical erasure of backing NVMe/object storage blocks requires asynchronous garbage collection or cryptographic key destruction (crypto-shredding the per-snapshot AEAD key).
- **Tracked Dependencies Only:** Revocation-aware `.dkkv` can only reject snapshots for dependencies recorded in the producer's `contributing_facts` manifest. An omitted dependency is not magically inferred from raw attention tensors.
- **Not an OS/Syscall Sandbox:** `deadkey.mcp_latch` enforces pre-execution tool-schema pinning, argument policy, secret-leak prevention, and signed DSSE receipts. It does not replace container/seccomp/OS-level process isolation for untrusted tool binaries.
- **Honest `A7` Sampling Math:** Against an honest producer kernel bug producing corrupted KV under a valid signature with per-restore fault probability $p$, a single unchecked restore has `0%` cryptographic detection. Detecting persistent `A7` faults across $B$ **faulty restores** via cold-recompute auditing satisfies $P(\text{detect}) = 1 - (1 - p)^B$:
  - At `p = 1.0%` audit sampling: `99.9%` detection requires `B = 688` faulty restores.
  - At `p = 1/256` (`0.39%`): `99.9%` detection requires `B = 1,765` faulty restores.
- **Benchmark Scope:** Reported `0` failures across `10,000` MCP chaos trials and `240/240` verifier rescues reflect declared in-distribution adversarial test suites, not a mathematical proof against unknown adaptive zero-day attacks.
- **Historical Upstream Bugs:** References to `LMCache #4463`, `Dynamo #14416`, and `SGLang #26792` document real failure classes that motivated consumer-derived contracts; they do not assert that current upstream releases remain unpatched.

---

## 5. Standard 4-Control Qualification Protocol

To prevent cherry-picked benchmarks, Deadkey evaluates every deployment against **four matched controls** on identical traces:
1. **`1_COLD_RECOMPUTE`:** Full prefill, zero cache reuse (safety upper bound, latency floor).
2. **`2_NATIVE_WARM_REUSE`:** Unchecked upstream cache reuse (latency upper bound, vulnerable to `A1–A5`).
3. **`3_COARSE_TENANT_EPOCH`:** Cheap native coarse invalidation (bump tenant/model/deployment epoch on any write — safe against staleness, but suffers unnecessary blanket flushes / recompute thrash on unrelated edits).
4. **`4_DEADKEY_SELECTIVE_ADMISSION`:** Consumer-derived compatibility + scoped dependency revocation + chunked integrity.

**Retained Warm Benefit Metric:**
$$R = \frac{T_{\text{cold}} - T_{\text{guarded}}}{T_{\text{cold}} - T_{\text{native\_warm}}}$$

**Default Acceptance Bar (Operator-Configurable):**
- `0` invalid admissions across all declared `A1–A6` tests.
- $R \ge 95\%$ retained `p95` warm TTFT benefit (reporting all three absolute latencies `T_cold`, `T_native_warm`, `T_guarded`).
- $\le 3\%$ loss in SLO-compliant goodput under target concurrency and revocation bursts.

---

## 6. Compliance Control Mapping (Audit Evidence)

Every Deadkey admission decision, revocation, and MCP tool execution emits a **DSSE 1.0 PAE + `in-toto` Statement v1** JSON receipt verifiable offline with zero Deadkey dependencies using standard **`OpenSSL 3.5+`** (`openssl pkeyutl -verify -pubin -rawin`).

| Framework & Control | Auditor Question | Deadkey Artifact & Evidence |
|---|---|---|
| **SOC 2 Type II (CC6.1 / CC6.6 / CC7.2)** | *"How do you prevent cross-tenant data bleed in shared GPU caches and prove unauthorized tool changes are blocked?"* | Per-tenant HMAC `cache_salt` + AEAD AAD tenant binding + `McpToolLatch` TOFU schema hashes + hash-chained Ed25519 DSSE audit ledger (`deadkey-audit verify`). |
| **ISO/IEC 42001 (A.6.2.8 / A.8.4)** | *"Can you reconstruct the exact model revision, tool schema, and context provenance behind an AI system decision?"* | Offline-verifiable DSSE `in-toto` v1 receipts binding `model_sha256`, `adapter_sha256`, `tool_schema_sha256`, `artifact_sha256`, and `ledger_epoch`. |
| **GDPR Article 17 (Right to Erasure)** | *"When a user fact is deleted, how do you prove warm KV caches cannot resurrect that deleted information?"* | `revocation_dkkv` `REJECT_REVOKED_DEPENDENCY` receipts + signed revocation propagation logs + optional per-snapshot AEAD key destruction (crypto-shredding). |
| **EU AI Act Article 12 (Record-Keeping)** | *"Does the system maintain tamper-evident, automatic event logs traceable over its operational lifetime?"* | Append-only SHA-256 hash-chained RFC 8032 Ed25519 commit ledger + detached `.dkreceipt.json` verifiable offline without vendor lock-in. |
| **Federal Reserve SR 11-7 (Model Risk Management)** | *"How do you verify model version parity and prevent silent drift during upgrades?"* | Consumer-derived `KvCompatContract` (`MODEL_REVISION_MISMATCH` fail-closed) + pinned 4-control upgrade qualification report. |

---

## 7. Independent Offline Verification (Zero Deadkey Required)

Auditors never have to trust Deadkey's code to verify exported receipts:
```bash
# Verify any exported DSSE in-toto v1 receipt offline with standard OpenSSL 3.5+:
openssl pkeyutl -verify -pubin -inkey signer_pub.pem -rawin -in pae_bytes.bin -sigfile sig_raw.bin
```
Reproduce the local verification suite on a clean machine with zero GPU:
```bash
pip install deadkey==2.5.0
python -m bench.reproduce_all --quick
python -m unittest discover -s tests -v
```
