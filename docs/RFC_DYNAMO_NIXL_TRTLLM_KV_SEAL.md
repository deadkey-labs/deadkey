# RFC: Zero-Fork Consumer Pre-Use Admission Hook for NVIDIA Dynamo (`NIXL` / `KVBM`) & TensorRT-LLM (`KvCacheConnector`)

> **Author:** Deadkey LLC (`https://deadkey.dev`, Apache-2.0 `deadkey==2.5.0`)  
> **Target Reviewers:** NVIDIA Dynamo / NIXL / TensorRT-LLM Maintainers & Disaggregated Inference Operators  
> **One-Sentence Goal:** Define the minimal, zero-fork consumer-side lifecycle hook where cryptographic KV eligibility (`layout`, `model_revision`, `tenant_salt`, `revocation_epoch`) is enforced **before** a disaggregated decode worker promotes incoming KV blocks into attention — **without forcing CPU staging on GPU-direct NIXL transfers**.

---

## 1. The Operational Problem
Disaggregated Prefill/Decode (`P/D`) serving and multi-tier KV offloading (`GPU HBM <-> CPU RAM <-> NVMe/GDS <-> Object Store`) deliver `10×–30×` TTFT wins, but introduce four production integrity risks documented in real deployments and historical regression classes:
1. **Layout & Revision Disagreement (`A2`/`A3`):** Packed GQA / quantization / RoPE / online weight or LoRA revision drift between prefill producer and decode consumer (e.g., historical `LMCache #4463`, `Dynamo #14416`, `SGLang #26792`).
2. **Cross-Tenant Bleed on Abort/Handoff Races (`A4`):** Error-handling races during disaggregated handoff exposing stale or unpopulated KV pages across tenants.
3. **Deleted-Fact Resurrection (`A5`):** Validly signed offloaded KV snapshots retaining the influence of a fact deleted or superseded in upstream memory/RAG after prefill.
4. **All-or-Nothing Cache Flushing:** Without scoped revocation, operators either disable shared KV (sacrificing `20–30%` TTFT margin) or trigger fleet-wide blanket flushes on any policy/memory update.

---

## 2. Proposed Zero-Fork Integration Architecture (Two Control Planes, Zero Data-Path Copy)

Deadkey **does not** propose forking `vLLM`, `SGLang`, `TensorRT-LLM`, or `NVIDIA Dynamo`. Instead, it attaches to two standardized connector surfaces that already exist:

### Path A — Control-Plane Eligibility Gate (GPU-Direct `NIXL` Safe, `<1 ms` CPU)
For **live disaggregated `P -> D` transfers over NIXL (NVLink / GPUDirect RDMA / EFA)**:
- **Never stage GPU-direct KV payloads through host CPU.**
- Attach a lightweight **DSSE Manifest / 64-byte `DK-v2` Admission Metadata Token** to the NIXL transfer descriptor / Dynamo `KVBM` block metadata.
- On the **decode consumer**, evaluate **pre-promotion eligibility** inside the standardized connector lifecycle (`TensorRT-LLM KvCacheConnector` pre-forward lookup or `DynamoKVBMConnectorWorker` pre-promotion gate):
  1. Recompute `expected_compat_digest` locally on the consumer (`model_sha256`, `quant`, `kv_layout`, `rope_config`, `flash_attn`, `adapter_sha256`, `tenant_cache_salt`).
  2. Verify DSSE signature (`Ed25519`, `~0.03 ms` in Rust `_deadkey_core`) and check tracked `contributing_facts` against the local bounded-staleness revocation table (`<0.6 ms`).
  3. **Promote** block handle to attention ONLY on `REUSE_OK`; on any `REJECT_*`, abort promotion before attention reads the page and trigger cold recompute.

### Path B — Offloaded Storage Tier Integrity (`LMCacheMPConnector` / POSIX / NVMe / Object Store)
For **persisted offloaded KV slabs** (already leaving GPU HBM to CPU/NVMe/object storage):
- Wrap `LMCache` `StorageBackendInterface` (`deadkey.kv_seal.KvSealLMCacheBackend`) + chunked `64 KiB` AEAD / parallel Merkle (`deadkey.revocation_dkkv`).
- Measured on live `vLLM 0.34.0` + `LMCache 0.5.7.post1` (`16 MiB` disk shard): `99.3%` warm TTFT savings preserved (`50.45 ms` guarded vs `1,279.80 ms` cold), `0%` unrelated memory thrash, `0.557 ms` deleted-fact resurrection block.

---

## 3. The ONE Engineering Question for Dynamo / TensorRT-LLM Maintainers
> **In current `NVIDIA Dynamo` (`KVBM` / `NIXL Connect`) and `TensorRT-LLM v1.2+` (`KvCacheConnector`), what is the exact canonical consumer-side callback where an external admission plugin can inspect `(block_metadata, compat_contract, revocation_epoch)` and atomically veto block promotion to the decode scheduler *before* first attention read — without introducing a host-memory copy on the NIXL RDMA data path?**

Specifically, we want to confirm before writing the upstream PR:
1. Does `DynamoKVBMConnectorWorker` / `NIXL` descriptor registration expose an opaque `64–256 B` metadata field propagated end-to-end from prefill to decode?
2. On a consumer veto (`REJECT_REVOKED_DEPENDENCY` / `LAYOUT_MISMATCH`), is returning a cache-miss from `KvCacheConnector` sufficient to guarantee zero decode exposure and clean fallback to prefill, or is an explicit block-release / radix-evict call required?

---

## 4. Planned Reproducible 4-Control Validation (2 Physical Hosts, Confirmed RDMA)
Once the canonical hook is confirmed, Deadkey will publish a clean-machine reproducible benchmark across **4 controls** (`Cold`, `Native Warm`, `Coarse Tenant/Model Epoch`, `Deadkey Selective Admission`) on 2 physical H100/B200 hosts with verified RDMA/EFA transport (aborting on silent TCP fallback):
- **Safety Gate:** `0` invalid admissions across `A1–A5` + rolling restart + revocation burst.
- **Latency & Goodput Gate:** Retained warm benefit $R \ge 95\%$ at `p95` TTFT and $\le 3\%$ SLO-compliant goodput loss, reporting manifest rejection latency and full-payload verification latency separately.
- **Open Artifacts:** Apache-2.0 conformance vectors, raw traces, and standalone `OpenSSL 3.5+` receipt verifier at `https://github.com/deadkey-labs/deadkey`.
