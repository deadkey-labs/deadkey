//! Deadkey Core (`deadkey-core`) — Silicon-Native Epistemic Kernel.
//!
//! Bit-exact Rust implementation of:
//! - Frozen 64-byte `DK-v2` cache-line binary wire (`native/dk_frame_v2.h`, `deadkey/epistemic_ir_v2.py`)
//! - Subjective Logic Cumulative Fusion, Correlation-Discounted Quorum Fusion (`rho`), and Temporal Decay
//! - 4,096-bit (512-byte) Hyperdimensional Hamming Top-K with runtime AVX-512 `VPOPCNTDQ` + Crosstalk-as-Uncertainty
//! - `DK-KV v1` 192-byte Sealed KV sidecar (`native/dk_kv.h`, `deadkey/sealed_kv.py`) with `rayon` multi-threaded
//!   BLAKE2s-128 Merkle sealing, Tier A lazy spot-verification, and Tier B full audit.

pub mod ed25519_ledger;
pub mod frame;
pub mod hdc;
pub mod kv;

pub use ed25519_ledger::{
    ed25519_public_key, ed25519_sign, ed25519_verify, ed25519_verify_batch, ED25519_PUBKEY_BYTES,
    ED25519_SEED_BYTES, ED25519_SIG_BYTES,
};

pub use frame::{
    blake2s_128, blake2s_128_keyed, correlated_fuse_frames_v2, fuse_batch_v2, fuse_frames_v2,
    merkle_root, slot_fingerprint, temporal_decay_opinion, uncertainty_to_cvec_scale,
    DKFrameV2, EpistemicOpinion, DK_FRAME_V2_SIZE, DK_V2_MAGIC, FLAG_CONFLICT, FLAG_CONFORMAL_OK,
    FLAG_DECAYED, FLAG_HAS_RECEIPT, FLAG_MERKLE_LOCKED, FLAG_QUORUM, FLAG_STEER_ACTIVE,
};
pub use hdc::{
    hdc_sim_4096, hdc_topk_4096, hdc_topk_with_crosstalk_4096, native_simd_caps, HDC_BYTES,
};
pub use kv::{
    read_kv_header, seal_kv_file, verify_kv_full, verify_kv_lazy, DKKVHeader, DKKVResult,
    DKKV_DEFAULT_CHUNK_SIZE, DKKV_ERR_BAD_MAGIC, DKKV_ERR_CHUNK_TAMPER, DKKV_ERR_CVEC_MISMATCH,
    DKKV_ERR_EPOCH_STALE, DKKV_ERR_HEADER_FP, DKKV_ERR_HEADER_MAC, DKKV_ERR_INVALID_ARG,
    DKKV_ERR_IO_KV, DKKV_ERR_IO_SIDECAR, DKKV_ERR_MERKLE_ROOT, DKKV_ERR_MODEL_MISMATCH,
    DKKV_ERR_SIZE_MISMATCH, DKKV_ERR_STALE_SEAL, DKKV_ERR_TRUNCATED, DKKV_HEADER_BYTES, DKKV_OK,
};
