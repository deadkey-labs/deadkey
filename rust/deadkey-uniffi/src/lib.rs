//! Deadkey UniFFI (`0.33`) Single-Source Mobile Interop Bridge (Kotlin/Android & Swift).
//!
//! Exposes the frozen 64-byte `DK-v2` Subjective Logic binary wire, deterministic `DKSLOT:`
//! fingerprints, BLAKE2s-128, DSSE 1.0 Pre-Authentication Encoding (PAE) for hardware-backed
//! Android StrongBox / Samsung Knox Vault signing, and strict RFC 8032 Ed25519 verification.

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use deadkey_core::{
    blake2s_128, ed25519_verify, fuse_frames_v2, slot_fingerprint, uncertainty_to_cvec_scale,
    DKFrameV2, EpistemicOpinion, ED25519_PUBKEY_BYTES, ED25519_SIG_BYTES,
};
use serde::{Deserialize, Serialize};

uniffi::setup_scaffolding!();

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum DeadkeyFfiError {
    #[error("Invalid length: {detail}")]
    InvalidLength { detail: String },
    #[error("Invalid DK-v2 frame: {detail}")]
    InvalidFrame { detail: String },
    #[error("Invalid DSSE envelope: {detail}")]
    InvalidDsse { detail: String },
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct DkFrameV2Input {
    pub belief: f32,
    pub disbelief: f32,
    pub uncertainty: f32,
    pub base_rate: f32,
    pub timestamp_ms: u64,
    pub flags: u16,
    pub conformal_tau: f32,
    pub slot_fp: Vec<u8>,
    pub merkle_root: Vec<u8>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct DkFrameV2View {
    pub belief: f32,
    pub disbelief: f32,
    pub uncertainty: f32,
    pub base_rate: f32,
    pub timestamp_ms: u64,
    pub flags: u16,
    pub conformal_tau: f32,
    pub cvec_scale_default: f32,
    pub slot_fp: Vec<u8>,
    pub merkle_root: Vec<u8>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct DsseVerifyView {
    pub ok: bool,
    pub payload_type: String,
    pub payload_utf8: String,
    pub verified_keyid: String,
    pub detail: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct DsseSigWire {
    keyid: String,
    sig: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct DsseEnvWire {
    #[serde(rename = "payloadType")]
    payload_type: String,
    payload: String,
    signatures: Vec<DsseSigWire>,
}

#[uniffi::export]
pub fn dk_v2_abi_version() -> u32 {
    2
}

#[uniffi::export]
pub fn blake2s_128_v2(data: &[u8]) -> Vec<u8> {
    blake2s_128(data).to_vec()
}

#[uniffi::export]
pub fn slot_fingerprint_v2(ns: String, etype: String, ekey: String, pred: String) -> Vec<u8> {
    slot_fingerprint(&ns, &etype, &ekey, &pred).to_vec()
}

#[uniffi::export]
pub fn pack_dk_v2(frame: DkFrameV2Input) -> Result<Vec<u8>, DeadkeyFfiError> {
    if frame.slot_fp.len() != 16 {
        return Err(DeadkeyFfiError::InvalidLength {
            detail: format!("slot_fp must be 16 bytes, got {}", frame.slot_fp.len()),
        });
    }
    if frame.merkle_root.len() != 16 {
        return Err(DeadkeyFfiError::InvalidLength {
            detail: format!(
                "merkle_root must be 16 bytes, got {}",
                frame.merkle_root.len()
            ),
        });
    }
    let mut sfp = [0u8; 16];
    let mut mroot = [0u8; 16];
    sfp.copy_from_slice(&frame.slot_fp);
    mroot.copy_from_slice(&frame.merkle_root);
    let f = DKFrameV2 {
        opinion: EpistemicOpinion::normalized(
            frame.belief,
            frame.disbelief,
            frame.uncertainty,
            frame.base_rate,
        ),
        timestamp_ms: frame.timestamp_ms,
        flags: frame.flags,
        conformal_tau: frame.conformal_tau,
        slot_fp: sfp,
        merkle_root: mroot,
    };
    Ok(f.pack().to_vec())
}

#[uniffi::export]
pub fn unpack_dk_v2(wire64: &[u8]) -> Result<DkFrameV2View, DeadkeyFfiError> {
    let f = DKFrameV2::unpack(wire64).map_err(|e| DeadkeyFfiError::InvalidFrame { detail: e })?;
    Ok(DkFrameV2View {
        belief: f.opinion.belief,
        disbelief: f.opinion.disbelief,
        uncertainty: f.opinion.uncertainty,
        base_rate: f.opinion.base_rate,
        timestamp_ms: f.timestamp_ms,
        flags: f.flags,
        conformal_tau: f.conformal_tau,
        cvec_scale_default: uncertainty_to_cvec_scale(f.opinion.uncertainty, 0.25, 2.4),
        slot_fp: f.slot_fp.to_vec(),
        merkle_root: f.merkle_root.to_vec(),
    })
}

#[uniffi::export]
pub fn fuse_dk_v2(
    left64: &[u8],
    right64: &[u8],
    conflict_threshold: f32,
) -> Result<Vec<u8>, DeadkeyFfiError> {
    let l = DKFrameV2::unpack(left64).map_err(|e| DeadkeyFfiError::InvalidFrame { detail: e })?;
    let r = DKFrameV2::unpack(right64).map_err(|e| DeadkeyFfiError::InvalidFrame { detail: e })?;
    Ok(fuse_frames_v2(&l, &r, conflict_threshold).pack().to_vec())
}

/// Canonical DSSE 1.0 Pre-Authentication Encoding (PAE) per secure-systems-lab/dsse spec:
/// `"DSSEv1" SP LEN(type) SP type SP LEN(body) SP body`
#[uniffi::export]
pub fn prepare_dsse_pae(payload_type: String, payload: &[u8]) -> Vec<u8> {
    let pt = payload_type.as_bytes();
    let prefix = format!("DSSEv1 {} ", pt.len());
    let mid = format!(" {} ", payload.len());
    let mut out = Vec::with_capacity(prefix.len() + pt.len() + mid.len() + payload.len());
    out.extend_from_slice(prefix.as_bytes());
    out.extend_from_slice(pt);
    out.extend_from_slice(mid.as_bytes());
    out.extend_from_slice(payload);
    out
}

/// Assemble a standard DSSE 1.0 JSON envelope from a hardware StrongBox/Knox or Ed25519 signature.
#[uniffi::export]
pub fn assemble_dsse_envelope(
    payload_type: String,
    payload: &[u8],
    keyid: String,
    sig_bytes: &[u8],
) -> Result<String, DeadkeyFfiError> {
    if sig_bytes.is_empty() {
        return Err(DeadkeyFfiError::InvalidDsse {
            detail: "signature bytes cannot be empty".into(),
        });
    }
    let env = DsseEnvWire {
        payload_type,
        payload: B64.encode(payload),
        signatures: vec![DsseSigWire {
            keyid,
            sig: B64.encode(sig_bytes),
        }],
    };
    serde_json::to_string(&env).map_err(|e| DeadkeyFfiError::InvalidDsse {
        detail: e.to_string(),
    })
}

/// Offline strict RFC 8032 Ed25519 verification of a DSSE 1.0 envelope (zero network/DB needed).
#[uniffi::export]
pub fn verify_dsse_ed25519(
    envelope_json: String,
    pubkey_32: &[u8],
) -> Result<DsseVerifyView, DeadkeyFfiError> {
    if pubkey_32.len() != ED25519_PUBKEY_BYTES {
        return Err(DeadkeyFfiError::InvalidLength {
            detail: format!("Ed25519 pubkey must be 32 bytes, got {}", pubkey_32.len()),
        });
    }
    let env: DsseEnvWire =
        serde_json::from_str(&envelope_json).map_err(|e| DeadkeyFfiError::InvalidDsse {
            detail: format!("JSON parse failed: {e}"),
        })?;
    let payload_bytes = B64
        .decode(env.payload.as_bytes())
        .map_err(|e| DeadkeyFfiError::InvalidDsse {
            detail: format!("payload base64 decode failed: {e}"),
        })?;
    let pae = prepare_dsse_pae(env.payload_type.clone(), &payload_bytes);
    for s in &env.signatures {
        let sig_bytes = match B64.decode(s.sig.as_bytes()) {
            Ok(b) => b,
            Err(_) => continue,
        };
        if sig_bytes.len() == ED25519_SIG_BYTES && ed25519_verify(pubkey_32, &pae, &sig_bytes) {
            return Ok(DsseVerifyView {
                ok: true,
                payload_type: env.payload_type,
                payload_utf8: String::from_utf8_lossy(&payload_bytes).to_string(),
                verified_keyid: s.keyid.clone(),
                detail: "Ed25519 DSSE signature verified (strict RFC 8032)".into(),
            });
        }
    }
    Ok(DsseVerifyView {
        ok: false,
        payload_type: env.payload_type,
        payload_utf8: String::new(),
        verified_keyid: String::new(),
        detail: "No valid Ed25519 signature matched trusted pubkey".into(),
    })
}

// =========================================================================
// Bare-Metal Rust Tier-1 `DKSLOT:` -> Tier-2 `DK-FWB` Fast-Weight Bank
// (Exact dual-Gram solve + fp64 Schur-complement unlearning + O(d) surprise)
// =========================================================================

#[derive(Debug, Clone, uniffi::Record)]
pub struct DkSlotEntry {
    pub subject: String,
    pub predicate: String,
    pub value: String,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct DkSlotSurpriseView {
    pub slot_key: String,
    pub status: String, // "MATCH" | "CONTRADICTION" | "UNKNOWN_OOD"
    pub cosine_sim: f32,
    pub predicted_norm: f32,
}

fn dkslot_canon(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn dkslot_key_str(subject: &str, predicate: &str) -> String {
    format!("DKSLOT:{}|{}", dkslot_canon(subject), dkslot_canon(predicate))
}

/// Deterministic unit-norm fp64 vector seeded from BLAKE2s-128 (zero external RNG crates).
fn dkslot_unit_vec(domain: &str, text: &str, dim: usize) -> Vec<f64> {
    let seed_msg = format!("DKFWB_RS:{domain}:{text}");
    let h = blake2s_128(seed_msg.as_bytes());
    let mut s0 = u64::from_le_bytes(h[0..8].try_into().unwrap()) | 1;
    let mut s1 = u64::from_le_bytes(h[8..16].try_into().unwrap()) | 1;
    let mut next_u64 = || -> u64 {
        let mut x = s0;
        let y = s1;
        s0 = y;
        x ^= x << 23;
        s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        s1.wrapping_add(y)
    };
    let mut out = Vec::with_capacity(dim);
    let mut sq = 0.0_f64;
    while out.len() < dim {
        let u1 = ((next_u64() >> 11) as f64 + 1.0) / ((1_u64 << 53) as f64 + 1.0);
        let u2 = ((next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        let z0 = r * th.cos();
        out.push(z0);
        sq += z0 * z0;
        if out.len() < dim {
            let z1 = r * th.sin();
            out.push(z1);
            sq += z1 * z1;
        }
    }
    let inv = 1.0 / sq.sqrt().max(1e-12);
    for x in &mut out {
        *x *= inv;
    }
    out
}

/// Dense Gauss-Jordan inverse of symmetric positive-definite N x N Gram matrix in fp64.
fn invert_spd_matrix(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = vec![0.0_f64; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            m[i * 2 * n + j] = a[i * n + j];
        }
        m[i * 2 * n + n + i] = 1.0;
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col * 2 * n + col].abs();
        for row in (col + 1)..n {
            let v = m[row * 2 * n + col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best < 1e-14 {
            return None;
        }
        if piv != col {
            for j in 0..(2 * n) {
                m.swap(col * 2 * n + j, piv * 2 * n + j);
            }
        }
        let inv_p = 1.0 / m[col * 2 * n + col];
        for j in 0..(2 * n) {
            m[col * 2 * n + j] *= inv_p;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = m[row * 2 * n + col];
            if f != 0.0 {
                for j in 0..(2 * n) {
                    m[row * 2 * n + j] -= f * m[col * 2 * n + j];
                }
            }
        }
    }
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            inv[i * n + j] = m[i * 2 * n + n + j];
        }
    }
    Some(inv)
}

struct DkSlotInner {
    dim: usize,
    ridge: f64,
    keys_order: Vec<String>,
    k_mat: Vec<Vec<f64>>, // N x d
    v_mat: Vec<Vec<f64>>, // N x d
    g_inv: Vec<f64>,      // N x N
    w64: Vec<f64>,        // d x d (row-major)
}

impl DkSlotInner {
    fn rebuild(&mut self, items: Vec<DkSlotEntry>) {
        let mut dedup: std::collections::BTreeMap<String, (String, String)> =
            std::collections::BTreeMap::new();
        for it in items {
            if it.subject.trim().is_empty() || it.predicate.trim().is_empty() {
                continue;
            }
            let sk = dkslot_key_str(&it.subject, &it.predicate);
            dedup.insert(sk, (dkslot_canon(&it.value), it.value));
        }
        let n = dedup.len();
        let d = self.dim;
        self.keys_order.clear();
        self.k_mat.clear();
        self.v_mat.clear();
        self.w64.fill(0.0);
        if n == 0 {
            self.g_inv.clear();
            return;
        }
        for (sk, (v_canon, _)) in dedup {
            self.k_mat.push(dkslot_unit_vec("K", &sk, d));
            self.v_mat.push(dkslot_unit_vec("V", &v_canon, d));
            self.keys_order.push(sk);
        }
        let mut g = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let mut dot = 0.0;
                for c in 0..d {
                    dot += self.k_mat[i][c] * self.k_mat[j][c];
                }
                if i == j {
                    dot += self.ridge;
                }
                g[i * n + j] = dot;
                g[j * n + i] = dot;
            }
        }
        let g_inv = invert_spd_matrix(&g, n).unwrap_or_else(|| vec![0.0; n * n]);
        // B = G_inv * K (n x d), W = V^T * B (d x d)
        let mut b_mat = vec![0.0_f64; n * d];
        for i in 0..n {
            for j in 0..n {
                let gij = g_inv[i * n + j];
                let kj = &self.k_mat[j];
                let row = &mut b_mat[i * d..(i + 1) * d];
                for c in 0..d {
                    row[c] += gij * kj[c];
                }
            }
        }
        for i in 0..n {
            let vi = &self.v_mat[i];
            let bi = &b_mat[i * d..(i + 1) * d];
            for r in 0..d {
                let vr = vi[r];
                let wrow = &mut self.w64[r * d..(r + 1) * d];
                for c in 0..d {
                    wrow[c] += vr * bi[c];
                }
            }
        }
        self.g_inv = g_inv;
    }

    fn unlearn(&mut self, subject: &str, predicate: &str) -> bool {
        let sk = dkslot_key_str(subject, predicate);
        let Some(idx) = self.keys_order.iter().position(|x| x == &sk) else {
            return false;
        };
        let n = self.keys_order.len();
        let d = self.dim;
        if n <= 1 {
            self.keys_order.clear();
            self.k_mat.clear();
            self.v_mat.clear();
            self.g_inv.clear();
            self.w64.fill(0.0);
            return true;
        }
        let g_ii = self.g_inv[idx * n + idx];
        if !g_ii.is_finite() || g_ii.abs() < 1e-9 {
            return false;
        }
        let mut alpha_v = vec![0.0_f64; d];
        let mut beta_k = vec![0.0_f64; d];
        for j in 0..n {
            let cj = self.g_inv[j * n + idx];
            let rj = self.g_inv[idx * n + j];
            for c in 0..d {
                alpha_v[c] += self.v_mat[j][c] * cj;
                beta_k[c] += self.k_mat[j][c] * rj;
            }
        }
        let inv_g = 1.0 / g_ii;
        for r in 0..d {
            let av = alpha_v[r] * inv_g;
            let wrow = &mut self.w64[r * d..(r + 1) * d];
            for c in 0..d {
                wrow[c] -= av * beta_k[c];
            }
        }
        let mut new_ginv = Vec::with_capacity((n - 1) * (n - 1));
        for i in 0..n {
            if i == idx {
                continue;
            }
            let ci = self.g_inv[i * n + idx];
            for j in 0..n {
                if j == idx {
                    continue;
                }
                let rj = self.g_inv[idx * n + j];
                new_ginv.push(self.g_inv[i * n + j] - (ci * rj) * inv_g);
            }
        }
        self.g_inv = new_ginv;
        self.keys_order.remove(idx);
        self.k_mat.remove(idx);
        self.v_mat.remove(idx);
        true
    }
}

#[derive(uniffi::Object)]
pub struct DkSlotBank {
    inner: std::sync::Mutex<DkSlotInner>,
}

#[uniffi::export]
impl DkSlotBank {
    #[uniffi::constructor]
    pub fn new(dim: u32) -> std::sync::Arc<Self> {
        let d = (dim as usize).clamp(64, 1024);
        std::sync::Arc::new(Self {
            inner: std::sync::Mutex::new(DkSlotInner {
                dim: d,
                ridge: 1e-6,
                keys_order: Vec::new(),
                k_mat: Vec::new(),
                v_mat: Vec::new(),
                g_inv: Vec::new(),
                w64: vec![0.0; d * d],
            }),
        })
    }

    pub fn write_slots(&self, items: Vec<DkSlotEntry>) -> u32 {
        let mut guard = self.inner.lock().unwrap();
        guard.rebuild(items);
        guard.keys_order.len() as u32
    }

    pub fn slot_count(&self) -> u32 {
        self.inner.lock().unwrap().keys_order.len() as u32
    }

    pub fn unlearn_slot(&self, subject: String, predicate: String) -> bool {
        self.inner.lock().unwrap().unlearn(&subject, &predicate)
    }

    pub fn check_surprise(
        &self,
        subject: String,
        predicate: String,
        candidate_value: String,
    ) -> DkSlotSurpriseView {
        let guard = self.inner.lock().unwrap();
        let d = guard.dim;
        let sk = dkslot_key_str(&subject, &predicate);
        let k = dkslot_unit_vec("K", &sk, d);
        let cand_v = dkslot_unit_vec("V", &dkslot_canon(&candidate_value), d);
        let mut pred = vec![0.0_f64; d];
        let mut sq = 0.0_f64;
        let mut dot = 0.0_f64;
        for r in 0..d {
            let wrow = &guard.w64[r * d..(r + 1) * d];
            let mut acc = 0.0;
            for c in 0..d {
                acc += wrow[c] * k[c];
            }
            pred[r] = acc;
            sq += acc * acc;
            dot += acc * cand_v[r];
        }
        let norm = sq.sqrt();
        let cos = if norm > 1e-12 { dot / norm } else { 0.0 };
        let status = if norm < 0.80 {
            "UNKNOWN_OOD"
        } else if cos >= 0.65 {
            "MATCH"
        } else {
            "CONTRADICTION"
        };
        DkSlotSurpriseView {
            slot_key: sk,
            status: status.to_string(),
            cosine_sim: cos as f32,
            predicted_norm: norm as f32,
        }
    }
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct MobileSiliconProbeResult {
    pub page_size_bytes: u32,
    pub probe_file_mb: u32,
    pub fadvise_dontneed_ok: bool,
    pub seq_4mib_mb_s: f64,
    pub read_4mib_p50_ms: f64,
    pub read_4mib_p99_ms: f64,
    pub rand_64kib_p50_us: f64,
    pub rand_64kib_p99_us: f64,
    pub blake2s_1t_mb_s: f64,
    pub blake2s_4t_mb_s: f64,
    pub hdc_4096_scan_us: f64,
    pub summary: String,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(unix)]
fn detect_page_size() -> u32 {
    extern "C" {
        fn sysconf(name: i32) -> isize;
    }
    // _SC_PAGESIZE = 30 on Linux/Android bionic
    #[cfg(any(target_os = "android", target_os = "linux"))]
    const SC_PAGESIZE: i32 = 30;
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    const SC_PAGESIZE: i32 = 29;
    let ps = unsafe { sysconf(SC_PAGESIZE) };
    if ps > 0 { ps as u32 } else { 4096 }
}

#[cfg(not(unix))]
fn detect_page_size() -> u32 {
    4096
}

#[cfg(any(target_os = "android", target_os = "linux"))]
fn advise_cold_file(file: &std::fs::File) -> bool {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) == 0 }
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
fn advise_cold_file(_file: &std::fs::File) -> bool {
    false
}

fn pread_exact_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.read_at(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short pread"));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short seek_read"));
            }
            done += n;
        }
        Ok(())
    }
}

/// Frontier 6 Exp 0: Bare-Metal Mobile Silicon Probe (UFS 4.0 pread p50/p99, page size,
/// parallel BLAKE2s hashing MB/s, and 4,096 x 4,096-bit ARM NEON HDC full scan latency).
#[uniffi::export]
pub fn probe_mobile_silicon(test_dir: String, size_mb: u32) -> Result<MobileSiliconProbeResult, DeadkeyFfiError> {
    use std::fs::{OpenOptions, remove_file};
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Instant;

    let eff_mb = size_mb.clamp(8, 128);
    let total_bytes = (eff_mb as usize) * 1024 * 1024;
    let page_size_bytes = detect_page_size();
    let probe_path: PathBuf = PathBuf::from(&test_dir).join("deadkey_exp0_ufs_probe.bin");

    // 1. Materialize non-sparse deterministic test slab (4 MiB write chunks)
    let mut chunk_4m = vec![0u8; 4 * 1024 * 1024];
    for (i, b) in chunk_4m.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8;
    }
    {
        let mut wf = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&probe_path)
            .map_err(|e| DeadkeyFfiError::InvalidFrame { detail: format!("probe open write: {e}") })?;
        let chunks = total_bytes / chunk_4m.len();
        for c in 0..chunks {
            chunk_4m[0] = (c & 0xFF) as u8;
            wf.write_all(&chunk_4m)
                .map_err(|e| DeadkeyFfiError::InvalidFrame { detail: format!("probe write: {e}") })?;
        }
        wf.sync_all()
            .map_err(|e| DeadkeyFfiError::InvalidFrame { detail: format!("probe sync: {e}") })?;
    }

    let rf = OpenOptions::new()
        .read(true)
        .open(&probe_path)
        .map_err(|e| DeadkeyFfiError::InvalidFrame { detail: format!("probe open read: {e}") })?;

    // 2. Evict page cache hint + measure 4 MiB aligned pread cold sequence
    let fadvise_ok = advise_cold_file(&rf);
    let mut rbuf_4m = vec![0u8; 4 * 1024 * 1024];
    let chunk_4m_len = rbuf_4m.len();
    let n_4m = total_bytes / chunk_4m_len;
    let mut lat_4m_ms = Vec::with_capacity(n_4m);
    let t_seq0 = Instant::now();
    for c in 0..n_4m {
        let t0 = Instant::now();
        pread_exact_at(&rf, &mut rbuf_4m, (c * chunk_4m_len) as u64)
            .map_err(|e| DeadkeyFfiError::InvalidFrame { detail: format!("pread 4m: {e}") })?;
        lat_4m_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let seq_sec = t_seq0.elapsed().as_secs_f64().max(1e-6);
    let seq_4mib_mb_s = (eff_mb as f64) / seq_sec;
    lat_4m_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let read_4mib_p50_ms = percentile_sorted(&lat_4m_ms, 0.50);
    let read_4mib_p99_ms = percentile_sorted(&lat_4m_ms, 0.99);

    // 3. Evict again + measure randomized non-overlapping 64 KiB cold preads
    let _ = advise_cold_file(&rf);
    let total_64k = total_bytes / 65536;
    let samples_64k = total_64k.min(128);
    let mut rbuf_64k = vec![0u8; 65536];
    let mut lat_64k_us = Vec::with_capacity(samples_64k);
    // Strided coprime permutation for non-overlapping randomized offsets
    let mut idx = 17usize % total_64k;
    for _ in 0..samples_64k {
        let off = (idx * 65536) as u64;
        let t0 = Instant::now();
        pread_exact_at(&rf, &mut rbuf_64k, off)
            .map_err(|e| DeadkeyFfiError::InvalidFrame { detail: format!("pread 64k: {e}") })?;
        lat_64k_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        idx = (idx + 73) % total_64k;
    }
    lat_64k_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rand_64kib_p50_us = percentile_sorted(&lat_64k_us, 0.50);
    let rand_64kib_p99_us = percentile_sorted(&lat_64k_us, 0.99);

    drop(rf);
    let _ = remove_file(&probe_path);

    // 4. Single-thread vs 4-thread parallel chunked BLAKE2s-128 throughput over 16 MiB RAM buffer
    let hash_buf = std::sync::Arc::new(vec![0x5Au8; 16 * 1024 * 1024]);
    let t_h1 = Instant::now();
    let mut acc = 0u8;
    for ch in hash_buf.chunks(65536) {
        acc ^= blake2s_128(ch)[0];
    }
    let blake2s_1t_mb_s = 16.0 / t_h1.elapsed().as_secs_f64().max(1e-6);

    let t_h4 = Instant::now();
    let mut handles = Vec::with_capacity(4);
    for tid in 0..4usize {
        let hb = std::sync::Arc::clone(&hash_buf);
        handles.push(std::thread::spawn(move || {
            let start = tid * 4 * 1024 * 1024;
            let end = start + 4 * 1024 * 1024;
            let mut local = 0u8;
            for ch in hb[start..end].chunks(65536) {
                local ^= blake2s_128(ch)[0];
            }
            local
        }));
    }
    for h in handles {
        acc ^= h.join().unwrap_or(0);
    }
    let blake2s_4t_mb_s = 16.0 / t_h4.elapsed().as_secs_f64().max(1e-6);

    // 5. Bare-metal 4,096 x 4,096-bit (2 MiB) HDC XOR+popcount full scan latency
    let words_per_vec = 64usize; // 64 x u64 = 4,096 bits
    let n_vecs = 4096usize;
    let db = vec![0xA5A5_5A5A_F0F0_0F0Fu64; n_vecs * words_per_vec];
    let query = [0x3C3C_C3C3_9999_6666u64; 64];
    let t_hdc = Instant::now();
    let mut best_dist = u32::MAX;
    for v in 0..n_vecs {
        let base = v * words_per_vec;
        let mut d = 0u32;
        for w in 0..words_per_vec {
            d += (db[base + w] ^ query[w]).count_ones();
        }
        if d < best_dist {
            best_dist = d;
        }
    }
    let hdc_4096_scan_us = t_hdc.elapsed().as_secs_f64() * 1_000_000.0;
    let _ = (acc, best_dist);

    let summary = format!(
        "Page={}B fadv={} | 4M={:.0}MB/s (p50={:.2}ms p99={:.2}ms) | 64K p50={:.0}us p99={:.0}us | B2s 1T={:.0} 4T={:.0}MB/s | HDC4k={:.0}us",
        page_size_bytes,
        fadvise_ok,
        seq_4mib_mb_s,
        read_4mib_p50_ms,
        read_4mib_p99_ms,
        rand_64kib_p50_us,
        rand_64kib_p99_us,
        blake2s_1t_mb_s,
        blake2s_4t_mb_s,
        hdc_4096_scan_us,
    );

    Ok(MobileSiliconProbeResult {
        page_size_bytes,
        probe_file_mb: eff_mb,
        fadvise_dontneed_ok: fadvise_ok,
        seq_4mib_mb_s,
        read_4mib_p50_ms,
        read_4mib_p99_ms,
        rand_64kib_p50_us,
        rand_64kib_p99_us,
        blake2s_1t_mb_s,
        blake2s_4t_mb_s,
        hdc_4096_scan_us,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use deadkey_core::{ed25519_public_key, ed25519_sign};

    fn hex_encode(b: &[u8]) -> String {
        b.iter().map(|x| format!("{:02x}", x)).collect()
    }

    #[test]
    fn test_uniffi_golden_vectors_and_dsse_roundtrip() {
        let json_text = include_str!("../../../data/dk_v2_golden_vectors.json");
        let parsed: serde_json::Value = serde_json::from_str(json_text).unwrap();
        let vecs = parsed["vectors"].as_array().unwrap();
        assert_eq!(vecs.len(), 5);

        let mut packed: Vec<Vec<u8>> = Vec::new();
        for v in vecs {
            let inp = &v["inputs"];
            let st = inp["slot_tuple"].as_array().unwrap();
            let sfp = slot_fingerprint_v2(
                st[0].as_str().unwrap().into(),
                st[1].as_str().unwrap().into(),
                st[2].as_str().unwrap().into(),
                st[3].as_str().unwrap().into(),
            );
            let mroot = blake2s_128_v2(inp["merkle_input_utf8"].as_str().unwrap().as_bytes());
            let wire = pack_dk_v2(DkFrameV2Input {
                belief: inp["belief"].as_f64().unwrap() as f32,
                disbelief: inp["disbelief"].as_f64().unwrap() as f32,
                uncertainty: inp["uncertainty"].as_f64().unwrap() as f32,
                base_rate: inp["base_rate"].as_f64().unwrap() as f32,
                timestamp_ms: inp["timestamp_ms"].as_u64().unwrap(),
                flags: inp["flags"].as_u64().unwrap() as u16,
                conformal_tau: inp["conformal_tau"].as_f64().unwrap() as f32,
                slot_fp: sfp,
                merkle_root: mroot,
            })
            .unwrap();
            assert_eq!(
                hex_encode(&wire),
                v["expected_wire64_hex"].as_str().unwrap()
            );
            let view = unpack_dk_v2(&wire).unwrap();
            assert_eq!(view.timestamp_ms, inp["timestamp_ms"].as_u64().unwrap());
            packed.push(wire);
        }

        // Fusion parity check
        let fused = fuse_dk_v2(&packed[0], &packed[1], 0.35).unwrap();
        assert_eq!(
            hex_encode(&fused),
            parsed["fusion_vector_vec01_x_vec02"]["expected_fused_wire64_hex"]
                .as_str()
                .unwrap()
        );

        // DSSE 1.0 PAE + Ed25519 sign/assemble/verify + tamper reject
        let seed = [0x42u8; 32];
        let pk = ed25519_public_key(&seed);
        let payload_type = "application/vnd.in-toto+json".to_string();
        let payload = br#"{"_type":"https://in-toto.io/Statement/v1","action":"approve"}"#;
        let pae = prepare_dsse_pae(payload_type.clone(), payload);
        let expected_prefix = format!("DSSEv1 {} {} {} ", payload_type.len(), payload_type, payload.len());
        assert!(pae.starts_with(expected_prefix.as_bytes()));
        let sig = ed25519_sign(&seed, &pae);
        let env_json = assemble_dsse_envelope(payload_type, payload, "s24-key-01".into(), &sig).unwrap();
        let ver = verify_dsse_ed25519(env_json.clone(), &pk).unwrap();
        assert!(ver.ok);
        assert_eq!(ver.verified_keyid, "s24-key-01");

        // Wrong pubkey -> MUST reject cleanly
        let mut wrong_pk = pk;
        wrong_pk[0] ^= 0x01;
        let ver_wrong_pk = verify_dsse_ed25519(env_json.clone(), &wrong_pk).unwrap();
        assert!(!ver_wrong_pk.ok);

        // Tampered payload with original signature -> MUST reject cleanly
        let tampered_env = assemble_dsse_envelope(
            "application/vnd.in-toto+json".into(),
            br#"{"_type":"https://in-toto.io/Statement/v1","action":"deny"}"#,
            "s24-key-01".into(),
            &sig,
        )
        .unwrap();
        let ver_tamper = verify_dsse_ed25519(tampered_env, &pk).unwrap();
        assert!(!ver_tamper.ok);
    }

    #[test]
    fn test_uniffi_bare_metal_dkslot_bank_surprise_and_unlearn() {
        let bank = DkSlotBank::new(256);
        let mut items = Vec::new();
        for i in 0..32 {
            items.push(DkSlotEntry {
                subject: format!("node_{i}"),
                predicate: "port".into(),
                value: format!("port_{}_mtls", 7000 + i),
            });
        }
        assert_eq!(bank.write_slots(items), 32);
        assert_eq!(bank.slot_count(), 32);

        let m = bank.check_surprise("node_7".into(), "port".into(), "port_7007_mtls".into());
        assert_eq!(m.status, "MATCH");
        assert!(m.cosine_sim > 0.95);

        let c = bank.check_surprise("node_7".into(), "port".into(), "port_9999_evil".into());
        assert_eq!(c.status, "CONTRADICTION");

        let o = bank.check_surprise("unknown_99".into(), "port".into(), "port_7007_mtls".into());
        assert_eq!(o.status, "UNKNOWN_OOD");

        assert!(bank.unlearn_slot("node_7".into(), "port".into()));
        assert_eq!(bank.slot_count(), 31);
        let post = bank.check_surprise("node_7".into(), "port".into(), "port_7007_mtls".into());
        assert_eq!(post.status, "UNKNOWN_OOD");
        let keep = bank.check_surprise("node_8".into(), "port".into(), "port_7008_mtls".into());
        assert_eq!(keep.status, "MATCH");
    }

    #[test]
    fn test_uniffi_exp0_mobile_silicon_probe() {
        let td = std::env::temp_dir().to_string_lossy().to_string();
        let res = probe_mobile_silicon(td, 8).unwrap();
        assert!(res.page_size_bytes >= 4096);
        assert!(res.seq_4mib_mb_s > 0.0);
        assert!(res.blake2s_4t_mb_s > 0.0);
        assert!(res.hdc_4096_scan_us > 0.0);
        assert!(res.summary.contains("HDC4k="));
    }
}
