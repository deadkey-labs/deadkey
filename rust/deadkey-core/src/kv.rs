//! Deadkey Sealed KV (`DK-KV v1`) — Parallel BLAKE2s-128 Merkle Attestation & Lazy Spot Verification.
//!
//! Exact binary parity with `native/dk_kv.h` and `deadkey/sealed_kv.py`:
//!   [0..112)          : `<4sIIIQQIIff16s16s16s16s` authenticated metadata
//!   [112..128)        : header_mac = BLAKE2s-128("DKKVHDR:" || hdr[0..112), key=secret_key or unkeyed)
//!   [128..192)        : Embedded canonical 64-byte `DKFrameV2`
//!   [192..192 + N*16) : N x 16-byte BLAKE2s-128 chunk leaves:
//!                       leaf[i] = BLAKE2s-128("DKKVCHK:" || u32_le(i) || chunk_bytes[i])

use crate::frame::{
    blake2s_128, blake2s_128_keyed, merkle_root, now_epoch_ms, temporal_decay_opinion, DKFrameV2,
    EpistemicOpinion, DK_FRAME_V2_SIZE, FLAG_CONFLICT, FLAG_CONFORMAL_OK, FLAG_DECAYED,
    FLAG_HAS_RECEIPT, FLAG_MERKLE_LOCKED, FLAG_STEER_ACTIVE,
};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::time::Instant;

pub const DKKV_MAGIC: [u8; 4] = *b"DKKV";
pub const DKKV_VERSION: u32 = 1;
pub const DKKV_DEFAULT_CHUNK_SIZE: u32 = 4 * 1024 * 1024;
pub const DKKV_HEADER_BYTES: usize = 192;
pub const DKKV_HEADER_FP_BYTES: usize = 4096;

pub const DKKV_OK: i32 = 0;
pub const DKKV_ERR_INVALID_ARG: i32 = -1;
pub const DKKV_ERR_IO_KV: i32 = -2;
pub const DKKV_ERR_IO_SIDECAR: i32 = -3;
pub const DKKV_ERR_BAD_MAGIC: i32 = -4;
pub const DKKV_ERR_HEADER_MAC: i32 = -5;
pub const DKKV_ERR_MERKLE_ROOT: i32 = -6;
pub const DKKV_ERR_SIZE_MISMATCH: i32 = -7;
pub const DKKV_ERR_MODEL_MISMATCH: i32 = -8;
pub const DKKV_ERR_EPOCH_STALE: i32 = -9;
pub const DKKV_ERR_CVEC_MISMATCH: i32 = -10;
pub const DKKV_ERR_HEADER_FP: i32 = -11;
pub const DKKV_ERR_CHUNK_TAMPER: i32 = -12;
pub const DKKV_ERR_TRUNCATED: i32 = -13;
pub const DKKV_ERR_STALE_SEAL: i32 = -14;

#[derive(Debug, Clone)]
pub struct DKKVHeader {
    pub version: u32,
    pub chunk_size: u32,
    pub chunk_count: u32,
    pub file_size: u64,
    pub created_ms: u64,
    pub slot_id: u32,
    pub token_count: u32,
    pub cvec_scale: f32,
    pub half_life_s: f32,
    pub header_fp: [u8; 16],
    pub model_fp: [u8; 16],
    pub memory_epoch_fp: [u8; 16],
    pub merkle_root: [u8; 16],
    pub header_mac: [u8; 16],
    pub frame: DKFrameV2,
}

#[derive(Debug, Clone)]
pub struct DKKVResult {
    pub status: i32,
    pub chunk_count: u32,
    pub chunks_verified: u32,
    pub chunks_failed: u32,
    pub first_bad_chunk: i32,
    pub threads_used: u32,
    pub file_size: u64,
    pub bytes_checked: u64,
    pub first_bad_offset: u64,
    pub elapsed_ms: f64,
    pub throughput_gb_s: f64,
    pub merkle_root: [u8; 16],
    pub frame: DKFrameV2,
}

impl DKKVHeader {
    pub fn encode_prefix_112(&self) -> [u8; 112] {
        let mut p = [0u8; 112];
        p[0..4].copy_from_slice(&DKKV_MAGIC);
        p[4..8].copy_from_slice(&self.version.to_le_bytes());
        p[8..12].copy_from_slice(&self.chunk_size.to_le_bytes());
        p[12..16].copy_from_slice(&self.chunk_count.to_le_bytes());
        p[16..24].copy_from_slice(&self.file_size.to_le_bytes());
        p[24..32].copy_from_slice(&self.created_ms.to_le_bytes());
        p[32..36].copy_from_slice(&self.slot_id.to_le_bytes());
        p[36..40].copy_from_slice(&self.token_count.to_le_bytes());
        p[40..44].copy_from_slice(&self.cvec_scale.to_le_bytes());
        p[44..48].copy_from_slice(&self.half_life_s.to_le_bytes());
        p[48..64].copy_from_slice(&self.header_fp);
        p[64..80].copy_from_slice(&self.model_fp);
        p[80..96].copy_from_slice(&self.memory_epoch_fp);
        p[96..112].copy_from_slice(&self.merkle_root);
        p
    }

    pub fn pack_192(&self) -> [u8; DKKV_HEADER_BYTES] {
        let mut out = [0u8; DKKV_HEADER_BYTES];
        out[0..112].copy_from_slice(&self.encode_prefix_112());
        out[112..128].copy_from_slice(&self.header_mac);
        out[128..192].copy_from_slice(&self.frame.pack());
        out
    }

    pub fn unpack_192(buf: &[u8]) -> Result<Self, i32> {
        if buf.len() < DKKV_HEADER_BYTES {
            return Err(DKKV_ERR_TRUNCATED);
        }
        if buf[0..4] != DKKV_MAGIC {
            return Err(DKKV_ERR_BAD_MAGIC);
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != DKKV_VERSION {
            return Err(DKKV_ERR_BAD_MAGIC);
        }
        let chunk_size = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let chunk_count = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if chunk_size == 0 || chunk_count == 0 {
            return Err(DKKV_ERR_BAD_MAGIC);
        }
        let file_size = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let created_ms = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let slot_id = u32::from_le_bytes(buf[32..36].try_into().unwrap());
        let token_count = u32::from_le_bytes(buf[36..40].try_into().unwrap());
        let cvec_scale = f32::from_le_bytes(buf[40..44].try_into().unwrap());
        let half_life_s = f32::from_le_bytes(buf[44..48].try_into().unwrap());
        if !cvec_scale.is_finite() || !half_life_s.is_finite() {
            return Err(DKKV_ERR_INVALID_ARG);
        }
        let mut header_fp = [0u8; 16];
        let mut model_fp = [0u8; 16];
        let mut memory_epoch_fp = [0u8; 16];
        let mut mroot = [0u8; 16];
        let mut header_mac = [0u8; 16];
        header_fp.copy_from_slice(&buf[48..64]);
        model_fp.copy_from_slice(&buf[64..80]);
        memory_epoch_fp.copy_from_slice(&buf[80..96]);
        mroot.copy_from_slice(&buf[96..112]);
        header_mac.copy_from_slice(&buf[112..128]);
        let frame = DKFrameV2::unpack(&buf[128..128 + DK_FRAME_V2_SIZE])
            .map_err(|_| DKKV_ERR_BAD_MAGIC)?;
        Ok(Self {
            version,
            chunk_size,
            chunk_count,
            file_size,
            created_ms,
            slot_id,
            token_count,
            cvec_scale,
            half_life_s,
            header_fp,
            model_fp,
            memory_epoch_fp,
            merkle_root: mroot,
            header_mac,
            frame,
        })
    }
}

fn compute_header_mac(prefix112: &[u8; 112], secret_key: &[u8]) -> Result<[u8; 16], i32> {
    let mut msg = [0u8; 8 + 112];
    msg[..8].copy_from_slice(b"DKKVHDR:");
    msg[8..].copy_from_slice(prefix112);
    blake2s_128_keyed(&msg, secret_key).map_err(|_| DKKV_ERR_INVALID_ARG)
}

#[inline]
fn hash_chunk_leaf(idx: u32, chunk_bytes: &[u8]) -> [u8; 16] {
    use blake2::digest::{Update, VariableOutput};
    use blake2::Blake2sVar;
    let mut h = Blake2sVar::new(16).expect("blake2s-128");
    h.update(b"DKKVCHK:");
    h.update(&idx.to_le_bytes());
    h.update(chunk_bytes);
    let mut out = [0u8; 16];
    h.finalize_variable(&mut out).expect("finalize");
    out
}

fn read_chunk_at(path: &Path, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    let mut read_total = 0;
    while read_total < len {
        let n = f.read(&mut buf[read_total..])?;
        if n == 0 {
            break;
        }
        read_total += n;
    }
    buf.truncate(read_total);
    Ok(buf)
}

fn make_fail_result(
    status: i32,
    chunk_count: u32,
    file_size: u64,
    first_bad_chunk: i32,
    first_bad_offset: u64,
    mroot: [u8; 16],
    slot_fp: [u8; 16],
    elapsed_ms: f64,
) -> DKKVResult {
    let frame = DKFrameV2 {
        opinion: EpistemicOpinion::normalized(0.0, 0.99, 0.01, 0.5),
        timestamp_ms: now_epoch_ms(),
        flags: FLAG_CONFLICT | FLAG_STEER_ACTIVE,
        conformal_tau: 0.0,
        slot_fp,
        merkle_root: mroot,
    };
    DKKVResult {
        status,
        chunk_count,
        chunks_verified: 0,
        chunks_failed: if first_bad_chunk >= 0 { 1 } else { 0 },
        first_bad_chunk,
        threads_used: 1,
        file_size,
        bytes_checked: 0,
        first_bad_offset,
        elapsed_ms,
        throughput_gb_s: 0.0,
        merkle_root: mroot,
        frame,
    }
}

pub fn read_kv_header(sidecar_path: &Path) -> Result<DKKVHeader, i32> {
    let mut f = File::open(sidecar_path).map_err(|_| DKKV_ERR_IO_SIDECAR)?;
    let mut buf = [0u8; DKKV_HEADER_BYTES];
    f.read_exact(&mut buf).map_err(|_| DKKV_ERR_TRUNCATED)?;
    DKKVHeader::unpack_192(&buf)
}

/// Seal a `llama.cpp` KV slot file in parallel via `rayon` and atomically write its `.dkkv` sidecar.
#[allow(clippy::too_many_arguments)]
pub fn seal_kv_file(
    kv_path: &Path,
    sidecar_path: &Path,
    chunk_size: u32,
    slot_id: u32,
    token_count: u32,
    cvec_scale: f32,
    half_life_s: f32,
    model_fp: [u8; 16],
    memory_epoch_fp: [u8; 16],
    slot_fp: [u8; 16],
    secret_key: &[u8],
    num_threads: usize,
) -> DKKVResult {
    let t0 = Instant::now();
    if !cvec_scale.is_finite() || !half_life_s.is_finite() {
        return make_fail_result(
            DKKV_ERR_INVALID_ARG,
            0,
            0,
            -1,
            0,
            [0u8; 16],
            [0u8; 16],
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }
    let cs = if chunk_size == 0 {
        DKKV_DEFAULT_CHUNK_SIZE
    } else {
        chunk_size.max(4096)
    };
    let meta = match fs::metadata(kv_path) {
        Ok(m) if m.is_file() => m,
        _ => {
            return make_fail_result(
                DKKV_ERR_IO_KV,
                0,
                0,
                -1,
                0,
                [0u8; 16],
                slot_fp,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };
    let file_size = meta.len();
    let chunk_count: u32 = if file_size == 0 {
        1
    } else {
        ((file_size + (cs as u64) - 1) / (cs as u64)) as u32
    };

    let hdr_len = (file_size as usize).min(DKKV_HEADER_FP_BYTES);
    let hdr_bytes = if hdr_len > 0 {
        match read_chunk_at(kv_path, 0, hdr_len) {
            Ok(b) => b,
            Err(_) => {
                return make_fail_result(
                    DKKV_ERR_IO_KV,
                    chunk_count,
                    file_size,
                    -1,
                    0,
                    [0u8; 16],
                    slot_fp,
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
            }
        }
    } else {
        Vec::new()
    };
    let header_fp = blake2s_128(&hdr_bytes);
    let tok_cnt = if token_count == 0 && hdr_bytes.len() >= 12 && &hdr_bytes[0..4] == b"qsgg" {
        u32::from_le_bytes(hdr_bytes[8..12].try_into().unwrap())
    } else {
        token_count
    };

    let threads = if num_threads == 0 {
        rayon::current_num_threads().min(16).max(1)
    } else {
        num_threads.clamp(1, 64)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build();

    let compute_leaves = || -> Result<Vec<[u8; 16]>, i32> {
        (0..chunk_count)
            .into_par_iter()
            .map(|idx| {
                let off = (idx as u64) * (cs as u64);
                let to_read = if file_size > off {
                    ((file_size - off) as usize).min(cs as usize)
                } else {
                    0
                };
                let data = if to_read > 0 {
                    let d = read_chunk_at(kv_path, off, to_read).map_err(|_| DKKV_ERR_IO_KV)?;
                    if d.len() != to_read {
                        return Err(DKKV_ERR_IO_KV);
                    }
                    d
                } else {
                    Vec::new()
                };
                Ok(hash_chunk_leaf(idx, &data))
            })
            .collect()
    };

    let leaves = match pool {
        Ok(p) => p.install(compute_leaves),
        Err(_) => compute_leaves(),
    };
    let leaves = match leaves {
        Ok(v) => v,
        Err(rc) => {
            return make_fail_result(
                rc,
                chunk_count,
                file_size,
                -1,
                0,
                [0u8; 16],
                slot_fp,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };

    let mroot = merkle_root(&leaves);
    let now_ms = now_epoch_ms();
    let op = EpistemicOpinion::normalized(0.96, 0.0, 0.04, 0.5);
    let frame = DKFrameV2 {
        opinion: op,
        timestamp_ms: now_ms,
        flags: FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK,
        conformal_tau: 0.0,
        slot_fp,
        merkle_root: mroot,
    };
    let mut hdr = DKKVHeader {
        version: DKKV_VERSION,
        chunk_size: cs,
        chunk_count,
        file_size,
        created_ms: now_ms,
        slot_id,
        token_count: tok_cnt,
        cvec_scale,
        half_life_s: if half_life_s > 0.0 {
            half_life_s
        } else {
            14400.0
        },
        header_fp,
        model_fp,
        memory_epoch_fp,
        merkle_root: mroot,
        header_mac: [0u8; 16],
        frame,
    };
    let prefix = hdr.encode_prefix_112();
    hdr.header_mac = match compute_header_mac(&prefix, secret_key) {
        Ok(m) => m,
        Err(rc) => {
            return make_fail_result(
                rc,
                chunk_count,
                file_size,
                -1,
                0,
                mroot,
                slot_fp,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };

    let mut sidecar_bytes = Vec::with_capacity(DKKV_HEADER_BYTES + leaves.len() * 16);
    sidecar_bytes.extend_from_slice(&hdr.pack_192());
    for l in &leaves {
        sidecar_bytes.extend_from_slice(l);
    }

    if let Some(parent) = sidecar_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let tmp_path = Path::new(&format!("{}.{}.tmp", sidecar_path.display(), std::process::id())).to_path_buf();
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&sidecar_bytes)?;
        f.sync_all()?;
        fs::rename(&tmp_path, sidecar_path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return make_fail_result(
            DKKV_ERR_IO_SIDECAR,
            chunk_count,
            file_size,
            -1,
            0,
            mroot,
            slot_fp,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let elapsed_ms = elapsed_s * 1000.0;
    let gb_s = if elapsed_s > 0.0 {
        (file_size as f64) / elapsed_s / 1e9
    } else {
        0.0
    };
    DKKVResult {
        status: DKKV_OK,
        chunk_count,
        chunks_verified: chunk_count,
        chunks_failed: 0,
        first_bad_chunk: -1,
        threads_used: threads as u32,
        file_size,
        bytes_checked: file_size,
        first_bad_offset: 0,
        elapsed_ms,
        throughput_gb_s: gb_s,
        merkle_root: mroot,
        frame,
    }
}

fn load_and_check_metadata(
    kv_path: &Path,
    sidecar_path: &Path,
    expected_model_fp: Option<[u8; 16]>,
    expected_epoch_fp: Option<[u8; 16]>,
    expected_cvec_scale: Option<f32>,
    max_age_s: Option<f64>,
    now_ms: u64,
    secret_key: &[u8],
) -> Result<(DKKVHeader, Vec<[u8; 16]>), (i32, [u8; 16], [u8; 16], u32, u64)> {
    let raw = fs::read(sidecar_path).map_err(|_| (DKKV_ERR_IO_SIDECAR, [0; 16], [0; 16], 0, 0))?;
    let hdr = DKKVHeader::unpack_192(&raw).map_err(|rc| (rc, [0; 16], [0; 16], 0, 0))?;

    let prefix = hdr.encode_prefix_112();
    let exp_mac = compute_header_mac(&prefix, secret_key)
        .map_err(|rc| (rc, hdr.merkle_root, hdr.frame.slot_fp, hdr.chunk_count, hdr.file_size))?;
    // Constant-time MAC compare (pre-MAC failure zeroes slot_fp & merkle_root so attacker never controls them)
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= exp_mac[i] ^ hdr.header_mac[i];
    }
    if diff != 0 {
        return Err((DKKV_ERR_HEADER_MAC, [0u8; 16], [0u8; 16], 0, 0));
    }

    let expected_len = DKKV_HEADER_BYTES + (hdr.chunk_count as usize) * 16;
    if raw.len() != expected_len {
        return Err((
            DKKV_ERR_TRUNCATED,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            hdr.chunk_count,
            hdr.file_size,
        ));
    }
    let mut leaves = Vec::with_capacity(hdr.chunk_count as usize);
    for i in 0..(hdr.chunk_count as usize) {
        let mut l = [0u8; 16];
        let off = DKKV_HEADER_BYTES + i * 16;
        l.copy_from_slice(&raw[off..off + 16]);
        leaves.push(l);
    }

    let calc_root = merkle_root(&leaves);
    if calc_root != hdr.merkle_root {
        return Err((
            DKKV_ERR_MERKLE_ROOT,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            hdr.chunk_count,
            hdr.file_size,
        ));
    }

    if let Some(m) = expected_model_fp {
        if m != hdr.model_fp {
            return Err((
                DKKV_ERR_MODEL_MISMATCH,
                hdr.merkle_root,
                hdr.frame.slot_fp,
                hdr.chunk_count,
                hdr.file_size,
            ));
        }
    }
    if let Some(ep) = expected_epoch_fp {
        if ep != hdr.memory_epoch_fp {
            return Err((
                DKKV_ERR_EPOCH_STALE,
                hdr.merkle_root,
                hdr.frame.slot_fp,
                hdr.chunk_count,
                hdr.file_size,
            ));
        }
    }
    if let Some(cv) = expected_cvec_scale {
        if (cv - hdr.cvec_scale).abs() > 1e-3 {
            return Err((
                DKKV_ERR_CVEC_MISMATCH,
                hdr.merkle_root,
                hdr.frame.slot_fp,
                hdr.chunk_count,
                hdr.file_size,
            ));
        }
    }
    if let Some(max_age) = max_age_s {
        if now_ms > hdr.created_ms {
            let age_s = ((now_ms - hdr.created_ms) as f64) / 1000.0;
            if age_s > max_age {
                return Err((
                    DKKV_ERR_STALE_SEAL,
                    hdr.merkle_root,
                    hdr.frame.slot_fp,
                    hdr.chunk_count,
                    hdr.file_size,
                ));
            }
        }
    }

    let kv_meta = fs::metadata(kv_path).map_err(|_| {
        (
            DKKV_ERR_IO_KV,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            hdr.chunk_count,
            hdr.file_size,
        )
    })?;
    if !kv_meta.is_file() {
        return Err((
            DKKV_ERR_IO_KV,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            hdr.chunk_count,
            hdr.file_size,
        ));
    }
    let exp_chunks: u32 = if hdr.file_size == 0 {
        1
    } else {
        ((hdr.file_size + (hdr.chunk_size as u64) - 1) / (hdr.chunk_size as u64)) as u32
    };
    if kv_meta.len() != hdr.file_size || exp_chunks != hdr.chunk_count {
        return Err((
            DKKV_ERR_SIZE_MISMATCH,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            hdr.chunk_count,
            hdr.file_size,
        ));
    }

    // Verify 4 KiB header prefix fingerprint
    let hdr_len = (hdr.file_size as usize).min(DKKV_HEADER_FP_BYTES);
    let prefix_bytes = read_chunk_at(kv_path, 0, hdr_len).map_err(|_| {
        (
            DKKV_ERR_IO_KV,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            hdr.chunk_count,
            hdr.file_size,
        )
    })?;
    if blake2s_128(&prefix_bytes) != hdr.header_fp {
        return Err((
            DKKV_ERR_HEADER_FP,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            hdr.chunk_count,
            hdr.file_size,
        ));
    }

    Ok((hdr, leaves))
}

/// Tier A: Sub-10ms lazy verification (header MAC + Merkle root + epoch/model/cvec + 4 KiB prefix + K spot chunks).
#[allow(clippy::too_many_arguments)]
pub fn verify_kv_lazy(
    kv_path: &Path,
    sidecar_path: &Path,
    expected_model_fp: Option<[u8; 16]>,
    expected_epoch_fp: Option<[u8; 16]>,
    expected_cvec_scale: Option<f32>,
    spot_chunks: u32,
    challenge_seed: u64,
    max_age_s: Option<f64>,
    now_ms: u64,
    secret_key: &[u8],
) -> DKKVResult {
    let t0 = Instant::now();
    let now = if now_ms == 0 { now_epoch_ms() } else { now_ms };
    let (hdr, leaves) = match load_and_check_metadata(
        kv_path,
        sidecar_path,
        expected_model_fp,
        expected_epoch_fp,
        expected_cvec_scale,
        max_age_s,
        now,
        secret_key,
    ) {
        Ok(v) => v,
        Err((rc, mroot, sfp, cc, fsz)) => {
            return make_fail_result(
                rc,
                cc,
                fsz,
                -1,
                0,
                mroot,
                sfp,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };

    // Deterministic SplitMix64 spot-chunk selection (always includes chunk 0 & last chunk if K >= 2)
    let n = hdr.chunk_count;
    let mut picks: Vec<u32> = Vec::new();
    if n > 0 && spot_chunks > 0 {
        let k = spot_chunks.min(n);
        picks.push(0);
        if k >= 2 && n > 1 {
            picks.push(n - 1);
        }
        let mut st = challenge_seed ^ 0x9E37_79B9_7F4A_7C15_u64;
        while (picks.len() as u32) < k {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let idx = (z % (n as u64)) as u32;
            if !picks.contains(&idx) {
                picks.push(idx);
            }
        }
    }

    let mut bytes_checked = 0u64;
    for &idx in &picks {
        let off = (idx as u64) * (hdr.chunk_size as u64);
        let to_read = if hdr.file_size > off {
            ((hdr.file_size - off) as usize).min(hdr.chunk_size as usize)
        } else {
            0
        };
        let data = if to_read > 0 {
            match read_chunk_at(kv_path, off, to_read) {
                Ok(d) if d.len() == to_read => d,
                _ => {
                    return make_fail_result(
                        DKKV_ERR_IO_KV,
                        n,
                        hdr.file_size,
                        idx as i32,
                        off,
                        hdr.merkle_root,
                        hdr.frame.slot_fp,
                        t0.elapsed().as_secs_f64() * 1000.0,
                    );
                }
            }
        } else {
            Vec::new()
        };
        bytes_checked += data.len() as u64;
        if hash_chunk_leaf(idx, &data) != leaves[idx as usize] {
            return make_fail_result(
                DKKV_ERR_CHUNK_TAMPER,
                n,
                hdr.file_size,
                idx as i32,
                off,
                hdr.merkle_root,
                hdr.frame.slot_fp,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    }

    let verified_byte_frac = if hdr.file_size > 0 {
        ((bytes_checked as f64) / (hdr.file_size as f64)).clamp(0.0, 1.0) as f32
    } else {
        1.0_f32
    };
    let elapsed_age_s = if now > hdr.created_ms {
        ((now - hdr.created_ms) as f32) / 1000.0
    } else {
        0.0
    };
    let base_op = EpistemicOpinion::normalized(0.96, 0.0, 0.04, 0.5);
    let dec_op = if hdr.half_life_s > 0.0 {
        temporal_decay_opinion(base_op, elapsed_age_s, hdr.half_life_s)
    } else {
        base_op
    };
    let unverified_byte_frac = (1.0_f32 - verified_byte_frac).clamp(0.0, 1.0);
    let u_lazy = dec_op
        .uncertainty
        .max(0.04_f32 + 0.60_f32 * unverified_byte_frac)
        .clamp(0.0, 1.0);
    let b_lazy = (1.0_f32 - dec_op.disbelief - u_lazy).clamp(0.0, 1.0);
    let op = EpistemicOpinion::normalized(b_lazy, dec_op.disbelief, u_lazy, 0.5);
    let mut flags = FLAG_HAS_RECEIPT;
    if picks.len() as u32 == n {
        flags |= FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK;
    }
    if elapsed_age_s > 60.0 && dec_op.uncertainty > base_op.uncertainty + 1e-3 {
        flags |= FLAG_DECAYED;
    }
    if u_lazy > 0.25 {
        flags |= FLAG_STEER_ACTIVE;
    }
    let frame = DKFrameV2 {
        opinion: op,
        timestamp_ms: now,
        flags,
        conformal_tau: 0.0,
        slot_fp: hdr.frame.slot_fp,
        merkle_root: hdr.merkle_root,
    };
    let elapsed_s = t0.elapsed().as_secs_f64();
    DKKVResult {
        status: DKKV_OK,
        chunk_count: n,
        chunks_verified: picks.len() as u32,
        chunks_failed: 0,
        first_bad_chunk: -1,
        threads_used: 1,
        file_size: hdr.file_size,
        bytes_checked,
        first_bad_offset: 0,
        elapsed_ms: elapsed_s * 1000.0,
        throughput_gb_s: if elapsed_s > 0.0 {
            (bytes_checked as f64) / elapsed_s / 1e9
        } else {
            0.0
        },
        merkle_root: hdr.merkle_root,
        frame,
    }
}

/// Tier B: Full multi-threaded `rayon` Merkle audit of every chunk in the KV blob.
#[allow(clippy::too_many_arguments)]
pub fn verify_kv_full(
    kv_path: &Path,
    sidecar_path: &Path,
    expected_model_fp: Option<[u8; 16]>,
    expected_epoch_fp: Option<[u8; 16]>,
    expected_cvec_scale: Option<f32>,
    max_age_s: Option<f64>,
    now_ms: u64,
    secret_key: &[u8],
    num_threads: usize,
) -> DKKVResult {
    let t0 = Instant::now();
    let now = if now_ms == 0 { now_epoch_ms() } else { now_ms };
    let (hdr, leaves) = match load_and_check_metadata(
        kv_path,
        sidecar_path,
        expected_model_fp,
        expected_epoch_fp,
        expected_cvec_scale,
        max_age_s,
        now,
        secret_key,
    ) {
        Ok(v) => v,
        Err((rc, mroot, sfp, cc, fsz)) => {
            return make_fail_result(
                rc,
                cc,
                fsz,
                -1,
                0,
                mroot,
                sfp,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };

    let n = hdr.chunk_count;
    let cs = hdr.chunk_size;
    let fsz = hdr.file_size;
    let threads = if num_threads == 0 {
        rayon::current_num_threads()
    } else {
        num_threads.min(64)
    };
    let verified = AtomicU32::new(0);
    let failed = AtomicU32::new(0);
    let first_bad = AtomicI32::new(i32::MAX);

    let audit = || {
        (0..n).into_par_iter().for_each(|idx| {
            let off = (idx as u64) * (cs as u64);
            let to_read = if fsz > off {
                ((fsz - off) as usize).min(cs as usize)
            } else {
                0
            };
            let data_res = if to_read > 0 {
                read_chunk_at(kv_path, off, to_read)
            } else {
                Ok(Vec::new())
            };
            match data_res {
                Ok(data) if data.len() == to_read => {
                    if hash_chunk_leaf(idx, &data) == leaves[idx as usize] {
                        verified.fetch_add(1, Ordering::Relaxed);
                    } else {
                        failed.fetch_add(1, Ordering::Relaxed);
                        first_bad.fetch_min(idx as i32, Ordering::Relaxed);
                    }
                }
                _ => {
                    failed.fetch_add(1, Ordering::Relaxed);
                    first_bad.fetch_min(idx as i32, Ordering::Relaxed);
                }
            }
        });
    };

    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(p) => p.install(audit),
        Err(_) => audit(),
    }

    let n_fail = failed.load(Ordering::Relaxed);
    let n_ver = verified.load(Ordering::Relaxed);
    let elapsed_s = t0.elapsed().as_secs_f64();

    if n_fail > 0 {
        let bad_idx = first_bad.load(Ordering::Relaxed);
        let bad_off = if bad_idx >= 0 && bad_idx < i32::MAX {
            (bad_idx as u64) * (cs as u64)
        } else {
            0
        };
        let mut res = make_fail_result(
            DKKV_ERR_CHUNK_TAMPER,
            n,
            fsz,
            if bad_idx < i32::MAX { bad_idx } else { 0 },
            bad_off,
            hdr.merkle_root,
            hdr.frame.slot_fp,
            elapsed_s * 1000.0,
        );
        res.chunks_verified = n_ver;
        res.chunks_failed = n_fail;
        res.threads_used = threads as u32;
        return res;
    }

    let elapsed_age_s = if now > hdr.created_ms {
        ((now - hdr.created_ms) as f32) / 1000.0
    } else {
        0.0
    };
    let base_op = EpistemicOpinion::normalized(0.96, 0.0, 0.04, 0.5);
    let op = if hdr.half_life_s > 0.0 {
        temporal_decay_opinion(base_op, elapsed_age_s, hdr.half_life_s)
    } else {
        base_op
    };
    let mut flags = FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK;
    if elapsed_age_s > 60.0 && op.uncertainty > base_op.uncertainty + 1e-3 {
        flags |= FLAG_DECAYED;
    }
    if op.uncertainty > 0.25 {
        flags |= FLAG_STEER_ACTIVE;
    }
    let frame = DKFrameV2 {
        opinion: op,
        timestamp_ms: now,
        flags,
        conformal_tau: 0.0,
        slot_fp: hdr.frame.slot_fp,
        merkle_root: hdr.merkle_root,
    };
    DKKVResult {
        status: DKKV_OK,
        chunk_count: n,
        chunks_verified: n_ver,
        chunks_failed: 0,
        first_bad_chunk: -1,
        threads_used: threads as u32,
        file_size: fsz,
        bytes_checked: fsz,
        first_bad_offset: 0,
        elapsed_ms: elapsed_s * 1000.0,
        throughput_gb_s: if elapsed_s > 0.0 {
            (fsz as f64) / elapsed_s / 1e9
        } else {
            0.0
        },
        merkle_root: hdr.merkle_root,
        frame,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn seal_lazy_full_and_1bit_tamper_detection() {
        let dir = std::env::temp_dir().join(format!("dk_rust_kv_test_{}", now_epoch_ms()));
        fs::create_dir_all(&dir).unwrap();
        let kv = dir.join("slot0.bin");
        let sc = dir.join("slot0.bin.dkkv");
        let mut blob = vec![0x5Au8; 6 * 1024 * 1024]; // 6 MiB -> 2 chunks
        blob[5_000_000] = 0x11;
        fs::write(&kv, &blob).unwrap();

        let key = b"deadkey_test_key_16b";
        let mfp = [0x22u8; 16];
        let ep = [0x11u8; 16];
        let sfp = [0x33u8; 16];

        let sres = seal_kv_file(&kv, &sc, DKKV_DEFAULT_CHUNK_SIZE, 0, 2048, 0.0, 14400.0, mfp, ep, sfp, key, 4);
        assert_eq!(sres.status, DKKV_OK);
        assert_eq!(sres.chunk_count, 2);

        let lres = verify_kv_lazy(&kv, &sc, Some(mfp), Some(ep), Some(0.0), 2, 7, Some(3600.0), 0, key);
        assert_eq!(lres.status, DKKV_OK);

        // Wrong epoch -> fail-closed
        let bad_ep = verify_kv_lazy(&kv, &sc, Some(mfp), Some([0x99u8; 16]), Some(0.0), 2, 7, None, 0, key);
        assert_eq!(bad_ep.status, DKKV_ERR_EPOCH_STALE);

        // 1-bit interior tamper in chunk 1 -> caught by full audit
        let mut f = fs::OpenOptions::new().read(true).write(true).open(&kv).unwrap();
        f.seek(SeekFrom::Start(5_000_000)).unwrap();
        f.write_all(&[0x10]).unwrap();
        drop(f);

        let fres = verify_kv_full(&kv, &sc, Some(mfp), Some(ep), Some(0.0), None, 0, key, 4);
        assert_eq!(fres.status, DKKV_ERR_CHUNK_TAMPER);
        assert_eq!(fres.first_bad_chunk, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
