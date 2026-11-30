//! Frozen 64-byte `DK-v2` cache-line binary wire & Subjective Logic algebra.
//!
//! Wire format (exact 64 bytes, network byte order `!4sffffQHH16s16s`):
//!   [0..4)   magic        : b"DK\x02\x00"
//!   [4..20)  opinion      : big-endian float32 (b, d, u, a)
//!   [20..28) timestamp_ms : big-endian uint64 UTC epoch ms
//!   [28..30) flags        : big-endian uint16 bitmask
//!   [30..32) tau_u16      : big-endian uint16 fixed-point [-1.0, 1.0]
//!   [32..48) slot_fp      : 16-byte BLAKE2s-128 entity/slot fingerprint
//!   [48..64) merkle_root  : 16-byte BLAKE2s-128 Provenance Lattice root

use blake2::digest::{Mac, Update, VariableOutput};
use blake2::{Blake2sMac, Blake2sVar};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DK_V2_MAGIC: [u8; 4] = [b'D', b'K', 2, 0];
pub const DK_FRAME_V2_SIZE: usize = 64;

pub const FLAG_HAS_RECEIPT: u16 = 1 << 0;
pub const FLAG_MERKLE_LOCKED: u16 = 1 << 1;
pub const FLAG_CONFORMAL_OK: u16 = 1 << 2;
pub const FLAG_CONFLICT: u16 = 1 << 3;
pub const FLAG_DECAYED: u16 = 1 << 4;
pub const FLAG_STEER_ACTIVE: u16 = 1 << 5;
pub const FLAG_TELEMETRY: u16 = 1 << 6;
pub const FLAG_QUORUM: u16 = 1 << 7;
pub const FLAG_VOICE_WAKE: u16 = 1 << 8;

#[inline]
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
pub fn clamp01(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

/// RFC 7693 BLAKE2s-128 (bit-exact with Python `hashlib.blake2s(data, digest_size=16)`).
pub fn blake2s_128(data: &[u8]) -> [u8; 16] {
    let mut hasher = Blake2sVar::new(16).expect("16-byte BLAKE2s output valid");
    hasher.update(data);
    let mut out = [0u8; 16];
    hasher
        .finalize_variable(&mut out)
        .expect("16-byte BLAKE2s finalize valid");
    out
}

/// Keyed RFC 7693 BLAKE2s-128 MAC (bit-exact with Python `hashlib.blake2s(data, digest_size=16, key=key)`).
/// If `key` is empty, falls back to unkeyed BLAKE2s-128.
pub fn blake2s_128_keyed(data: &[u8], key: &[u8]) -> Result<[u8; 16], String> {
    if key.is_empty() {
        return Ok(blake2s_128(data));
    }
    if key.len() > 32 {
        return Err(format!("BLAKE2s key exceeds 32 bytes (got {})", key.len()));
    }
    type Blake2s128Mac = Blake2sMac<blake2::digest::consts::U16>;
    let mut mac = Blake2s128Mac::new_from_slice(key).map_err(|e| format!("invalid key: {e}"))?;
    Mac::update(&mut mac, data);
    let res = mac.finalize().into_bytes();
    let mut out = [0u8; 16];
    out.copy_from_slice(&res[..16]);
    Ok(out)
}

/// Deterministic 16-byte entity/slot fingerprint (bit-exact with Python `slot_fingerprint`).
pub fn slot_fingerprint(
    namespace: &str,
    entity_type: &str,
    entity_key: &str,
    predicate: &str,
) -> [u8; 16] {
    let canonical = format!(
        "DKSLOT:{}|{}|{}|{}",
        namespace.trim(),
        entity_type.trim().to_lowercase(),
        entity_key.trim(),
        predicate.trim()
    );
    blake2s_128(canonical.as_bytes())
}

/// ProvenanceLattice-compatible BLAKE2s-128 Merkle root (bit-exact with Python & C++ `dk_kv`).
pub fn merkle_root(leaves: &[[u8; 16]]) -> [u8; 16] {
    if leaves.is_empty() {
        return blake2s_128(b"DKEMPTY");
    }
    let mut level: Vec<[u8; 16]> = leaves.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut i = 0;
        while i < level.len() {
            let left = level[i];
            let right = if i + 1 < level.len() {
                level[i + 1]
            } else {
                level[i]
            };
            let mut buf = [0u8; 9 + 32];
            buf[..9].copy_from_slice(b"DKMERKLE:");
            buf[9..25].copy_from_slice(&left);
            buf[25..41].copy_from_slice(&right);
            next.push(blake2s_128(&buf));
            i += 2;
        }
        level = next;
    }
    level[0]
}

#[inline]
pub fn encode_tau_u16(tau: f32) -> u16 {
    let c = tau.clamp(-1.0, 1.0);
    (((c + 1.0) * 0.5) * 65535.0).round() as u16
}

#[inline]
pub fn decode_tau_u16(raw: u16) -> f32 {
    ((raw as f32) / 65535.0) * 2.0 - 1.0
}

#[inline]
pub fn uncertainty_to_cvec_scale(uncertainty: f32, u_threshold: f32, s_max: f32) -> f32 {
    let u = clamp01(uncertainty);
    let u0 = u_threshold.clamp(0.0, 0.95);
    if u <= u0 {
        return 0.0;
    }
    let denom = (1.0 - u0).max(1e-6);
    let frac = (u - u0) / denom;
    (s_max * frac).clamp(0.0, s_max)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpistemicOpinion {
    pub belief: f32,
    pub disbelief: f32,
    pub uncertainty: f32,
    pub base_rate: f32,
}

impl EpistemicOpinion {
    pub fn normalized(belief: f32, disbelief: f32, uncertainty: f32, base_rate: f32) -> Self {
        let mut b = clamp01(belief);
        let mut d = clamp01(disbelief);
        let mut u = clamp01(uncertainty);
        let s = b + d + u;
        if s > 0.0 {
            b /= s;
            d /= s;
            u /= s;
        } else {
            u = 1.0;
        }
        Self {
            belief: b,
            disbelief: d,
            uncertainty: u,
            base_rate: clamp01(base_rate),
        }
    }

    pub fn from_evidence(positive: f32, negative: f32, base_rate: f32, prior_weight: f32) -> Self {
        let r = positive.max(0.0);
        let s = negative.max(0.0);
        let w = prior_weight.max(1e-6);
        let denom = r + s + w;
        Self::normalized(r / denom, s / denom, w / denom, base_rate)
    }

    #[inline]
    pub fn projected_probability(&self) -> f32 {
        self.belief + self.base_rate * self.uncertainty
    }

    #[inline]
    pub fn conflict_with(&self, other: &Self) -> f32 {
        self.belief * other.disbelief + self.disbelief * other.belief
    }
}

/// Josang Cumulative Fusion (exact parity with `deadkey/epistemic_algebra.py` & `dk_silicon.cpp`).
pub fn cumulative_fuse(l: EpistemicOpinion, r: EpistemicOpinion) -> EpistemicOpinion {
    let denom = l.uncertainty + r.uncertainty - l.uncertainty * r.uncertainty;
    let (bf, df, uf, af) = if denom > 1e-7 {
        let b = (l.belief * r.uncertainty + r.belief * l.uncertainty) / denom;
        let d = (l.disbelief * r.uncertainty + r.disbelief * l.uncertainty) / denom;
        let u = (l.uncertainty * r.uncertainty) / denom;
        let a = if l.uncertainty == 1.0 && r.uncertainty == 1.0 {
            0.5 * (l.base_rate + r.base_rate)
        } else {
            let ad = (l.uncertainty + r.uncertainty - 2.0 * l.uncertainty * r.uncertainty).max(1e-7);
            (l.base_rate * r.uncertainty + r.base_rate * l.uncertainty
                - (l.base_rate + r.base_rate) * l.uncertainty * r.uncertainty)
                / ad
        };
        (b, d, u, a)
    } else {
        (
            0.5 * (l.belief + r.belief),
            0.5 * (l.disbelief + r.disbelief),
            0.0,
            0.5 * (l.base_rate + r.base_rate),
        )
    };
    EpistemicOpinion::normalized(bf, df, uf, af)
}

/// Josang Averaging Fusion (idempotent: fusing correlated clones does NOT inflate confidence).
pub fn averaging_fuse(l: EpistemicOpinion, r: EpistemicOpinion) -> EpistemicOpinion {
    let denom = l.uncertainty + r.uncertainty;
    if denom > 1e-7 {
        let b = (l.belief * r.uncertainty + r.belief * l.uncertainty) / denom;
        let d = (l.disbelief * r.uncertainty + r.disbelief * l.uncertainty) / denom;
        let u = (2.0 * l.uncertainty * r.uncertainty) / denom;
        let a = 0.5 * (l.base_rate + r.base_rate);
        EpistemicOpinion::normalized(b, d, u, a)
    } else {
        EpistemicOpinion::normalized(
            0.5 * (l.belief + r.belief),
            0.5 * (l.disbelief + r.disbelief),
            0.0,
            0.5 * (l.base_rate + r.base_rate),
        )
    }
}

/// Correlation-discounted fusion interpolating between Cumulative (`rho=0`) and Averaging (`rho=1`).
pub fn correlated_fuse(l: EpistemicOpinion, r: EpistemicOpinion, rho: f32) -> EpistemicOpinion {
    let p = clamp01(rho);
    let cum = cumulative_fuse(l, r);
    let avg = averaging_fuse(l, r);
    EpistemicOpinion::normalized(
        (1.0 - p) * cum.belief + p * avg.belief,
        (1.0 - p) * cum.disbelief + p * avg.disbelief,
        (1.0 - p) * cum.uncertainty + p * avg.uncertainty,
        0.5 * (l.base_rate + r.base_rate),
    )
}

/// Wall-clock Subjective Logic temporal decay (transfers b,d mass into u with half-life).
pub fn temporal_decay_opinion(
    op: EpistemicOpinion,
    elapsed_seconds: f32,
    half_life_seconds: f32,
) -> EpistemicOpinion {
    if elapsed_seconds <= 0.0 || half_life_seconds <= 0.0 {
        return op;
    }
    let factor = 0.5_f32.powf(elapsed_seconds / half_life_seconds);
    let b = op.belief * factor;
    let d = op.disbelief * factor;
    let u = (1.0 - b - d).clamp(0.0, 1.0);
    EpistemicOpinion::normalized(b, d, u, op.base_rate)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DKFrameV2 {
    pub opinion: EpistemicOpinion,
    pub timestamp_ms: u64,
    pub flags: u16,
    pub conformal_tau: f32,
    pub slot_fp: [u8; 16],
    pub merkle_root: [u8; 16],
}

impl DKFrameV2 {
    pub fn pack(&self) -> [u8; DK_FRAME_V2_SIZE] {
        let mut out = [0u8; DK_FRAME_V2_SIZE];
        out[0..4].copy_from_slice(&DK_V2_MAGIC);
        out[4..8].copy_from_slice(&clamp01(self.opinion.belief).to_be_bytes());
        out[8..12].copy_from_slice(&clamp01(self.opinion.disbelief).to_be_bytes());
        out[12..16].copy_from_slice(&clamp01(self.opinion.uncertainty).to_be_bytes());
        out[16..20].copy_from_slice(&clamp01(self.opinion.base_rate).to_be_bytes());
        out[20..28].copy_from_slice(&self.timestamp_ms.to_be_bytes());
        out[28..30].copy_from_slice(&self.flags.to_be_bytes());
        out[30..32].copy_from_slice(&encode_tau_u16(self.conformal_tau).to_be_bytes());
        out[32..48].copy_from_slice(&self.slot_fp);
        out[48..64].copy_from_slice(&self.merkle_root);
        out
    }

    pub fn unpack(buf: &[u8]) -> Result<Self, String> {
        if buf.len() != DK_FRAME_V2_SIZE {
            return Err(format!(
                "DK-v2 frame must be exactly 64 bytes, got {}",
                buf.len()
            ));
        }
        if buf[0..4] != DK_V2_MAGIC {
            return Err(format!("Invalid DK-v2 magic: {:?}", &buf[0..4]));
        }
        let b = f32::from_be_bytes(buf[4..8].try_into().unwrap());
        let d = f32::from_be_bytes(buf[8..12].try_into().unwrap());
        let u = f32::from_be_bytes(buf[12..16].try_into().unwrap());
        let a = f32::from_be_bytes(buf[16..20].try_into().unwrap());
        let ts = u64::from_be_bytes(buf[20..28].try_into().unwrap());
        let flags = u16::from_be_bytes(buf[28..30].try_into().unwrap());
        let tau = decode_tau_u16(u16::from_be_bytes(buf[30..32].try_into().unwrap()));
        let mut slot_fp = [0u8; 16];
        let mut merkle = [0u8; 16];
        slot_fp.copy_from_slice(&buf[32..48]);
        merkle.copy_from_slice(&buf[48..64]);
        Ok(Self {
            opinion: EpistemicOpinion::normalized(b, d, u, a),
            timestamp_ms: ts,
            flags,
            conformal_tau: tau,
            slot_fp,
            merkle_root: merkle,
        })
    }
}

/// Order-independent canonical BLAKE2s-128 parent Merkle digest (bit-exact with Python `fuse_frames_v2`).
#[inline]
fn merkle_parent_sorted(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let mut buf = [0u8; 9 + 32];
    buf[..9].copy_from_slice(b"DKMERKLE:");
    buf[9..25].copy_from_slice(&lo);
    buf[25..41].copy_from_slice(&hi);
    blake2s_128(&buf)
}

/// Pure 64B + 64B -> 64B Cumulative Fusion (exact parity with Python `fuse_frames_v2`).
pub fn fuse_frames_v2(left: &DKFrameV2, right: &DKFrameV2, conflict_threshold: f32) -> DKFrameV2 {
    let fused_op = cumulative_fuse(left.opinion, right.opinion);
    let kappa = left.opinion.conflict_with(&right.opinion);
    let mut flags = (left.flags | right.flags) | FLAG_MERKLE_LOCKED;
    if kappa >= conflict_threshold {
        flags |= FLAG_CONFLICT;
    }
    if uncertainty_to_cvec_scale(fused_op.uncertainty, 0.25, 2.4) > 0.0 {
        flags |= FLAG_STEER_ACTIVE;
    } else {
        flags &= !FLAG_STEER_ACTIVE;
    }
    let slot_fp = if left.slot_fp != [0u8; 16] {
        left.slot_fp
    } else {
        right.slot_fp
    };
    DKFrameV2 {
        opinion: fused_op,
        timestamp_ms: left.timestamp_ms.max(right.timestamp_ms),
        flags,
        conformal_tau: left.conformal_tau.max(right.conformal_tau),
        slot_fp,
        merkle_root: merkle_parent_sorted(left.merkle_root, right.merkle_root),
    }
}

/// Pure 64B + 64B -> 64B Correlation-Discounted Quorum Fusion (`rho` in [0.0, 1.0]).
pub fn correlated_fuse_frames_v2(
    left: &DKFrameV2,
    right: &DKFrameV2,
    rho: f32,
    conflict_threshold: f32,
) -> DKFrameV2 {
    let fused_op = correlated_fuse(left.opinion, right.opinion, rho);
    let kappa = left.opinion.conflict_with(&right.opinion);
    let mut flags = (left.flags | right.flags) | FLAG_MERKLE_LOCKED | FLAG_QUORUM;
    if kappa >= conflict_threshold {
        flags |= FLAG_CONFLICT;
    }
    if uncertainty_to_cvec_scale(fused_op.uncertainty, 0.25, 2.4) > 0.0 {
        flags |= FLAG_STEER_ACTIVE;
    } else {
        flags &= !FLAG_STEER_ACTIVE;
    }
    let slot_fp = if left.slot_fp != [0u8; 16] {
        left.slot_fp
    } else {
        right.slot_fp
    };
    DKFrameV2 {
        opinion: fused_op,
        timestamp_ms: left.timestamp_ms.max(right.timestamp_ms),
        flags,
        conformal_tau: left.conformal_tau.max(right.conformal_tau),
        slot_fp,
        merkle_root: merkle_parent_sorted(left.merkle_root, right.merkle_root),
    }
}

/// High-throughput zero-English batch fusion over contiguous N x 64-byte wire buffers.
pub fn fuse_batch_v2(left_buf: &[u8], right_buf: &[u8]) -> Result<Vec<u8>, String> {
    if left_buf.len() != right_buf.len() || left_buf.len() % DK_FRAME_V2_SIZE != 0 {
        return Err(format!(
            "Batch buffers must have equal length and be a multiple of 64 bytes (got {} and {})",
            left_buf.len(),
            right_buf.len()
        ));
    }
    let count = left_buf.len() / DK_FRAME_V2_SIZE;
    let mut out = vec![0u8; left_buf.len()];
    for i in 0..count {
        let off = i * DK_FRAME_V2_SIZE;
        let l = DKFrameV2::unpack(&left_buf[off..off + DK_FRAME_V2_SIZE])?;
        let r = DKFrameV2::unpack(&right_buf[off..off + DK_FRAME_V2_SIZE])?;
        let f = fuse_frames_v2(&l, &r, 0.35);
        out[off..off + DK_FRAME_V2_SIZE].copy_from_slice(&f.pack());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_roundtrip_and_abi_size() {
        let op = EpistemicOpinion::from_evidence(6.0, 0.0, 0.5, 2.0);
        let sfp = slot_fingerprint("lab", "gpu", "colossus", "vram");
        let mr = merkle_root(&[blake2s_128(b"leaf0"), blake2s_128(b"leaf1")]);
        let f = DKFrameV2 {
            opinion: op,
            timestamp_ms: 1_795_999_000_123,
            flags: FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED,
            conformal_tau: 0.25,
            slot_fp: sfp,
            merkle_root: mr,
        };
        let packed = f.pack();
        assert_eq!(packed.len(), 64);
        assert_eq!(&packed[0..4], b"DK\x02\x00");
        let unpacked = DKFrameV2::unpack(&packed).unwrap();
        assert!((unpacked.opinion.belief - 0.75).abs() < 1e-5);
        assert!((unpacked.opinion.uncertainty - 0.25).abs() < 1e-5);
        assert_eq!(unpacked.slot_fp, sfp);
        assert_eq!(unpacked.merkle_root, mr);
    }

    #[test]
    fn correlated_fusion_prevents_clone_inflation() {
        let a = EpistemicOpinion::normalized(0.6, 0.1, 0.3, 0.5);
        let cum = cumulative_fuse(a, a);
        let avg = averaging_fuse(a, a);
        let corr = correlated_fuse(a, a, 0.35);
        // Averaging is idempotent: no confidence inflation
        assert!((avg.belief - a.belief).abs() < 1e-5);
        assert!((avg.uncertainty - a.uncertainty).abs() < 1e-5);
        // Correlated sits strictly between averaging and naive cumulative
        assert!(corr.uncertainty > cum.uncertainty);
        assert!(corr.uncertainty < avg.uncertainty);
    }
}
