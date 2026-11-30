//! 4,096-bit (512-byte) Hyperdimensional Computing with Runtime AVX-512 `VPOPCNTDQ` Dispatch.
//!
//! Matches `native/dk_silicon.cpp` (`dk_hdc_sim_4096`, `dk_hdc_topk_4096`, `dk_hdc_topk_with_crosstalk_4096`):
//! - On AVX-512 CPUs (e.g. Ryzen 9 9950X3D), uses 8 x 512-bit ZMM `_mm512_popcnt_epi64` instructions.
//! - On non-AVX-512 CPUs (e.g. Intel i9-13900HX, Apple Silicon, older x86), automatically falls back
//!   to portable 64 x `u64::count_ones()` (`POPCNT` / `CNT`).

use crate::frame::clamp01;

pub const HDC_BYTES: usize = 512; // 4,096 bits = 64 x u64 = 8 x 512-bit ZMM registers

/// Report active hardware SIMD capability detected at runtime.
pub fn native_simd_caps() -> &'static str {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vpopcntdq")
        {
            return "avx512_vpopcntdq";
        }
        if std::is_x86_feature_detected!("popcnt") {
            return "x86_popcnt64";
        }
    }
    "portable_u64_popcnt"
}

#[inline]
fn hamming_4096_scalar(a: &[u8], b: &[u8]) -> u32 {
    debug_assert!(a.len() >= HDC_BYTES && b.len() >= HDC_BYTES);
    let mut dist = 0u32;
    let mut i = 0;
    while i < HDC_BYTES {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
        dist += (wa ^ wb).count_ones();
        i += 8;
    }
    dist
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn hamming_4096_avx512(a: &[u8], b: &[u8]) -> u32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc = _mm512_setzero_si512();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    for i in 0..8 {
        let va = _mm512_loadu_si512(pa.add(i * 64) as *const __m512i);
        let vb = _mm512_loadu_si512(pb.add(i * 64) as *const __m512i);
        let vx = _mm512_xor_si512(va, vb);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(vx));
    }
    let mut lanes = [0i64; 8];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
    lanes.iter().map(|&v| v as u32).sum()
}

/// Cosine-equivalent bipolar similarity in [-1.0, 1.0] for two 512-byte (4,096-bit) hypervectors.
pub fn hdc_sim_4096(a: &[u8], b: &[u8]) -> Result<f32, String> {
    if a.len() != HDC_BYTES || b.len() != HDC_BYTES {
        return Err(format!(
            "Hypervectors must be 512 bytes (4,096 bits), got {} and {}",
            a.len(),
            b.len()
        ));
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let d = if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vpopcntdq")
    {
        unsafe { hamming_4096_avx512(a, b) }
    } else {
        hamming_4096_scalar(a, b)
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let d = hamming_4096_scalar(a, b);

    Ok(1.0 - (d as f32) * (2.0 / 4096.0))
}

/// Scan `corpus` (`n_docs * 512` bytes) against `query` (`512` bytes) and return top-K `(index, sim)`.
pub fn hdc_topk_4096(query: &[u8], corpus: &[u8], k: usize) -> Result<Vec<(usize, f32)>, String> {
    let (hits, _, _) = hdc_topk_with_crosstalk_4096(query, corpus, k)?;
    Ok(hits)
}

/// Crosstalk-as-Uncertainty 4,096-bit HDC Top-K scan (exact parity with `native/dk_silicon.cpp`).
///
/// Returns `(top_k_hits, crosstalk_uncertainty_u, noise_rms)`.
pub fn hdc_topk_with_crosstalk_4096(
    query: &[u8],
    corpus: &[u8],
    k: usize,
) -> Result<(Vec<(usize, f32)>, f32, f32), String> {
    if query.len() != HDC_BYTES {
        return Err(format!("query must be 512 bytes, got {}", query.len()));
    }
    if corpus.len() % HDC_BYTES != 0 {
        return Err(format!(
            "corpus length {} is not a multiple of 512 bytes",
            corpus.len()
        ));
    }
    let n_docs = corpus.len() / HDC_BYTES;
    if n_docs == 0 || k == 0 {
        return Ok((Vec::new(), 1.0, 0.015625));
    }
    let k_eff = k.min(n_docs);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let use_avx512 = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vpopcntdq");

    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k_eff + 1);
    let mut min_top = -2.0_f32;
    let mut sum_sq = 0.0_f64;
    let inv_half_bits = 2.0_f32 / 4096.0_f32;

    for i in 0..n_docs {
        let doc = &corpus[i * HDC_BYTES..(i + 1) * HDC_BYTES];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let d = if use_avx512 {
            unsafe { hamming_4096_avx512(query, doc) }
        } else {
            hamming_4096_scalar(query, doc)
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let d = hamming_4096_scalar(query, doc);

        let sim = 1.0_f32 - (d as f32) * inv_half_bits;
        sum_sq += (sim as f64) * (sim as f64);

        if top.len() < k_eff || sim > min_top {
            top.push((i, sim));
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() > k_eff {
                top.pop();
            }
            min_top = top.last().map(|x| x.1).unwrap_or(-2.0);
        }
    }

    let mut bg_sq = sum_sq;
    let mut bg_n = n_docs;
    if !top.is_empty() && n_docs > 1 {
        let t0 = top[0].1 as f64;
        bg_sq = (bg_sq - t0 * t0).max(0.0);
        bg_n = n_docs - 1;
    }
    let rms = if bg_n > 0 {
        (bg_sq / (bg_n as f64)).sqrt() as f32
    } else {
        0.015625
    };

    let top1 = top.first().map(|x| x.1).unwrap_or(0.0);
    let margin = if top.len() > 1 {
        (top[0].1 - top[1].1).max(0.0)
    } else {
        top1.max(0.0)
    };
    let snr = top1.max(0.0) / rms.max(0.015625);
    let u_snr = 1.0 / (1.0 + 0.35 * snr * snr * 0.05 + 0.25 * snr);
    let u_margin = if margin < 0.02 {
        0.35 * (1.0 - margin / 0.02)
    } else {
        0.0
    };
    let u_final = clamp01((u_snr + u_margin).max(0.05));
    Ok((top, u_final, rms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdc_finds_needle_and_separates_noise() {
        let mut corpus = vec![0u8; 200 * HDC_BYTES];
        // Deterministic pseudo-random fill
        let mut s = 0x9E37_79B9_7F4A_7C15_u64;
        for b in corpus.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s & 0xFF) as u8;
        }
        let needle_idx = 137;
        let query = corpus[needle_idx * HDC_BYTES..(needle_idx + 1) * HDC_BYTES].to_vec();
        let (hits, u_hit, _rms) = hdc_topk_with_crosstalk_4096(&query, &corpus, 3).unwrap();
        assert_eq!(hits[0].0, needle_idx);
        assert!((hits[0].1 - 1.0).abs() < 1e-6);
        assert!(u_hit < 0.10, "expected low uncertainty on exact hit, got {u_hit}");

        // Pure orthogonal noise query -> high uncertainty
        let mut noise_q = vec![0u8; HDC_BYTES];
        for b in noise_q.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s & 0xFF) as u8;
        }
        let (_hits_n, u_noise, _) = hdc_topk_with_crosstalk_4096(&noise_q, &corpus, 3).unwrap();
        assert!(u_noise > 0.40, "expected high uncertainty on noise, got {u_noise}");
    }
}
