//! Flat C ABI (`deadkey_cabi.dll` / `libdeadkey_cabi.so`) backed by the single-source
//! Rust `deadkey-core` spine. Eliminates hand-ported C++ Merkle/wire drift across
//! Win11 HUD (`dk_hud.exe`), `dk_bus.dll`, Linux daemons, and FFI bridges.

use std::slice;

use deadkey_core::{
    blake2s_128, correlated_fuse_frames_v2, ed25519_verify, fuse_frames_v2, slot_fingerprint,
    DKFrameV2, EpistemicOpinion, DK_FRAME_V2_SIZE, ED25519_PUBKEY_BYTES, ED25519_SIG_BYTES,
};

#[no_mangle]
pub extern "C" fn dk_cabi_abi_version() -> u32 {
    2
}

#[no_mangle]
pub extern "C" fn dk_cabi_frame_size() -> u32 {
    DK_FRAME_V2_SIZE as u32
}

/// Pack a canonical 64-byte DK-v2 frame into `out64`. Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn dk_cabi_pack_frame_v2(
    belief: f32,
    disbelief: f32,
    uncertainty: f32,
    base_rate: f32,
    timestamp_ms: u64,
    flags: u16,
    conformal_tau: f32,
    slot_fp16: *const u8,
    merkle_root16: *const u8,
    out64: *mut u8,
) -> i32 {
    if slot_fp16.is_null() || merkle_root16.is_null() || out64.is_null() {
        return -1;
    }
    let mut sfp = [0u8; 16];
    let mut mroot = [0u8; 16];
    sfp.copy_from_slice(slice::from_raw_parts(slot_fp16, 16));
    mroot.copy_from_slice(slice::from_raw_parts(merkle_root16, 16));
    let frame = DKFrameV2 {
        opinion: EpistemicOpinion::normalized(belief, disbelief, uncertainty, base_rate),
        timestamp_ms,
        flags,
        conformal_tau,
        slot_fp: sfp,
        merkle_root: mroot,
    };
    let wire = frame.pack();
    slice::from_raw_parts_mut(out64, DK_FRAME_V2_SIZE).copy_from_slice(&wire);
    0
}

/// Canonical 64B + 64B -> 64B Josang Cumulative Fusion with BLAKE2s-128 `DKMERKLE:` parent root.
#[no_mangle]
pub unsafe extern "C" fn dk_cabi_fuse_frame_v2(
    left64: *const u8,
    right64: *const u8,
    conflict_threshold: f32,
    out64: *mut u8,
) -> i32 {
    if left64.is_null() || right64.is_null() || out64.is_null() {
        return -1;
    }
    let l = match DKFrameV2::unpack(slice::from_raw_parts(left64, DK_FRAME_V2_SIZE)) {
        Ok(f) => f,
        Err(_) => return -2,
    };
    let r = match DKFrameV2::unpack(slice::from_raw_parts(right64, DK_FRAME_V2_SIZE)) {
        Ok(f) => f,
        Err(_) => return -3,
    };
    let fused = fuse_frames_v2(&l, &r, conflict_threshold);
    slice::from_raw_parts_mut(out64, DK_FRAME_V2_SIZE).copy_from_slice(&fused.pack());
    0
}

/// Correlation-discounted Quorum Fusion (`rho` in [0, 1]) over two 64B DK-v2 frames.
#[no_mangle]
pub unsafe extern "C" fn dk_cabi_correlated_fuse_frame_v2(
    left64: *const u8,
    right64: *const u8,
    rho: f32,
    conflict_threshold: f32,
    out64: *mut u8,
) -> i32 {
    if left64.is_null() || right64.is_null() || out64.is_null() {
        return -1;
    }
    let l = match DKFrameV2::unpack(slice::from_raw_parts(left64, DK_FRAME_V2_SIZE)) {
        Ok(f) => f,
        Err(_) => return -2,
    };
    let r = match DKFrameV2::unpack(slice::from_raw_parts(right64, DK_FRAME_V2_SIZE)) {
        Ok(f) => f,
        Err(_) => return -3,
    };
    let fused = correlated_fuse_frames_v2(&l, &r, rho, conflict_threshold);
    slice::from_raw_parts_mut(out64, DK_FRAME_V2_SIZE).copy_from_slice(&fused.pack());
    0
}

/// Batch 64B fusion (`count` pairs). Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn dk_cabi_fuse_batch_v2(
    left_arr: *const u8,
    right_arr: *const u8,
    count: usize,
    conflict_threshold: f32,
    out_arr: *mut u8,
) -> i32 {
    if left_arr.is_null() || right_arr.is_null() || out_arr.is_null() {
        return -1;
    }
    for i in 0..count {
        let rc = dk_cabi_fuse_frame_v2(
            left_arr.add(i * DK_FRAME_V2_SIZE),
            right_arr.add(i * DK_FRAME_V2_SIZE),
            conflict_threshold,
            out_arr.add(i * DK_FRAME_V2_SIZE),
        );
        if rc != 0 {
            return rc;
        }
    }
    0
}

/// RFC 7693 BLAKE2s-128 digest into `out16`.
#[no_mangle]
pub unsafe extern "C" fn dk_cabi_blake2s_128(data: *const u8, len: usize, out16: *mut u8) -> i32 {
    if out16.is_null() || (len > 0 && data.is_null()) {
        return -1;
    }
    let bytes = if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, len)
    };
    let d = blake2s_128(bytes);
    slice::from_raw_parts_mut(out16, 16).copy_from_slice(&d);
    0
}

/// Deterministic 16-byte `DKSLOT:` fingerprint from UTF-8 slices.
#[no_mangle]
pub unsafe extern "C" fn dk_cabi_slot_fingerprint(
    ns_ptr: *const u8,
    ns_len: usize,
    etype_ptr: *const u8,
    etype_len: usize,
    ekey_ptr: *const u8,
    ekey_len: usize,
    pred_ptr: *const u8,
    pred_len: usize,
    out16: *mut u8,
) -> i32 {
    if out16.is_null() {
        return -1;
    }
    let to_str = |p: *const u8, n: usize| -> Result<&str, i32> {
        if n == 0 {
            return Ok("");
        }
        if p.is_null() {
            return Err(-1);
        }
        std::str::from_utf8(slice::from_raw_parts(p, n)).map_err(|_| -2)
    };
    let (ns, et, ek, pr) = match (
        to_str(ns_ptr, ns_len),
        to_str(etype_ptr, etype_len),
        to_str(ekey_ptr, ekey_len),
        to_str(pred_ptr, pred_len),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
        _ => return -2,
    };
    let fp = slot_fingerprint(ns, et, ek, pr);
    slice::from_raw_parts_mut(out16, 16).copy_from_slice(&fp);
    0
}

/// Strict RFC 8032 Ed25519 signature verification (`verify_strict`). Returns 1 if valid, 0 if invalid, <0 on bad args.
#[no_mangle]
pub unsafe extern "C" fn dk_cabi_ed25519_verify(
    pubkey32: *const u8,
    msg: *const u8,
    msg_len: usize,
    sig64: *const u8,
) -> i32 {
    if pubkey32.is_null() || sig64.is_null() || (msg_len > 0 && msg.is_null()) {
        return -1;
    }
    let pk = slice::from_raw_parts(pubkey32, ED25519_PUBKEY_BYTES);
    let sig = slice::from_raw_parts(sig64, ED25519_SIG_BYTES);
    let m = if msg_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(msg, msg_len)
    };
    if ed25519_verify(pk, m, sig) {
        1
    } else {
        0
    }
}
