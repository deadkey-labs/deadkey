/* Deadkey Single-Source C ABI (`deadkey_cabi.dll` / `libdeadkey_cabi.so`)
 * Backed by Rust `deadkey-core` (DK-v2 64B wire, BLAKE2s-128, Ed25519 verify_strict).
 */
#ifndef DEADKEY_CORE_CABI_H
#define DEADKEY_CORE_CABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

uint32_t dk_cabi_abi_version(void);
uint32_t dk_cabi_frame_size(void);

int32_t dk_cabi_pack_frame_v2(
    float belief,
    float disbelief,
    float uncertainty,
    float base_rate,
    uint64_t timestamp_ms,
    uint16_t flags,
    float conformal_tau,
    const uint8_t* slot_fp16,
    const uint8_t* merkle_root16,
    uint8_t* out64
);

int32_t dk_cabi_fuse_frame_v2(
    const uint8_t* left64,
    const uint8_t* right64,
    float conflict_threshold,
    uint8_t* out64
);

int32_t dk_cabi_correlated_fuse_frame_v2(
    const uint8_t* left64,
    const uint8_t* right64,
    float rho,
    float conflict_threshold,
    uint8_t* out64
);

int32_t dk_cabi_fuse_batch_v2(
    const uint8_t* left_arr,
    const uint8_t* right_arr,
    size_t count,
    float conflict_threshold,
    uint8_t* out_arr
);

int32_t dk_cabi_blake2s_128(const uint8_t* data, size_t len, uint8_t* out16);

int32_t dk_cabi_slot_fingerprint(
    const uint8_t* ns_ptr, size_t ns_len,
    const uint8_t* etype_ptr, size_t etype_len,
    const uint8_t* ekey_ptr, size_t ekey_len,
    const uint8_t* pred_ptr, size_t pred_len,
    uint8_t* out16
);

int32_t dk_cabi_ed25519_verify(
    const uint8_t* pubkey32,
    const uint8_t* msg,
    size_t msg_len,
    const uint8_t* sig64
);

#ifdef __cplusplus
}
#endif

#endif /* DEADKEY_CORE_CABI_H */
