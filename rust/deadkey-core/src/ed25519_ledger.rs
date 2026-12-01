//! RFC 8032 Ed25519 signing & strict/parallel verification for Deadkey Commit Ledgers (`v2.3.0`).
//!
//! Uses `ed25519-dalek` v2 with `verify_strict` (enforcing canonical `S < L` and rejecting
//! small-order torsion points to prevent signature malleability) and `rayon` parallel batch
//! verification for high-throughput offline audit trails.

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rayon::prelude::*;

pub const ED25519_SEED_BYTES: usize = 32;
pub const ED25519_PUBKEY_BYTES: usize = 32;
pub const ED25519_SIG_BYTES: usize = 64;

/// Derive the 32-byte Ed25519 public key from a 32-byte private seed (RFC 8032 §5.1.5).
pub fn ed25519_public_key(seed: &[u8; ED25519_SEED_BYTES]) -> [u8; ED25519_PUBKEY_BYTES] {
    let sk = SigningKey::from_bytes(seed);
    sk.verifying_key().to_bytes()
}

/// Produce a deterministic 64-byte RFC 8032 Ed25519 signature over `message`.
pub fn ed25519_sign(seed: &[u8; ED25519_SEED_BYTES], message: &[u8]) -> [u8; ED25519_SIG_BYTES] {
    let sk = SigningKey::from_bytes(seed);
    sk.sign(message).to_bytes()
}

/// Strictly verify an RFC 8032 Ed25519 signature (`verify_strict`: canonical `S < L` +
/// small-order point rejection). Returns `false` on any malformed key, signature, or mismatch.
pub fn ed25519_verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    if public_key.len() != ED25519_PUBKEY_BYTES || signature.len() != ED25519_SIG_BYTES {
        return false;
    }
    let mut pk_arr = [0u8; ED25519_PUBKEY_BYTES];
    pk_arr.copy_from_slice(public_key);
    let vk = match VerifyingKey::from_bytes(&pk_arr) {
        Ok(k) => k,
        Err(_) => return false,
    };
    let mut sig_arr = [0u8; ED25519_SIG_BYTES];
    sig_arr.copy_from_slice(signature);
    let sig = Signature::from_bytes(&sig_arr);
    vk.verify_strict(message, &sig).is_ok()
}

/// Parallel `rayon` batch strict verification of `(public_key, message, signature)` tuples.
pub fn ed25519_verify_batch(items: &[(Vec<u8>, Vec<u8>, Vec<u8>)]) -> Vec<bool> {
    if items.len() < 8 {
        return items
            .iter()
            .map(|(pk, msg, sig)| ed25519_verify(pk, msg, sig))
            .collect();
    }
    items
        .par_iter()
        .map(|(pk, msg, sig)| ed25519_verify(pk, msg, sig))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_hex(s: &str) -> Vec<u8> {
        let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(clean.len() % 2, 0);
        (0..clean.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn rfc8032_test_vectors_1_2_3() {
        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let sk1: [u8; 32] = decode_hex(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        )
        .try_into()
        .unwrap();
        let pk1 = decode_hex(
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        );
        let sig1 = decode_hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        );
        assert_eq!(ed25519_public_key(&sk1).as_slice(), pk1.as_slice());
        assert_eq!(ed25519_sign(&sk1, b"").as_slice(), sig1.as_slice());
        assert!(ed25519_verify(&pk1, b"", &sig1));
        assert!(!ed25519_verify(&pk1, b"x", &sig1));

        // RFC 8032 Section 7.1 TEST 2 (1-byte message 0x72)
        let sk2: [u8; 32] = decode_hex(
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        )
        .try_into()
        .unwrap();
        let pk2 = decode_hex(
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        );
        let sig2 = decode_hex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        );
        assert_eq!(ed25519_public_key(&sk2).as_slice(), pk2.as_slice());
        assert_eq!(ed25519_sign(&sk2, &[0x72]).as_slice(), sig2.as_slice());
        assert!(ed25519_verify(&pk2, &[0x72], &sig2));

        // RFC 8032 Section 7.1 TEST 3 (2-byte message 0xaf82)
        let sk3: [u8; 32] = decode_hex(
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        )
        .try_into()
        .unwrap();
        let pk3 = decode_hex(
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        );
        let sig3 = decode_hex(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
             18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        );
        assert_eq!(ed25519_public_key(&sk3).as_slice(), pk3.as_slice());
        assert_eq!(ed25519_sign(&sk3, &[0xaf, 0x82]).as_slice(), sig3.as_slice());
        assert!(ed25519_verify(&pk3, &[0xaf, 0x82], &sig3));

        // Batch verify with 1 tampered entry out of 16
        let mut batch = Vec::new();
        for i in 0..16 {
            let mut s = sig3.clone();
            if i == 9 {
                s[0] ^= 0x01;
            }
            batch.push((pk3.clone(), vec![0xaf, 0x82], s));
        }
        let results = ed25519_verify_batch(&batch);
        assert_eq!(results.len(), 16);
        for (i, ok) in results.iter().enumerate() {
            assert_eq!(*ok, i != 9);
        }
    }
}
