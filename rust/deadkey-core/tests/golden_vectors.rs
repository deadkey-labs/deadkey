//! Cross-language bit-exact wire conformance tests for `DK-v2` (64B) against
//! `data/dk_v2_golden_vectors.json` (shared by Python, Rust, C/C++, and Kotlin/Android).

use deadkey_core::{
    blake2s_128, fuse_frames_v2, slot_fingerprint, uncertainty_to_cvec_scale, DKFrameV2,
    EpistemicOpinion, FLAG_CONFLICT, FLAG_CONFORMAL_OK, FLAG_DECAYED, FLAG_HAS_RECEIPT,
    FLAG_MERKLE_LOCKED, FLAG_QUORUM, FLAG_STEER_ACTIVE,
};

fn hex_decode(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

#[test]
fn test_dk_v2_golden_vectors_bit_exact() {
    // Load the exact golden vectors file shipped alongside the repo (zero extra serde dep in deadkey-core)
    let json_text = include_str!("../../../data/dk_v2_golden_vectors.json");
    assert!(json_text.contains("\"schema\": \"deadkey.dk_v2_golden_vectors.v1\""));

    // Extract expected_wire64_hex values in order from the golden file
    let mut expected_hexes: Vec<String> = Vec::new();
    for line in json_text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("\"expected_wire64_hex\": \"") {
            if let Some(val) = rest.strip_suffix("\",") {
                expected_hexes.push(val.to_string());
            }
        }
    }
    assert_eq!(expected_hexes.len(), 5, "Expected 5 golden DK-v2 vectors");

    let cases: Vec<(f32, f32, f32, f32, u64, u16, f32, [&str; 4], &str)> = vec![
        (
            0.90,
            0.05,
            0.05,
            0.50,
            1_796_210_400_000,
            FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED | FLAG_CONFORMAL_OK,
            0.15,
            ["deadkey", "policy", "kv_ttl_seconds", "value"],
            "deadkey:golden:v2:vec01:kv_ttl=300",
        ),
        (
            0.05,
            0.85,
            0.10,
            0.50,
            1_796_210_401_234,
            FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED | FLAG_CONFLICT,
            -0.25,
            ["field_link", "decision", "FL-GOLDEN01", "DENIED"],
            "FL-GOLDEN01:DENIED:deadbeef01234567:randy_android:1796210401234",
        ),
        (
            0.0,
            0.0,
            1.0,
            0.50,
            1_796_210_409_999,
            FLAG_DECAYED | FLAG_STEER_ACTIVE,
            0.50,
            ["arthur", "telemetry", "colossus_5090", "temp_c"],
            "deadkey:golden:v2:vec03:vacuous",
        ),
        (
            0.50,
            0.25,
            0.25,
            0.25,
            0,
            0x01FF,
            -1.0,
            ["android", "strongbox", "s24_ultra", "dsse_gate"],
            "",
        ),
        (
            1.0,
            0.0,
            0.0,
            1.0,
            4_102_444_800_000,
            FLAG_MERKLE_LOCKED | FLAG_QUORUM,
            1.0,
            ["quorum", "witness", "doom_4080", "kv_root"],
            "deadkey:golden:v2:vec05:quorum_commit",
        ),
    ];

    let mut packed_frames: Vec<DKFrameV2> = Vec::new();
    for (idx, (b, d, u, a, ts, flags, tau, slot_t, m_in)) in cases.into_iter().enumerate() {
        let sfp = slot_fingerprint(slot_t[0], slot_t[1], slot_t[2], slot_t[3]);
        let mroot = blake2s_128(m_in.as_bytes());
        let frame = DKFrameV2 {
            opinion: EpistemicOpinion::normalized(b, d, u, a),
            timestamp_ms: ts,
            flags,
            conformal_tau: tau,
            slot_fp: sfp,
            merkle_root: mroot,
        };
        let wire = frame.pack();
        assert_eq!(
            hex_encode(&wire),
            expected_hexes[idx],
            "Vector {} byte mismatch vs golden file",
            idx + 1
        );
        let unp = DKFrameV2::unpack(&wire).expect("unpack valid");
        assert!((unp.opinion.belief - b).abs() < 1e-6);
        assert!((unp.opinion.disbelief - d).abs() < 1e-6);
        assert!((unp.opinion.uncertainty - u).abs() < 1e-6);
        assert_eq!(unp.timestamp_ms, ts);
        assert_eq!(unp.flags, flags);
        packed_frames.push(frame);
    }

    // Verify steering law boundary on VEC-01 (u=0.05 -> 0.0) and VEC-03 (u=1.0 -> 2.4)
    assert_eq!(uncertainty_to_cvec_scale(0.05, 0.25, 2.4), 0.0);
    assert!((uncertainty_to_cvec_scale(1.0, 0.25, 2.4) - 2.4).abs() < 1e-6);

    // Verify VEC-01 x VEC-02 cumulative fusion exact 64-byte match
    let fused = fuse_frames_v2(&packed_frames[0], &packed_frames[1], 0.35);
    let fused_hex = hex_encode(&fused.pack());
    assert!(
        json_text.contains(&format!("\"expected_fused_wire64_hex\": \"{}\"", fused_hex)),
        "Fused VEC-01 x VEC-02 mismatch: got {}",
        fused_hex
    );

    // Verify 512-byte 8-frame UDP datagram exact match
    let mut dgram = Vec::with_capacity(512);
    for f in &packed_frames {
        dgram.extend_from_slice(&f.pack());
    }
    for _ in 0..3 {
        dgram.extend_from_slice(&packed_frames[0].pack());
    }
    assert_eq!(dgram.len(), 512);
    let dgram_hex = hex_encode(&dgram);
    assert!(
        json_text.contains(&format!("\"hex\": \"{}\"", dgram_hex)),
        "512-byte UDP datagram mismatch"
    );
    assert_eq!(hex_decode(&dgram_hex), dgram);
}
