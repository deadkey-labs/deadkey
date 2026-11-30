//! Live gRPC + 512B UDP probe client for `deadkeyd`.

use clap::Parser;
use deadkey_core::{
    blake2s_128, slot_fingerprint, DKFrameV2, EpistemicOpinion, FLAG_HAS_RECEIPT,
    FLAG_MERKLE_LOCKED,
};
use std::net::SocketAddr;
use std::time::Instant;
use tokio::net::UdpSocket;

pub mod pb {
    tonic::include_proto!("deadkey.v2");
}

use pb::epistemic_daemon_client::EpistemicDaemonClient;
use pb::{FuseFramesRequest, HealthRequest, VerifyKvRequest, WitnessRequest};

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:19461")]
    grpc_url: String,
    #[arg(long, default_value = "127.0.0.1:19460")]
    udp_addr: SocketAddr,
    #[arg(long)]
    kv_path: Option<String>,
    #[arg(long)]
    sidecar_path: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let mut client = EpistemicDaemonClient::connect(args.grpc_url.clone()).await?;

    // 1. gRPC Health
    let h = client.health(HealthRequest {}).await?.into_inner();
    assert!(h.ok);

    // 2. gRPC FuseFrames (correlated rho=0.35)
    let sfp = slot_fingerprint("deadkeyd", "probe", "slot0", "quorum");
    let mr1 = blake2s_128(b"kv_merkle_root_valid");
    let f1 = DKFrameV2 {
        opinion: EpistemicOpinion::from_evidence(6.0, 0.0, 0.5, 2.0),
        timestamp_ms: 1_795_999_100_000,
        flags: FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED,
        conformal_tau: 0.2,
        slot_fp: sfp,
        merkle_root: mr1,
    };
    let f2 = DKFrameV2 {
        opinion: EpistemicOpinion::from_evidence(5.0, 0.0, 0.5, 2.0),
        timestamp_ms: 1_795_999_100_050,
        flags: FLAG_HAS_RECEIPT | FLAG_MERKLE_LOCKED,
        conformal_tau: 0.2,
        slot_fp: sfp,
        merkle_root: mr1,
    };
    let fuse_res = client
        .fuse_frames(FuseFramesRequest {
            left_frame64: f1.pack().to_vec(),
            right_frame64: f2.pack().to_vec(),
            rho: 0.35,
        })
        .await?
        .into_inner();
    assert_eq!(fuse_res.fused_frame64.len(), 64);
    assert!(!fuse_res.conflict);

    // 3. gRPC Off-Box WitnessCommit: valid COMMIT then forged local-root rewrite -> CONFLICT_ESCALATE!
    let w_ok = client
        .witness_commit(WitnessRequest {
            frame64: f1.pack().to_vec(),
        })
        .await?
        .into_inner();
    assert!(w_ok.accepted && !w_ok.conflict_detected && w_ok.decision == "COMMIT");

    let mut f_forged = f1;
    f_forged.merkle_root = blake2s_128(b"forged_local_rewrite_root");
    let w_bad = client
        .witness_commit(WitnessRequest {
            frame64: f_forged.pack().to_vec(),
        })
        .await?
        .into_inner();
    assert!(!w_bad.accepted && w_bad.conflict_detected && w_bad.decision == "CONFLICT_ESCALATE");

    // 4. Direct 512B (8x64B) UDP Quorum + Replay Dedup (send 10x identical burst)
    let sock = UdpSocket::bind("0.0.0.0:0").await?;
    let mut burst = Vec::with_capacity(512);
    for _ in 0..8 {
        burst.extend_from_slice(&f1.pack());
    }
    let mut rtts_us = Vec::new();
    let mut rx_buf = [0u8; 1024];
    for _ in 0..20 {
        let t0 = Instant::now();
        sock.send_to(&burst, args.udp_addr).await?;
        let (n, _) = sock.recv_from(&mut rx_buf).await?;
        assert_eq!(n, 512);
        rtts_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    rtts_us.sort_by(|a, b| a.total_cmp(b));
    let udp_p50_us = rtts_us[rtts_us.len() / 2];

    // 5. Optional gRPC VerifyKv
    let mut kv_ok = true;
    let mut kv_ms = 0.0;
    if let (Some(kp), Some(sp)) = (args.kv_path, args.sidecar_path) {
        let vr = client
            .verify_kv(VerifyKvRequest {
                kv_path: kp,
                sidecar_path: sp,
                full_audit: false,
                spot_chunks: 4,
                expected_model_fp: vec![],
                expected_epoch_fp: vec![],
                secret_key: vec![],
            })
            .await?
            .into_inner();
        kv_ok = vr.ok;
        kv_ms = vr.elapsed_ms;
    }

    let h2 = client.health(HealthRequest {}).await?.into_inner();
    println!(
        "{{\"ok\":true,\"version\":\"{}\",\"simd_caps\":\"{}\",\"fused_b\":{:.4},\"fused_u\":{:.4},\"witness_valid\":\"{}\",\"witness_forged\":\"{}\",\"udp_512b_p50_us\":{:.2},\"udp_rx\":{},\"udp_dedup_dropped\":{},\"kv_ok\":{},\"kv_ms\":{:.3}}}",
        h2.version,
        h2.simd_caps,
        fuse_res.belief,
        fuse_res.uncertainty,
        w_ok.decision,
        w_bad.decision,
        udp_p50_us,
        h2.udp_packets_rx,
        h2.udp_dedup_dropped,
        kv_ok,
        kv_ms
    );
    Ok(())
}
