//! `deadkeyd` — Standalone Silicon-Native Epistemic Daemon.
//!
//! Runs two concurrent zero-JSON planes inside one single binary:
//!   1. **Direct LAN UDP 64B / 512B (`8 x 64B`) Quorum & Witness Plane** (`--udp-addr 0.0.0.0:19460`):
//!      - Replay-safe `(slot_fp, merkle_root, timestamp_ms)` deduplication
//!      - Off-box `DK-KV` Merkle witness ledger (catches local-root rewrite attacks!)
//!      - Correlation-discounted Jøsang quorum fusion (`rho=0.35`)
//!   2. **`tonic` gRPC Control Plane** (`--grpc-addr 127.0.0.1:19461`):
//!      - `Health`, `FuseFrames`, `WitnessCommit`, `VerifyKv` (parallel `rayon` Tier A/B)

use clap::Parser;
use deadkey_core::{
    correlated_fuse_frames_v2, fuse_frames_v2, native_simd_caps, verify_kv_full, verify_kv_lazy,
    DKFrameV2, DK_FRAME_V2_SIZE, FLAG_CONFLICT, FLAG_QUORUM,
};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use tokio::net::UdpSocket;
use tonic::{transport::Server, Request, Response, Status};

pub mod pb {
    tonic::include_proto!("deadkey.v2");
}

use pb::epistemic_daemon_server::{EpistemicDaemon, EpistemicDaemonServer};
use pb::{
    FuseFramesRequest, FuseFramesResponse, HealthRequest, HealthResponse, VerifyKvRequest,
    VerifyKvResponse, WitnessRequest, WitnessResponse,
};

#[derive(Parser, Debug)]
#[command(name = "deadkeyd", version, about = "Deadkey Epistemic gRPC + 512B UDP Daemon")]
struct Args {
    /// Bind address for tonic gRPC control plane
    #[arg(long, default_value = "127.0.0.1:19461")]
    grpc_addr: SocketAddr,

    /// Bind address for 64B/512B DK-v2 UDP quorum & witness plane
    #[arg(long, default_value = "0.0.0.0:19460")]
    udp_addr: SocketAddr,

    /// Correlation discount rho in [0.0, 1.0] for UDP quorum fusion
    #[arg(long, default_value_t = 0.35)]
    rho: f32,
}

#[derive(Default)]
struct DaemonState {
    udp_packets_rx: AtomicU64,
    udp_dedup_dropped: AtomicU64,
    /// Replay-dedup set keyed by `(slot_fp, merkle_root, timestamp_ms)`
    seen_packets: RwLock<HashSet<([u8; 16], [u8; 16], u64)>>,
    /// Off-box DK-KV Witness Ledger: `slot_fp -> pinned merkle_root`
    witness_roots: RwLock<HashMap<[u8; 16], [u8; 16]>>,
    /// Latest fused quorum frame per `slot_fp`
    quorum_latest: RwLock<HashMap<[u8; 16], DKFrameV2>>,
    rho: f32,
}

impl DaemonState {
    fn new(rho: f32) -> Self {
        Self {
            rho,
            ..Default::default()
        }
    }

    fn process_witness(&self, frame: &DKFrameV2) -> (bool, bool, [u8; 16]) {
        let mut ledger = self.witness_roots.write().unwrap();
        if let Some(&pinned) = ledger.get(&frame.slot_fp) {
            if pinned != frame.merkle_root {
                return (false, true, pinned);
            }
            return (true, false, pinned);
        }
        ledger.insert(frame.slot_fp, frame.merkle_root);
        (true, false, frame.merkle_root)
    }

    fn process_udp_frame(&self, frame: DKFrameV2) -> DKFrameV2 {
        let dedup_key = (frame.slot_fp, frame.merkle_root, frame.timestamp_ms);
        {
            let mut seen = self.seen_packets.write().unwrap();
            if !seen.insert(dedup_key) {
                self.udp_dedup_dropped.fetch_add(1, Ordering::Relaxed);
                let latest = self.quorum_latest.read().unwrap();
                if let Some(&prev) = latest.get(&frame.slot_fp) {
                    return prev;
                }
            }
            if seen.len() > 65_536 {
                seen.clear();
            }
        }

        let (_accepted, conflict, _pinned) = self.process_witness(&frame);
        let mut out = frame;
        if conflict {
            out.flags |= FLAG_CONFLICT | FLAG_QUORUM;
            out.opinion = deadkey_core::EpistemicOpinion::normalized(0.0, 0.92, 0.08, 0.5);
            return out;
        }

        let mut latest = self.quorum_latest.write().unwrap();
        let fused = if let Some(&prev) = latest.get(&frame.slot_fp) {
            correlated_fuse_frames_v2(&prev, &frame, self.rho, 0.35)
        } else {
            let mut f = frame;
            f.flags |= FLAG_QUORUM;
            f
        };
        latest.insert(frame.slot_fp, fused);
        fused
    }
}

struct GrpcService {
    state: Arc<DaemonState>,
}

#[tonic::async_trait]
impl EpistemicDaemon for GrpcService {
    async fn health(
        &self,
        _request: Request<HealthRequest>,
    ) -> Result<Response<HealthResponse>, Status> {
        let witness_entries = self.state.witness_roots.read().unwrap().len() as u64;
        Ok(Response::new(HealthResponse {
            ok: true,
            version: env!("CARGO_PKG_VERSION").to_string(),
            simd_caps: native_simd_caps().to_string(),
            udp_packets_rx: self.state.udp_packets_rx.load(Ordering::Relaxed),
            udp_dedup_dropped: self.state.udp_dedup_dropped.load(Ordering::Relaxed),
            witness_entries,
        }))
    }

    async fn fuse_frames(
        &self,
        request: Request<FuseFramesRequest>,
    ) -> Result<Response<FuseFramesResponse>, Status> {
        let req = request.into_inner();
        let left = DKFrameV2::unpack(&req.left_frame64)
            .map_err(|e| Status::invalid_argument(format!("left_frame64: {e}")))?;
        let right = DKFrameV2::unpack(&req.right_frame64)
            .map_err(|e| Status::invalid_argument(format!("right_frame64: {e}")))?;
        let fused = if req.rho > 0.0 {
            correlated_fuse_frames_v2(&left, &right, req.rho, 0.35)
        } else {
            fuse_frames_v2(&left, &right, 0.35)
        };
        Ok(Response::new(FuseFramesResponse {
            fused_frame64: fused.pack().to_vec(),
            belief: fused.opinion.belief,
            disbelief: fused.opinion.disbelief,
            uncertainty: fused.opinion.uncertainty,
            conflict: (fused.flags & FLAG_CONFLICT) != 0,
        }))
    }

    async fn witness_commit(
        &self,
        request: Request<WitnessRequest>,
    ) -> Result<Response<WitnessResponse>, Status> {
        let req = request.into_inner();
        let frame = DKFrameV2::unpack(&req.frame64)
            .map_err(|e| Status::invalid_argument(format!("frame64: {e}")))?;
        let (accepted, conflict, expected) = self.state.process_witness(&frame);
        Ok(Response::new(WitnessResponse {
            accepted,
            conflict_detected: conflict,
            decision: if conflict {
                "CONFLICT_ESCALATE".to_string()
            } else {
                "COMMIT".to_string()
            },
            expected_merkle_root: expected.to_vec(),
            observed_merkle_root: frame.merkle_root.to_vec(),
        }))
    }

    async fn verify_kv(
        &self,
        request: Request<VerifyKvRequest>,
    ) -> Result<Response<VerifyKvResponse>, Status> {
        let req = request.into_inner();
        let mfp = if req.expected_model_fp.len() == 16 {
            let mut a = [0u8; 16];
            a.copy_from_slice(&req.expected_model_fp);
            Some(a)
        } else {
            None
        };
        let ep = if req.expected_epoch_fp.len() == 16 {
            let mut a = [0u8; 16];
            a.copy_from_slice(&req.expected_epoch_fp);
            Some(a)
        } else {
            None
        };
        let key = req.secret_key;
        let kv_p = req.kv_path;
        let sc_p = req.sidecar_path;
        let full = req.full_audit;
        let spots = if req.spot_chunks == 0 {
            4
        } else {
            req.spot_chunks
        };

        let res = tokio::task::spawn_blocking(move || {
            if full {
                verify_kv_full(
                    Path::new(&kv_p),
                    Path::new(&sc_p),
                    mfp,
                    ep,
                    None,
                    None,
                    0,
                    &key,
                    0,
                )
            } else {
                verify_kv_lazy(
                    Path::new(&kv_p),
                    Path::new(&sc_p),
                    mfp,
                    ep,
                    None,
                    spots,
                    1,
                    None,
                    0,
                    &key,
                )
            }
        })
        .await
        .map_err(|e| Status::internal(format!("join error: {e}")))?;

        Ok(Response::new(VerifyKvResponse {
            status: res.status,
            ok: res.status == 0,
            chunk_count: res.chunk_count,
            chunks_verified: res.chunks_verified,
            first_bad_chunk: res.first_bad_chunk,
            elapsed_ms: res.elapsed_ms,
            throughput_gb_s: res.throughput_gb_s,
            merkle_root: res.merkle_root.to_vec(),
            frame64: res.frame.pack().to_vec(),
        }))
    }
}

async fn run_udp_quorum_loop(addr: SocketAddr, state: Arc<DaemonState>) -> std::io::Result<()> {
    let sock = UdpSocket::bind(addr).await?;
    println!("[deadkeyd] UDP 64B/512B DK-v2 Quorum listening on {addr} (rho={})", state.rho);
    let mut buf = [0u8; 1024];
    loop {
        let (n, peer) = sock.recv_from(&mut buf).await?;
        if n == 0 || n % DK_FRAME_V2_SIZE != 0 || n > 512 {
            continue;
        }
        state.udp_packets_rx.fetch_add(1, Ordering::Relaxed);
        let n_frames = n / DK_FRAME_V2_SIZE;
        let mut resp = vec![0u8; n];
        let mut valid_all = true;
        for i in 0..n_frames {
            let off = i * DK_FRAME_V2_SIZE;
            if let Ok(fr) = DKFrameV2::unpack(&buf[off..off + DK_FRAME_V2_SIZE]) {
                let out = state.process_udp_frame(fr);
                resp[off..off + DK_FRAME_V2_SIZE].copy_from_slice(&out.pack());
            } else {
                valid_all = false;
                break;
            }
        }
        if valid_all {
            let _ = sock.send_to(&resp, peer).await;
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let state = Arc::new(DaemonState::new(args.rho));

    let udp_state = Arc::clone(&state);
    let udp_addr = args.udp_addr;
    tokio::spawn(async move {
        if let Err(e) = run_udp_quorum_loop(udp_addr, udp_state).await {
            eprintln!("[deadkeyd] UDP loop error: {e}");
        }
    });

    println!(
        "[deadkeyd] gRPC deadkey.v2.EpistemicDaemon listening on {} (simd={})",
        args.grpc_addr,
        native_simd_caps()
    );
    let svc = GrpcService { state };
    Server::builder()
        .add_service(EpistemicDaemonServer::new(svc))
        .serve_with_shutdown(args.grpc_addr, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
