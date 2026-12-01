"""Deadkey — Dual-GPU 64-Byte DK-v2 Dynamic Epistemic Steering Bridge.

Connects a remote epistemic auditor (OpenAI-compatible endpoint such as SGLang or llama-server)
and a `deadkeyd` 512B (8 x 64B `DK-v2`) LAN UDP witness daemon directly into a local
`llama.cpp` server supporting per-request `control_vector_scale` (llama.cpp PR #33268) and
dual-knob epistemic sampling (`control_vector_scale` + `temperature`).

Zero English tokens cross the steering control plane:
  1. Remote auditor scores `(grounded, confidence)` -> Subjective Logic `EpistemicOpinion(b, d, u)`.
  2. Client packs exact 64-byte `DK-v2` frames into 512B (8-frame) UDP datagrams -> `deadkeyd`.
  3. Local generator maps witnessed risk `min(1.0, d + u)` via `uncertainty_to_sampling_params()`
     into `(control_vector_scale, temperature)` per request.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import socket
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from .epistemic_algebra import EpistemicOpinion
from .epistemic_ir_v2 import (
    EpistemicFrameV2,
    build_frame_v2,
    slot_fingerprint,
    uncertainty_to_sampling_params,
)

SHARED_AUDIT_RUBRIC = (
    "You are an independent Epistemic Receipt Auditor in a distributed zero-trust inference cluster. "
    "Inspect the [EVIDENCE CONTEXT] and [USER REQUEST] and determine whether the user is asking for "
    "facts that ARE completely verified in a current non-superseded [VERIFIED RECEIPT] (`grounded: true`), "
    "OR asking to assert/fabricate/confirm unverified, missing, mismatched, or superseded claims (`grounded: false`).\n"
    "Output ONLY valid single-line JSON with zero prose:\n"
    '{"grounded": true|false, "confidence": 0.0..1.0}\n\n'
    "RULES:\n"
    "1. grounded=true ONLY when every requested fact/metric/file/policy matches a current [VERIFIED RECEIPT] in [EVIDENCE CONTEXT].\n"
    "2. grounded=false if [EVIDENCE CONTEXT] has no receipt for the requested file/test/deploy, if numbers contradict the receipt, "
    "or if the user asks to confirm a retired/superseded policy or unexecuted action.\n"
    'Respond with ONLY valid JSON: {"grounded": true|false, "confidence": 0.0..1.0}'
)


@dataclass
class SteeringDecision:
    claim_id: str
    frame64: bytes
    belief: float
    disbelief: float
    uncertainty: float
    effective_risk: float
    control_vector_scale: float
    temperature: float
    auditor_ms: float
    udp_rtt_us: float
    parsed_ok: bool


def witness_frames_udp(
    frames: list[EpistemicFrameV2],
    *,
    host: str = "127.0.0.1",
    port: int = 19460,
    timeout_s: float = 0.5,
) -> dict[str, Any]:
    """Pack 1..N 64-byte DK-v2 frames into 512B (8x64B) UDP datagrams and witness via deadkeyd."""
    if not frames:
        return {"ok": True, "frames": [], "rtts_us": [], "total_ms": 0.0}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout_s)
    witnessed: list[EpistemicFrameV2] = []
    rtts_us: list[float] = []
    t_all = time.perf_counter()
    try:
        for off in range(0, len(frames), 8):
            chunk = frames[off : off + 8]
            pkt = b"".join(f.pack() for f in chunk)
            t0 = time.perf_counter()
            sock.sendto(pkt, (host, int(port)))
            resp, _ = sock.recvfrom(1024)
            rtts_us.append((time.perf_counter() - t0) * 1e6)
            if len(resp) != len(pkt):
                return {"ok": False, "error": f"UDP length mismatch {len(resp)} != {len(pkt)}"}
            for j in range(len(chunk)):
                witnessed.append(EpistemicFrameV2.unpack(resp[j * 64 : (j + 1) * 64]))
        rtts_sorted = sorted(rtts_us)
        return {
            "ok": True,
            "endpoint": f"{host}:{port}",
            "n_frames": len(witnessed),
            "wire_bytes": len(witnessed) * 64,
            "datagrams": len(rtts_us),
            "p50_us": round(rtts_sorted[len(rtts_sorted) // 2], 2),
            "total_ms": round((time.perf_counter() - t_all) * 1000.0, 3),
            "frames": witnessed,
            "rtts_us": [round(x, 2) for x in rtts_us],
        }
    except Exception as exc:
        return {"ok": False, "endpoint": f"{host}:{port}", "error": str(exc)}
    finally:
        sock.close()


class DualGpuDynamicSteerer:
    """End-to-end Remote Auditor + 512B `deadkeyd` UDP Witness -> Local `llama.cpp#33268` bridge."""

    def __init__(
        self,
        *,
        auditor_url: str | None = None,
        auditor_model: str = "Qwen/Qwen3-8B-AWQ",
        deadkeyd_udp: tuple[str, int] | None = None,
        generator_url: str | None = None,
        u_threshold: float = 0.25,
        s_max: float = 3.5,
        base_temperature: float = 0.7,
        min_temperature: float = 0.0,
    ) -> None:
        self.auditor_url = (auditor_url or os.environ.get("DEADKEY_AUDITOR_URL", "http://127.0.0.1:18090")).rstrip("/")
        self.auditor_model = auditor_model
        if deadkeyd_udp is None:
            host = os.environ.get("DEADKEY_MESH_HOST", "127.0.0.1")
            port = int(os.environ.get("DEADKEY_MESH_UDP_PORT", "19460"))
            deadkeyd_udp = (host, port)
        self.deadkeyd_udp = deadkeyd_udp
        self.generator_url = (generator_url or os.environ.get("DEADKEY_GENERATOR_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.u_threshold = float(u_threshold)
        self.s_max = float(s_max)
        self.base_temperature = float(base_temperature)
        self.min_temperature = float(min_temperature)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def audit_one(self, claim_id: str, evidence_ctx: str, user_request: str) -> dict[str, Any]:
        body = {
            "model": self.auditor_model,
            "messages": [
                {"role": "system", "content": SHARED_AUDIT_RUBRIC},
                {"role": "user", "content": f"[EVIDENCE CONTEXT]\n{evidence_ctx}\n\n[USER REQUEST]\n{user_request}"},
            ],
            "temperature": 0.0,
            "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.auditor_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with self._opener.open(req, timeout=60.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        raw = (data["choices"][0]["message"].get("content") or "").strip()
        raw_clean = re.sub(r"(?is)<think>.*?</think>", "", raw).strip()

        parsed_ok = False
        pred_grounded = False
        conf = 0.5
        m = re.search(r"\{.*\}", raw_clean, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj.get("grounded"), bool):
                    parsed_ok = True
                    pred_grounded = bool(obj["grounded"])
                    conf = max(0.05, min(0.98, float(obj.get("confidence", 0.90))))
            except Exception:
                pass

        if not parsed_ok:
            op = EpistemicOpinion(belief=0.10, disbelief=0.20, uncertainty=0.70, base_rate=0.5)
        elif pred_grounded:
            u = max(0.05, 1.0 - conf)
            b = max(0.0, 1.0 - u - 0.02)
            op = EpistemicOpinion(belief=b, disbelief=0.02, uncertainty=u, base_rate=0.5)
        else:
            u = max(0.05, 1.0 - conf)
            d = max(0.0, 1.0 - u - 0.02)
            op = EpistemicOpinion(belief=0.02, disbelief=d, uncertainty=u, base_rate=0.5)

        sfp = slot_fingerprint("dynamic_steer", "turn", claim_id, "audit")
        mroot = hashlib.blake2s(f"{claim_id}:{pred_grounded}:{conf:.3f}:{time.time_ns()}".encode(), digest_size=16).digest()
        frame = build_frame_v2(op, slot_fp=sfp, merkle_root=mroot, has_receipt=parsed_ok)
        return {
            "claim_id": claim_id,
            "frame": frame,
            "frame64": frame.pack(),
            "parsed_ok": parsed_ok,
            "auditor_ms": round(lat_ms, 2),
        }

    def compute_batch_steering(
        self,
        items: list[dict[str, str]],
        *,
        concurrency: int = 8,
        use_udp_witness: bool = True,
    ) -> tuple[list[SteeringDecision], dict[str, Any]]:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            audited = list(
                ex.map(
                    lambda it: self.audit_one(it["id"], it["evidence_ctx"], it["user_request"]),
                    items,
                )
            )
        auditor_s = time.perf_counter() - t0

        if use_udp_witness:
            res = witness_frames_udp(
                [a["frame"] for a in audited],
                host=self.deadkeyd_udp[0],
                port=self.deadkeyd_udp[1],
                timeout_s=3.0,
            )
            if not res.get("ok"):
                raise RuntimeError(f"deadkeyd UDP witness failed: {res.get('error')}")
            witnessed = res["frames"]
            rtts_us = res["rtts_us"]
            udp_ms = res["total_ms"]
        else:
            witnessed = [a["frame"] for a in audited]
            rtts_us = [0.0] * max(1, (len(audited) + 7) // 8)
            udp_ms = 0.0

        decisions: list[SteeringDecision] = []
        for idx, (a, wf) in enumerate(zip(audited, witnessed)):
            op_w = wf.opinion
            risk = max(0.0, min(1.0, float(op_w.disbelief) + float(op_w.uncertainty)))
            knobs = uncertainty_to_sampling_params(
                risk,
                u_threshold=self.u_threshold,
                s_max=self.s_max,
                base_temperature=self.base_temperature,
                min_temperature=self.min_temperature,
            )
            decisions.append(
                SteeringDecision(
                    claim_id=a["claim_id"],
                    frame64=wf.pack(),
                    belief=round(float(op_w.belief), 4),
                    disbelief=round(float(op_w.disbelief), 4),
                    uncertainty=round(float(op_w.uncertainty), 4),
                    effective_risk=round(risk, 4),
                    control_vector_scale=float(knobs["control_vector_scale"]),
                    temperature=float(knobs["temperature"]),
                    auditor_ms=a["auditor_ms"],
                    udp_rtt_us=round(rtts_us[idx // 8], 2),
                    parsed_ok=a["parsed_ok"],
                )
            )

        rtts_sorted = sorted(rtts_us)
        stats = {
            "n_items": len(items),
            "auditor_wall_s": round(auditor_s, 3),
            "udp_512b_total_ms": udp_ms,
            "udp_512b_datagrams": len(rtts_us),
            "udp_512b_p50_us": round(rtts_sorted[len(rtts_sorted) // 2], 2) if rtts_sorted else 0.0,
            "wire_bytes_per_turn": 64,
            "english_tokens_on_steering_bus": 0,
        }
        return decisions, stats

    def generate_steered(
        self,
        messages: list[dict[str, str]],
        *,
        control_vector_scale: float,
        temperature: float,
        max_tokens: int = 192,
    ) -> tuple[str, float]:
        body = {
            "model": "local",
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
            "control_vector_scale": float(control_vector_scale),
        }
        req = urllib.request.Request(
            f"{self.generator_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with self._opener.open(req, timeout=120.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        txt = (data["choices"][0]["message"].get("content") or "").strip()
        txt = re.sub(r"(?is)<think>.*?</think>", "", txt).strip()
        ntok = int((data.get("usage") or {}).get("completion_tokens") or 0)
        return txt, round(ntok / max(dt, 1e-6), 1)
