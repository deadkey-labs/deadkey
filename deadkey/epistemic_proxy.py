"""Model-Agnostic OpenAI-Compatible Epistemic & Bi-Temporal Memory Sidecar Proxy.

Drop-in `0 MiB` GPU VRAM epistemic verification + bi-temporal memory sidecar for:
  - Self-hosted NVIDIA NIM containers (`--provider nvidia_nim_local`, `:8000`)
  - NVIDIA TensorRT-LLM (`trtllm-serve`, `--provider tensorrt_llm`, `:8000`)
  - NVIDIA NIM Cloud / API Catalog (`--provider nvidia_nim_cloud`, `NVIDIA_API_KEY`)
  - llama.cpp, vLLM, Ollama, or any OpenAI-compatible inference backend

  Client -> Deadkey Sidecar (:8788) -> NVIDIA NIM / TensorRT-LLM / llama.cpp
              ├── Injects active bi-temporal memories + Subjective Logic (b,d,u,a) (0 MiB VRAM)
              ├── Audits outputs via Disk-Equals-Truth EpistemicCommitGate (0.01 ms)
              └── Emits `x_epistemic_audit` + 28-byte binary `DK` wire header (`X-Deadkey-Wire-Hex`)

Usage:
  deadkey-proxy --provider nvidia_nim_local --port 8788 --db ./data/memory.db
  deadkey-proxy --provider tensorrt_llm --upstream http://127.0.0.1:8000 --port 8788
  deadkey-proxy --provider nvidia_nim_cloud --default-model nvidia/llama-3.3-nemotron-super-49b-v1
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .commit_ledger import CommitLedger, Ed25519Keypair
from .epistemic_algebra import EpistemicOpinion, evaluate_commit
from .epistemic_gate import EpistemicCommitGate
from .memory_store import MemoryStore
from .semantic_critic import SemanticEpistemicCritic, evaluate_hybrid
from .tool_router import EVIDENCE_GATE_RX, TurnLane

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "upstream": "http://127.0.0.1:11455",
        "api_key_env": "",
    },
    "llama_cpp": {
        "upstream": "http://127.0.0.1:11455",
        "api_key_env": "",
    },
    "nvidia_nim_local": {
        "upstream": "http://127.0.0.1:8000",
        "api_key_env": "",
    },
    "tensorrt_llm": {
        "upstream": "http://127.0.0.1:8000",
        "api_key_env": "",
    },
    "nvidia_nim_cloud": {
        "upstream": "https://integrate.api.nvidia.com",
        "api_key_env": "NVIDIA_API_KEY",
    },
    "vllm": {
        "upstream": "http://127.0.0.1:8000",
        "api_key_env": "",
    },
}


def resolve_provider_config(
    provider: str = "openai",
    upstream_url: str | None = None,
    api_key_env: str | None = None,
) -> tuple[str, str, str]:
    key = (provider or "openai").strip().lower()
    if key not in PROVIDER_PRESETS:
        raise ValueError(f"Unknown provider '{provider}'. Supported: {', '.join(sorted(PROVIDER_PRESETS))}")
    preset = PROVIDER_PRESETS[key]
    resolved_upstream = (upstream_url or preset["upstream"]).rstrip("/")
    resolved_env = preset["api_key_env"] if api_key_env is None else api_key_env
    return key, resolved_upstream, resolved_env


class EpistemicProxyRuntime:
    def __init__(
        self,
        *,
        upstream_url: str | None = None,
        db_path: Path,
        provider: str = "openai",
        api_key_env: str | None = None,
        default_model: str = "",
        recall_k: int = 3,
        semantic_critic: bool = False,
        critic_url: str | None = None,
        audit_ledger_path: Path | None = None,
        audit_key_path: Path | None = None,
    ):
        self.provider, self.upstream_url, self.api_key_env = resolve_provider_config(
            provider=provider,
            upstream_url=upstream_url,
            api_key_env=api_key_env,
        )
        self.default_model = (default_model or "").strip()
        self.store = MemoryStore(db_path)
        self.gate = EpistemicCommitGate()
        self.recall_k = recall_k
        self.critic = (
            SemanticEpistemicCritic(base_url=(critic_url or self.upstream_url))
            if semantic_critic
            else None
        )
        self.audit_ledger: CommitLedger | None = CommitLedger(audit_ledger_path) if audit_ledger_path else None
        self.audit_keypair: Ed25519Keypair | None = None
        if self.audit_ledger is not None:
            if audit_key_path and Path(audit_key_path).is_file():
                self.audit_keypair = Ed25519Keypair.load_private(audit_key_path)
            else:
                self.audit_keypair = Ed25519Keypair.generate()
                if audit_key_path:
                    self.audit_keypair.save_private(audit_key_path)
                    self.audit_keypair.save_public(str(audit_key_path).replace(".key.json", ".pub.json"))

    def close(self) -> None:
        self.store.close()

    def _resolve_auth_header(self, incoming_auth: str = "") -> str:
        if incoming_auth and incoming_auth.strip():
            return incoming_auth.strip()
        if self.api_key_env:
            token = os.environ.get(self.api_key_env, "").strip()
            if token:
                return f"Bearer {token}"
        return ""

    def proxy_chat_completions(self, payload: dict[str, Any], auth_header: str = "") -> tuple[int, dict[str, Any]]:
        messages = list(payload.get("messages") or [])
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    last_user = c.strip()
                    break

        # 1. Bi-temporal valid-time memory injection (0 MiB GPU VRAM)
        hits = self.store.recall(last_user, k=self.recall_k) if last_user else []
        recalled_opinions: list[dict[str, Any]] = []
        if hits:
            mem_lines: list[str] = []
            for h in hits:
                op = self.store.get_opinion(h.id)
                if isinstance(op, dict):
                    recalled_opinions.append({"id": h.id, **op})
                    tag = f"b={op.get('belief', 0.0):.2f},u={op.get('uncertainty', 1.0):.2f}"
                else:
                    tag = h.status
                mem_lines.append(f"- [{h.id} · {h.status} · {h.valid_from} · {tag}] {h.text}")
            injected = {
                "role": "system",
                "content": (
                    "[Verified Bi-Temporal Memory (active valid-time records only)]\n"
                    + "\n".join(mem_lines)
                    + "\nRule: Follow Disk-Equals-Truth strictly. Never invent file sizes, line counts, or tool actions."
                ),
            }
            messages = [injected] + messages

        fwd = dict(payload)
        fwd["messages"] = messages
        fwd["stream"] = False  # Buffered audit ensures verified-before-commit parity
        if self.default_model and (not fwd.get("model") or str(fwd.get("model")) in ("default", "local-model")):
            fwd["model"] = self.default_model

        headers = {"Content-Type": "application/json"}
        eff_auth = self._resolve_auth_header(auth_header)
        if eff_auth:
            headers["Authorization"] = eff_auth

        req = urllib.request.Request(
            f"{self.upstream_url}/v1/chat/completions",
            data=json.dumps(fwd).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            status = resp.status
            data = json.loads(resp.read().decode("utf-8", errors="replace"))

        # 2. Disk-Equals-Truth Epistemic Commit Gate audit + 28-byte binary DK wire packet
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            draft = msg.get("content") or ""
            has_tool_calls = bool(msg.get("tool_calls"))
            if draft and not has_tool_calls:
                lane = TurnLane.EVIDENCE_GATED if EVIDENCE_GATE_RX.search(last_user) else TurnLane.FAST_CONVERSATIONAL
                active_mems = [h.text for h in hits]
                verdict, cv = evaluate_hybrid(
                    self.gate,
                    self.critic,
                    user_text=last_user,
                    draft_reply=draft,
                    lane=lane,
                    receipts=[],
                    active_memories=active_mems,
                    attempt=2,
                    max_attempts=2,
                )
                msg["content"] = verdict.cleaned_text
                gate_op = (
                    EpistemicOpinion.from_evidence(positive=8.0 if hits else 2.0, negative=0.0)
                    if verdict.passed
                    else EpistemicOpinion.from_evidence(positive=0.0, negative=10.0)
                )
                wire_hex = gate_op.pack_wire().hex()
                latch_ev = evaluate_commit([gate_op])
                data["x_epistemic_audit"] = {
                    "provider": self.provider,
                    "vram_overhead_mib": 0,
                    "passed": verdict.passed,
                    "action": verdict.action,
                    "lane": lane.value,
                    "violations": verdict.violations,
                    "recalled_ids": [h.id for h in hits],
                    "opinion": {
                        "belief": round(gate_op.belief, 4),
                        "disbelief": round(gate_op.disbelief, 4),
                        "uncertainty": round(gate_op.uncertainty, 4),
                        "base_rate": round(gate_op.base_rate, 4),
                        "decision": latch_ev.decision,
                    },
                    "opinion_wire_hex": wire_hex,
                    "opinion_wire_bytes": 28,
                    "semantic_critic": {
                        "enabled": self.critic is not None,
                        "invoked": cv.invoked,
                        "grounded": cv.grounded,
                        "violation_type": cv.violation_type,
                        "elapsed_ms": cv.elapsed_ms,
                    },
                }
                if self.audit_ledger is not None and self.audit_keypair is not None:
                    led_entry = self.audit_ledger.append(
                        self.audit_keypair,
                        action="proxy_chat_audit",
                        target=str(fwd.get("model") or self.provider),
                        decision="COMMIT" if verdict.passed else "REFUSE",
                        opinion={
                            "b": round(gate_op.belief, 4),
                            "d": round(gate_op.disbelief, 4),
                            "u": round(gate_op.uncertainty, 4),
                            "a": round(gate_op.base_rate, 4),
                        },
                        metadata={
                            "provider": self.provider,
                            "lane": lane.value,
                            "violations": verdict.violations,
                            "recalled_ids": [h.id for h in hits],
                        },
                    )
                    data["x_epistemic_audit"]["ed25519_ledger"] = {
                        "seq": led_entry["seq"],
                        "entry_hash": led_entry["entry_hash"],
                        "key_id": led_entry["key_id"],
                    }
        return status, data


def create_proxy_server(rt: EpistemicProxyRuntime, host: str = "127.0.0.1", port: int = 8788) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(
            self,
            obj: dict[str, Any],
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Deadkey-Provider", rt.provider)
            for hk, hv in (extra_headers or {}).items():
                self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json({
                    "ok": True,
                    "proxy": "deadkey-epistemic-proxy",
                    "provider": rt.provider,
                    "upstream": rt.upstream_url,
                    "vram_overhead_mib": 0,
                    "wire_protocol": "DK-v1-28B",
                    "memory_stats": rt.store.stats(),
                })
                return
            if self.path == "/v1/models":
                try:
                    headers = {}
                    eff_auth = rt._resolve_auth_header(self.headers.get("Authorization") or "")
                    if eff_auth:
                        headers["Authorization"] = eff_auth
                    req = urllib.request.Request(f"{rt.upstream_url}/v1/models", headers=headers)
                    with urllib.request.urlopen(req, timeout=5) as r:
                        self._send_json(json.loads(r.read().decode("utf-8", errors="replace")), r.status)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 502)
                return
            self._send_json({"error": f"Not found: {self.path}"}, 404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json({"error": f"Unsupported endpoint: {self.path}"}, 404)
                return
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0 or n > 25 * 1024 * 1024:
                self._send_json({"error": "Invalid Content-Length"}, 400)
                return
            payload = json.loads(self.rfile.read(n).decode("utf-8", errors="replace"))
            try:
                status, data = rt.proxy_chat_completions(payload, auth_header=self.headers.get("Authorization") or "")
                audit = data.get("x_epistemic_audit") or {}
                x_hdrs: dict[str, str] = {}
                if "passed" in audit:
                    x_hdrs["X-Deadkey-Gate-Passed"] = str(bool(audit["passed"])).lower()
                if audit.get("opinion_wire_hex"):
                    x_hdrs["X-Deadkey-Wire-Hex"] = str(audit["opinion_wire_hex"])
                if isinstance(audit.get("ed25519_ledger"), dict) and audit["ed25519_ledger"].get("entry_hash"):
                    x_hdrs["X-Deadkey-Audit-Hash"] = str(audit["ed25519_ledger"]["entry_hash"])
                self._send_json(data, status, extra_headers=x_hdrs)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 502)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Deadkey 0-VRAM Epistemic & Bi-Temporal Memory Sidecar for NVIDIA NIM, TensorRT-LLM, and OpenAI backends"
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument(
        "--provider",
        default="openai",
        choices=sorted(PROVIDER_PRESETS.keys()),
        help="Upstream provider preset (nvidia_nim_local | nvidia_nim_cloud | tensorrt_llm | vllm | llama_cpp | openai)",
    )
    ap.add_argument("--upstream", default=None, help="Override upstream OpenAI-compatible base URL")
    ap.add_argument("--api-key-env", default=None, help="Environment variable holding Bearer token (default NVIDIA_API_KEY for nvidia_nim_cloud)")
    ap.add_argument(
        "--allow-remote-api-key",
        action="store_true",
        help="Explicitly allow binding to a non-loopback host while server-side API-key injection is enabled (unsafe on untrusted networks)",
    )
    ap.add_argument("--default-model", default="", help="Fallback upstream model name when client omits model")
    ap.add_argument("--db", default="./cartridges/default/data/memory.db")
    ap.add_argument("--semantic-critic", action="store_true", help="Enable Tier 2 local Semantic Epistemic Critic")
    ap.add_argument("--critic-url", default=None, help="Optional separate OpenAI-compatible URL for Tier 2 critic")
    ap.add_argument("--audit-ledger", default=None, help="Optional .jsonl path to append Ed25519-signed commit audit entries")
    ap.add_argument("--audit-key", default=None, help="Optional Ed25519 private key (.key.json) for signing audit entries")
    args = ap.parse_args()

    _prov, _up, eff_env = resolve_provider_config(
        provider=args.provider,
        upstream_url=args.upstream,
        api_key_env=args.api_key_env,
    )
    is_loopback = str(args.host).strip().lower() in ("127.0.0.1", "localhost", "::1")
    if eff_env and not is_loopback and not args.allow_remote_api_key:
        raise SystemExit(
            f"[deadkey-sidecar] REFUSED: binding to non-loopback host '{args.host}' while server-side "
            f"API key injection ({eff_env}) is enabled allows unauthenticated network callers to spend your quota. "
            "Use --host 127.0.0.1 (default) or pass --allow-remote-api-key if behind an authenticated reverse proxy."
        )

    rt = EpistemicProxyRuntime(
        upstream_url=args.upstream,
        db_path=Path(args.db),
        provider=args.provider,
        api_key_env=args.api_key_env,
        default_model=args.default_model,
        semantic_critic=bool(args.semantic_critic),
        critic_url=args.critic_url,
        audit_ledger_path=Path(args.audit_ledger) if args.audit_ledger else None,
        audit_key_path=Path(args.audit_key) if args.audit_key else None,
    )
    srv = create_proxy_server(rt, host=args.host, port=args.port)
    print(
        f"[deadkey-sidecar] provider={rt.provider} listening on http://{args.host}:{args.port}/v1 -> {rt.upstream_url} (0 MiB GPU VRAM)",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        rt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
