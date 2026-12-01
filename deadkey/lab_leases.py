"""Deadkey — Deterministic TTL GPU & File-Lane Lease Ledger.

Zero-dependency atomic TTL lease manager for multi-agent / multi-GPU local labs:
  - Prevents GPU VRAM collisions (`gpu-0`, `gpu-1`) and overlapping code-lane mutations
    (`lane:kernel`, `lane:memory`, `lane:engines`, `lane:ui`, `lane:public`).
  - Messaging an agent never preempts an active foreign GPU lease; only an explicit human
    `force=True` override releases a foreign lock.
  - Expired TTLs and dead owner OS PIDs are pruned deterministically on read/write.
  - Optional 64-byte `DK-v2` UDP mesh witnessing callback (`witness_fn`) for cluster-wide
    sub-millisecond lease telemetry.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Callable, Optional


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return True
    try:
        if os.name == "nt":
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            ctypes.windll.kernel32.CloseHandle(h)
            return bool(ok) and code.value == 259
        os.kill(pid, 0)
        return True
    except Exception:
        return False


class LabLeaseLedger:
    """Atomic file-backed TTL lease ledger for GPUs and parallel agent file lanes."""

    def __init__(
        self,
        path: str | Path,
        *,
        witness_fn: Optional[Callable[[str, str, str, str, str], dict[str, Any]]] = None,
    ) -> None:
        self.path = Path(path)
        self.witness_fn = witness_fn

    def _load_raw(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8", errors="ignore"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_raw(self, leases: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(leases, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def _prune(leases: dict[str, dict[str, Any]], now: float | None = None) -> dict[str, dict[str, Any]]:
        t = time.time() if now is None else float(now)
        active: dict[str, dict[str, Any]] = {}
        for res, rec in leases.items():
            if not isinstance(rec, dict):
                continue
            exp = float(rec.get("expires_ts") or 0.0)
            if exp <= t:
                continue
            pid = rec.get("pid")
            if pid is not None and not _pid_alive(int(pid)):
                continue
            rec_copy = dict(rec)
            rec_copy["remaining_s"] = round(max(0.0, exp - t), 1)
            active[res] = rec_copy
        return active

    def list_active(self) -> dict[str, dict[str, Any]]:
        raw = self._load_raw()
        active = self._prune(raw)
        if len(active) != len(raw):
            self._save_raw(active)
        return active

    def check(self, resource: str, requester: str) -> dict[str, Any]:
        res_key = resource.strip().lower()
        req = requester.strip().lower()
        active = self.list_active()
        cur = active.get(res_key)
        if cur is None:
            return {"allowed": True, "resource": res_key, "holder": None}
        holder = str(cur.get("owner") or "").lower()
        if holder == req:
            return {"allowed": True, "resource": res_key, "holder": holder, "lease": cur}
        return {
            "allowed": False,
            "resource": res_key,
            "holder": holder,
            "purpose": cur.get("purpose"),
            "remaining_s": cur.get("remaining_s"),
            "lease": cur,
            "error": (
                f"Resource '{res_key}' is currently leased by '{holder}' "
                f"({cur.get('purpose') or 'active job'}, {cur.get('remaining_s')}s remaining)."
            ),
        }

    def acquire(
        self,
        resource: str,
        owner: str,
        purpose: str,
        *,
        ttl_s: float = 900.0,
        pid: Optional[int] = None,
        force: bool = False,
    ) -> dict[str, Any]:
        res_key = resource.strip().lower()
        own = owner.strip().lower()
        if not res_key or not own:
            return {"ok": False, "error": "resource and owner are required"}
        ttl = max(10.0, min(float(ttl_s), 86400.0))
        active = self.list_active()
        cur = active.get(res_key)
        if cur is not None and str(cur.get("owner") or "").lower() != own and not force:
            return {
                "ok": False,
                "conflict": True,
                "resource": res_key,
                "holder": cur.get("owner"),
                "purpose": cur.get("purpose"),
                "remaining_s": cur.get("remaining_s"),
                "error": f"Lease conflict: {res_key} held by {cur.get('owner')} ({cur.get('purpose')}).",
            }
        now = time.time()
        lid = f"LSE-{secrets.token_hex(4).upper()}"
        mesh_res: dict[str, Any] = {"ok": False, "skipped": True}
        if self.witness_fn is not None:
            try:
                mesh_res = self.witness_fn("acquire", res_key, own, purpose, lid)
            except Exception as exc:
                mesh_res = {"ok": False, "error": str(exc)}
        rec = {
            "lease_id": lid,
            "resource": res_key,
            "owner": own,
            "purpose": (purpose or "unspecified")[:240],
            "pid": int(pid) if pid is not None else None,
            "acquired_ts": now,
            "expires_ts": now + ttl,
            "ttl_s": ttl,
            "mesh_witnessed": bool(mesh_res.get("ok")),
            "mesh_rtt_us": mesh_res.get("rtt_us"),
            "wire64_hex": mesh_res.get("wire64_hex"),
        }
        active[res_key] = rec
        self._save_raw(active)
        rec["remaining_s"] = round(ttl, 1)
        return {"ok": True, "lease": rec, "mesh": mesh_res}

    def release(self, resource: str, owner: str, *, force: bool = False) -> dict[str, Any]:
        res_key = resource.strip().lower()
        own = owner.strip().lower()
        active = self.list_active()
        cur = active.get(res_key)
        if cur is None:
            return {"ok": True, "released": False, "resource": res_key, "note": "No active lease"}
        holder = str(cur.get("owner") or "").lower()
        if holder != own and not force:
            return {
                "ok": False,
                "conflict": True,
                "resource": res_key,
                "holder": holder,
                "error": f"Cannot release {res_key}: held by {holder}, not {own} (pass force=True to override).",
            }
        lid = str(cur.get("lease_id") or "LSE-NONE")
        purpose = str(cur.get("purpose") or "")
        del active[res_key]
        self._save_raw(active)
        mesh_res: dict[str, Any] = {"ok": False, "skipped": True}
        if self.witness_fn is not None:
            try:
                mesh_res = self.witness_fn("force_release" if force else "release", res_key, own, purpose, lid)
            except Exception as exc:
                mesh_res = {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "released": True,
            "resource": res_key,
            "previous_holder": holder,
            "forced": bool(force),
            "mesh": mesh_res,
        }
