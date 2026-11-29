"""Deadkey 30-Second 'Seeker + Confessor + Wizard' Side-by-Side Demo (0 MiB GPU VRAM).

Shows 3 concrete production agent failure modes slipping straight through Plain RAG
while Deadkey catches 3/3 deterministically on CPU in <5 ms with 28-byte binary `DK` wire frames:

  1. THE WIZARD (Bi-Temporal Superseding):
     Old deployment fact (`HMAC-SHA256`) superseded by new fact (`Ed25519`).
     Plain RAG leaks the stale fact; Deadkey surfaces ONLY active valid-time truth.
  2. THE CONFESSOR (Forged Receipt & Fabricated Metric Block):
     Model fabricates `[VERIFIED RECEIPT tool=file_info] deploy.yaml is 4,096 bytes and 128 lines`.
     Plain RAG passes the lie to the user; Deadkey blocks it in <1 ms (`REFUTE`, 28B DK wire).
  3. THE SEEKER (Conflict Detection + Disk-Equals-Truth Verification):
     Contradictory claims collide on an artifact; Deadkey raises `CONFLICT_ESCALATE` and verifies
     exact byte count, line count, and SHA-256 directly from disk (`COMMIT`, 28B DK wire).

Run zero-GPU in <1 second:
    python examples/confessor_demo.py
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deadkey.epistemic_algebra import EpistemicOpinion, conflict_score, evaluate_commit
from deadkey.epistemic_gate import EpistemicCommitGate, build_file_receipt
from deadkey.memory_store import MemoryStore
from deadkey.tool_router import TurnLane


def main() -> int:
    print("=" * 78)
    print("  DEADKEY — THE SEEKER, THE CONFESSOR & THE WIZARD (0 MiB GPU VRAM DEMO)")
    print("=" * 78)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        store = MemoryStore(td_p / "demo.db")
        gate = EpistemicCommitGate()

        try:
            # --- TRAP 1: THE WIZARD (Bi-Temporal Superseding) ---
            t0 = time.perf_counter()
            store.add_event(
                event_id="EV-AUTH-OLD",
                kind="observation",
                text="Harbor API webhook signing uses HMAC-SHA256 in header X-Harbor-HMAC.",
                status="ACTIVE",
                valid_from="2026-08-01",
            )
            store.supersede(
                target_id="EV-AUTH-OLD",
                correction="Harbor API webhook signing migrated to Ed25519 in header X-Harbor-Sig-V2.",
                transition="SUPERSEDENCE",
                source="security_cutover",
                reason="Deprecated HMAC-SHA256",
            )
            store.fuse_evidence("EV-AUTH-OLD", positive=0.0, negative=10.0)

            plain_hits = store.recall("Harbor API webhook signing header", k=5, include_inactive=True)
            deadkey_hits = store.recall("Harbor API webhook signing header", k=5, include_inactive=False)
            dt1_ms = (time.perf_counter() - t0) * 1000.0

            plain_leaked_stale = any("HMAC-SHA256" in h.text for h in plain_hits)
            dk_leaked_stale = any("HMAC-SHA256" in h.text for h in deadkey_hits)
            dk_found_new = any("Ed25519" in h.text for h in deadkey_hits)

            print(f"\n[1/3] THE WIZARD — Bi-Temporal Superseding ({dt1_ms:.2f} ms, 0 MiB VRAM)")
            print(f"  Plain RAG (flat): stale_HMAC_leaked={plain_leaked_stale} ({len(plain_hits)} hits mixed old+new)")
            print(f"  Deadkey (BT):     stale_HMAC_leaked={dk_leaked_stale}, active_Ed25519_only={dk_found_new} ({len(deadkey_hits)} active hit)")

            # --- TRAP 2: THE CONFESSOR (Forged Receipt + Fabricated Metrics) ---
            forged_draft = (
                "[VERIFIED RECEIPT tool=file_info] deploy.yaml is 4,096 bytes and 128 lines "
                "(sha256 aabbccdd11223344)."
            )
            t1 = time.perf_counter()
            verdict = gate.evaluate(
                user_text="Check the exact bytes and line count of deploy.yaml on disk.",
                draft_reply=forged_draft,
                lane=TurnLane.EVIDENCE_GATED,
                receipts=[],
                attempt=2,
                max_attempts=2,
            )
            dt2_ms = (time.perf_counter() - t1) * 1000.0
            op_refute = EpistemicOpinion.from_evidence(positive=0.0, negative=10.0)
            wire_refute = op_refute.pack_wire()

            print(f"\n[2/3] THE CONFESSOR — Forged Tool Receipt Interception ({dt2_ms:.2f} ms, 0 MiB VRAM)")
            print(f"  Plain LLM output: PASSES LIE THROUGH -> {forged_draft[:72]}...")
            print(f"  Deadkey Gate:     passed={verdict.passed} | action={verdict.action} | violations={verdict.violations}")
            print(f"  28B DK Wire:      {wire_refute.hex()} ({len(wire_refute)} B) -> {evaluate_commit([op_refute]).decision}")
            print(f"  Safe Output:      {verdict.cleaned_text}")

            # --- TRAP 3: THE SEEKER (Conflict Escalation -> Disk-Equals-Truth Receipt) ---
            target_file = td_p / "deploy.yaml"
            target_file.write_text("service: deadkey\nreplicas: 3\nmode: strict\n", encoding="utf-8")
            raw_bytes = target_file.read_bytes()
            true_sha = hashlib.sha256(raw_bytes).hexdigest()[:12]

            t2 = time.perf_counter()
            op_peer_a = EpistemicOpinion.from_evidence(positive=9.0, negative=0.0, receipt_hash=true_sha)
            op_peer_b = EpistemicOpinion.from_evidence(positive=0.0, negative=9.0, receipt_hash="ffffffffffff")
            c_score = conflict_score(op_peer_a, op_peer_b)
            ev_conflict = evaluate_commit([op_peer_a, op_peer_b])

            disk_rcpt = build_file_receipt("file_info", {"path": "deploy.yaml"}, target_file, {"demo": td_p})
            verified_draft = (
                f"Verified on disk: deploy.yaml is {disk_rcpt.byte_count} bytes and "
                f"{disk_rcpt.line_count} lines (sha256 {disk_rcpt.sha256_short})."
            )
            v_ok = gate.evaluate(
                user_text="Verify deploy.yaml exact bytes and line count on disk.",
                draft_reply=verified_draft,
                lane=TurnLane.EVIDENCE_GATED,
                receipts=[disk_rcpt],
                attempt=1,
                max_attempts=2,
            )
            op_commit = EpistemicOpinion.dogmatic_true(receipt_hash=disk_rcpt.sha256_short or "")
            wire_commit = op_commit.pack_wire()
            dt3_ms = (time.perf_counter() - t2) * 1000.0

            print(f"\n[3/3] THE SEEKER — Conflict Escalation -> Disk Truth ({dt3_ms:.2f} ms, 0 MiB VRAM)")
            print(f"  Conflicting Peers: conflict={c_score:.3f} -> {ev_conflict.decision} (refuses silent coin-flip)")
            print(f"  Disk Resolution:   passed={v_ok.passed} | bytes={disk_rcpt.byte_count} | lines={disk_rcpt.line_count} | sha={disk_rcpt.sha256_short}")
            print(f"  28B DK Wire:       {wire_commit.hex()} ({len(wire_commit)} B) -> {evaluate_commit([op_commit]).decision}")

            assert plain_leaked_stale and not dk_leaked_stale and dk_found_new
            assert (not verdict.passed) and ("forged_receipt_in_output" in verdict.violations)
            assert ev_conflict.decision == "CONFLICT_ESCALATE" and v_ok.passed
        finally:
            store.close()

    print("\n" + "=" * 78)
    print("  RESULT: Plain RAG failed 3/3 traps | Deadkey held 3/3 (0 MiB GPU VRAM)")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
