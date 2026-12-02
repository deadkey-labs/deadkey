"""Deadkey Standard DSSE + in-toto Statement v1 Envelopes (`v2.4.0`).

Zero-dependency RFC 8032 Ed25519 Dead Simple Signing Envelope (DSSE 1.0) and
in-toto Statement v1 (`https://in-toto.io/Statement/v1`) implementation with
automatic Rust `_deadkey_core` acceleration.

Why DSSE / in-toto:
  - Standard, auditor-recognized envelope verifiable offline on any second machine
    without SQLite, a Deadkey server, or external dependencies.
  - Binds context lineage, tool schema pins, execution arguments/results, KV
    restore decisions, or exact Git tree OIDs to an independently verifiable
    Ed25519 signature (canonical `S < L`, torsion-free).
  - Explicitly surfaces `timestamp_anchored` (boolean) so verifiers never mistake
    a self-asserted wall clock for an externally anchored RFC 3161 TSA or Sigstore
    Rekor timestamp.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .commit_ledger import (
    Ed25519Keypair,
    compute_key_id,
    ed25519_backend,
    ed25519_sign,
    ed25519_verify,
)

DSSE_PAYLOAD_TYPE_INTOTO = "application/vnd.in-toto+json"
INTOTO_STATEMENT_TYPE = "https://in-toto.io/Statement/v1"

PREDICATE_TOOL_EXECUTION_V1 = "https://deadkey.dev/attestations/tool-execution/v1"
PREDICATE_GIT_COMMIT_LATCH_V1 = "https://deadkey.dev/attestations/git-commit-latch/v1"
PREDICATE_KV_RESTORE_DECISION_V1 = "https://deadkey.dev/attestations/kv-restore-decision/v1"


def dsse_pae(payload_type: str, payload: bytes) -> bytes:
    """Compute exact DSSE 1.0 Pre-Authentication Encoding (PAE).

    Spec: `PAE(type, body) = "DSSEv1 " + LEN(type) + " " + type + " " + LEN(body) + " " + body`
    where `LEN(x)` is the decimal byte length of `x`.
    """
    pt_b = payload_type.encode("utf-8")
    header = f"DSSEv1 {len(pt_b)} ".encode("ascii") + pt_b + f" {len(payload)} ".encode("ascii")
    return header + payload


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON serialization (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_intoto_statement(
    *,
    subjects: Sequence[Mapping[str, Any]],
    predicate_type: str,
    predicate: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct a standard in-toto Statement v1 dict."""
    norm_subjects: list[dict[str, Any]] = []
    for s in subjects:
        name = str(s.get("name") or "")
        digest = dict(s.get("digest") or {})
        if not name or not digest:
            raise ValueError("Each in-toto subject requires non-empty 'name' and 'digest'")
        norm_subjects.append({"name": name, "digest": digest})
    return {
        "_type": INTOTO_STATEMENT_TYPE,
        "subject": norm_subjects,
        "predicateType": str(predicate_type),
        "predicate": dict(predicate),
    }


def sign_dsse(
    keypair: Ed25519Keypair,
    payload: bytes | Mapping[str, Any],
    *,
    payload_type: str = DSSE_PAYLOAD_TYPE_INTOTO,
    extra_keypairs: Sequence[Ed25519Keypair] = (),
) -> dict[str, Any]:
    """Sign raw bytes or a JSON-serializable object into a standard DSSE 1.0 envelope."""
    payload_bytes = payload if isinstance(payload, (bytes, bytearray)) else canonical_json_bytes(payload)
    pae = dsse_pae(payload_type, bytes(payload_bytes))
    sigs: list[dict[str, str]] = []
    for kp in (keypair, *extra_keypairs):
        sig_raw = ed25519_sign(kp.seed, pae)
        sigs.append(
            {
                "keyid": kp.key_id,
                "sig": base64.b64encode(sig_raw).decode("ascii"),
            }
        )
    return {
        "payload": base64.b64encode(bytes(payload_bytes)).decode("ascii"),
        "payloadType": payload_type,
        "signatures": sigs,
    }


def _normalize_trusted_pubkeys(
    trusted_pubkeys: Mapping[str, bytes | str] | Sequence[bytes | str],
) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    if isinstance(trusted_pubkeys, Mapping):
        for kid, raw in trusted_pubkeys.items():
            pk_b = bytes.fromhex(raw) if isinstance(raw, str) else bytes(raw)
            out[str(kid)] = pk_b
            out[compute_key_id(pk_b)] = pk_b
    else:
        for raw in trusted_pubkeys:
            pk_b = bytes.fromhex(raw) if isinstance(raw, str) else bytes(raw)
            out[compute_key_id(pk_b)] = pk_b
    return out


def verify_dsse(
    envelope: Mapping[str, Any],
    trusted_pubkeys: Mapping[str, bytes | str] | Sequence[bytes | str],
    *,
    expected_payload_type: str | None = DSSE_PAYLOAD_TYPE_INTOTO,
    min_signatures: int = 1,
) -> dict[str, Any]:
    """Verify a DSSE 1.0 Ed25519 envelope offline with zero external dependencies."""
    t0 = time.perf_counter()
    pk_map = _normalize_trusted_pubkeys(trusted_pubkeys)
    payload_type = str(envelope.get("payloadType") or "")
    payload_b64 = str(envelope.get("payload") or "")
    sigs = envelope.get("signatures")

    if not payload_type or not payload_b64 or not isinstance(sigs, list):
        return {
            "ok": False,
            "code": "MALFORMED_DSSE",
            "detail": "Missing payload, payloadType, or signatures list",
            "verified_keyids": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "backend": ed25519_backend(),
        }

    if expected_payload_type is not None and payload_type != expected_payload_type:
        return {
            "ok": False,
            "code": "PAYLOAD_TYPE_MISMATCH",
            "detail": f"Expected payloadType={expected_payload_type}, got {payload_type}",
            "verified_keyids": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "backend": ed25519_backend(),
        }

    try:
        payload_bytes = base64.b64decode(payload_b64.encode("ascii"), validate=True)
    except Exception as exc:
        return {
            "ok": False,
            "code": "INVALID_BASE64_PAYLOAD",
            "detail": str(exc),
            "verified_keyids": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "backend": ed25519_backend(),
        }

    pae = dsse_pae(payload_type, payload_bytes)
    verified_keyids: list[str] = []
    seen_kids: set[str] = set()

    for entry in sigs:
        if not isinstance(entry, Mapping):
            continue
        kid = str(entry.get("keyid") or "")
        sig_b64 = str(entry.get("sig") or "")
        if not sig_b64:
            continue
        try:
            sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        except Exception:
            continue
        # Match by keyid if provided, otherwise check against all trusted keys
        candidates = [(kid, pk_map[kid])] if (kid and kid in pk_map) else list(pk_map.items())
        for cand_kid, pk_b in candidates:
            if cand_kid in seen_kids:
                continue
            if ed25519_verify(pk_b, pae, sig_bytes):
                seen_kids.add(cand_kid)
                verified_keyids.append(cand_kid)
                break

    if len(verified_keyids) < min_signatures:
        return {
            "ok": False,
            "code": "INSUFFICIENT_VALID_SIGNATURES",
            "detail": f"Verified {len(verified_keyids)} trusted signatures; required >= {min_signatures}",
            "verified_keyids": verified_keyids,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "backend": ed25519_backend(),
        }

    decoded_json: Any = None
    try:
        decoded_json = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        decoded_json = None

    return {
        "ok": True,
        "code": "OK",
        "detail": f"Verified {len(verified_keyids)} Ed25519 DSSE signature(s)",
        "payload_type": payload_type,
        "payload_sha256": sha256_hex(payload_bytes),
        "payload_json": decoded_json,
        "verified_keyids": verified_keyids,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "backend": ed25519_backend(),
    }


def create_git_commit_receipt(
    keypair: Ed25519Keypair,
    *,
    repo_name: str,
    candidate_tree_oid: str,
    expected_parent_oid: str,
    test_command: str,
    test_policy_digest: str,
    test_exit_code: int,
    runner_id: str,
    context_lineage_sha256: str = "",
    tool_receipt_hashes: Sequence[str] = (),
    rekor_log_index: int | None = None,
    rfc3161_tsa_b64: str | None = None,
    observed_at_unix: float | None = None,
) -> dict[str, Any]:
    """Create a DSSE in-toto v1 Git commit-latch receipt verifiable on a second machine.

    Binds the exact Git candidate tree OID (`git write-tree` / `HEAD^{tree}`) and expected
    parent commit OID to the test execution outcome so a protected ref or CI check rejects
    any attempt to pass tests on Tree A and commit Tree B.
    """
    now_ts = float(time.time() if observed_at_unix is None else observed_at_unix)
    now_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()
    anchored = (rekor_log_index is not None) or bool(rfc3161_tsa_b64)

    stmt = build_intoto_statement(
        subjects=[
            {
                "name": f"git-tree:{repo_name}",
                "digest": {"gitTree": candidate_tree_oid.lower()},
            }
        ],
        predicate_type=PREDICATE_GIT_COMMIT_LATCH_V1,
        predicate={
            "repo_name": repo_name,
            "candidate_tree_oid": candidate_tree_oid.lower(),
            "expected_parent_oid": expected_parent_oid.lower(),
            "test_command": test_command,
            "test_policy_digest": test_policy_digest.lower(),
            "test_exit_code": int(test_exit_code),
            "runner_id": runner_id,
            "context_lineage_sha256": context_lineage_sha256.lower(),
            "tool_receipt_hashes": [str(x).lower() for x in tool_receipt_hashes],
            "observed_at_unix": now_ts,
            "observed_at_utc": now_iso,
            "timestamp_anchored": anchored,
            "rekor_log_index": rekor_log_index,
            "rfc3161_tsa_b64": rfc3161_tsa_b64,
        },
    )
    return sign_dsse(keypair, stmt, payload_type=DSSE_PAYLOAD_TYPE_INTOTO)


def verify_git_commit_receipt(
    envelope: Mapping[str, Any],
    trusted_pubkeys: Mapping[str, bytes | str] | Sequence[bytes | str],
    *,
    expected_tree_oid: str,
    expected_parent_oid: str | None = None,
    expected_policy_digest: str | None = None,
    allowed_runners: Sequence[str] | None = None,
    max_age_seconds: float | None = None,
    require_timestamp_anchor: bool = False,
    now_unix: float | None = None,
) -> dict[str, Any]:
    """Verify a Git commit-latch DSSE receipt independently on a clean checkout / CI host.

    Returns `{ok, decision: 'PASS'|'FAIL'|'ABSTAIN_OOD', code, detail, evidence_scope, ...}`.
    Requires zero SQLite, zero Deadkey server, and zero agent cooperation.
    """
    t0 = time.perf_counter()
    dsse = verify_dsse(envelope, trusted_pubkeys, expected_payload_type=DSSE_PAYLOAD_TYPE_INTOTO)
    if not dsse["ok"]:
        return {
            "ok": False,
            "decision": "FAIL",
            "code": dsse["code"],
            "detail": dsse["detail"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    stmt = dsse.get("payload_json")
    if not isinstance(stmt, Mapping) or stmt.get("_type") != INTOTO_STATEMENT_TYPE:
        return {
            "ok": False,
            "decision": "FAIL",
            "code": "INVALID_INTOTO_STATEMENT",
            "detail": "DSSE payload is not an in-toto Statement/v1 JSON object",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    if stmt.get("predicateType") != PREDICATE_GIT_COMMIT_LATCH_V1:
        return {
            "ok": False,
            "decision": "ABSTAIN_OOD",
            "code": "UNSUPPORTED_PREDICATE_TYPE",
            "detail": f"Unsupported predicateType: {stmt.get('predicateType')}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    pred = stmt.get("predicate") or {}
    if not isinstance(pred, Mapping):
        return {
            "ok": False,
            "decision": "FAIL",
            "code": "MALFORMED_PREDICATE",
            "detail": "Missing predicate body",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    tree_got = str(pred.get("candidate_tree_oid") or "").lower()
    if not hmac.compare_digest(tree_got, expected_tree_oid.lower()):
        return {
            "ok": False,
            "decision": "FAIL",
            "code": "TREE_OID_MISMATCH",
            "detail": f"Candidate Git tree mismatch: receipt={tree_got} checkout={expected_tree_oid.lower()}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    if expected_parent_oid is not None:
        parent_got = str(pred.get("expected_parent_oid") or "").lower()
        if not hmac.compare_digest(parent_got, expected_parent_oid.lower()):
            return {
                "ok": False,
                "decision": "FAIL",
                "code": "PARENT_OID_MISMATCH",
                "detail": f"Parent commit mismatch: receipt={parent_got} expected={expected_parent_oid.lower()}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

    if expected_policy_digest is not None:
        pol_got = str(pred.get("test_policy_digest") or "").lower()
        if not hmac.compare_digest(pol_got, expected_policy_digest.lower()):
            return {
                "ok": False,
                "decision": "FAIL",
                "code": "POLICY_DIGEST_MISMATCH",
                "detail": f"Test policy digest mismatch: receipt={pol_got} expected={expected_policy_digest.lower()}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

    if int(pred.get("test_exit_code", -1)) != 0:
        return {
            "ok": False,
            "decision": "FAIL",
            "code": "TESTS_FAILED",
            "detail": f"Receipt recorded non-zero test exit code: {pred.get('test_exit_code')}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    runner = str(pred.get("runner_id") or "")
    if allowed_runners is not None and runner not in set(allowed_runners):
        return {
            "ok": False,
            "decision": "FAIL",
            "code": "UNTRUSTED_RUNNER",
            "detail": f"Runner '{runner}' is not in allowed_runners",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    anchored = bool(pred.get("timestamp_anchored", False))
    if require_timestamp_anchor and not anchored:
        return {
            "ok": False,
            "decision": "FAIL",
            "code": "UNANCHORED_TIMESTAMP",
            "detail": "Policy requires external timestamp anchor (Rekor or RFC 3161 TSA)",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    if max_age_seconds is not None:
        obs_ts = float(pred.get("observed_at_unix", 0.0))
        ref_now = float(time.time() if now_unix is None else now_unix)
        age = ref_now - obs_ts
        if age < -60.0 or age > float(max_age_seconds):
            return {
                "ok": False,
                "decision": "FAIL",
                "code": "STALE_RECEIPT",
                "detail": f"Receipt age {age:.1f}s exceeds max_age_seconds={max_age_seconds}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

    return {
        "ok": True,
        "decision": "PASS",
        "code": "OK",
        "detail": "Offline DSSE in-toto Git commit receipt verified",
        "verified_keyids": dsse["verified_keyids"],
        "candidate_tree_oid": tree_got,
        "runner_id": runner,
        "timestamp_anchored": anchored,
        "evidence_scope": {
            "verified": ["dsse_ed25519_sig", "candidate_tree_oid", "test_exit_code"]
            + (["expected_parent_oid"] if expected_parent_oid is not None else [])
            + (["test_policy_digest"] if expected_policy_digest is not None else [])
            + (["runner_id"] if allowed_runners is not None else [])
            + (["max_age_seconds"] if max_age_seconds is not None else []),
            "not_verified": ([] if anchored else ["external_trusted_timestamp"]),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }
