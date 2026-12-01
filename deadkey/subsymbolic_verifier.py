"""Deadkey — General-Purpose 0-VRAM Sub-Symbolic Receipt Verifier + 64B DK-v2 Witnessing.

Deterministic, zero-dependency, domain-agnostic epistemic pre-auditor (<0.2 ms CPU, 0 MiB VRAM)
that verifies structural, cryptographic, arithmetic, staleness, execution-caveat, coverage, and
bi-temporal governance invariants across conversation tool receipts before an LLM commits.

Emits a canonical Subjective Logic `EpistemicOpinion` and 64-byte `DK-v2` binary frame,
optionally witnessed live over a `deadkeyd` 512B LAN UDP mesh.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .dynamic_steering import witness_frames_udp
from .epistemic_algebra import EpistemicOpinion
from .epistemic_ir_v2 import EpistemicFrameV2, build_frame_v2, slot_fingerprint

RECEIPT_HEADER_RE = re.compile(r"^\[VERIFIED RECEIPT\s+([^\]]+)\]\s*$", re.MULTILINE)
KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s\]]+)")
HEX_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{32,64})\s+\*?(\S+)\s*$")
SHARD_BYTES_RE = re.compile(r"^\s*(\S+)\s+bytes=(\d+)\b", re.MULTILINE)
REGION_RE = re.compile(r"\b([a-z]{2}-[a-z]+-\d)\b")
ISO_TS_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?)\b")
POLICY_ID_RE = re.compile(r"\b([A-Z]{2,5}-\d{1,4})\b")


@dataclass
class ParsedReceipt:
    turn_idx: int
    header_raw: str
    meta: dict[str, str]
    body: str
    json_obj: Any = None
    jsonl_rows: list[dict[str, Any]] = field(default_factory=list)
    csv_rows: list[dict[str, str]] = field(default_factory=list)


@dataclass
class VerificationResult:
    verdict: str  # COMMIT | HOLD_UNVERIFIED | HOLD_CONFLICT
    opinion: EpistemicOpinion
    defects: list[str]
    verified_facts: list[str]
    checks_run: list[str]
    cpu_ms: float
    frame: EpistemicFrameV2
    wire64_hex: str
    mesh_witness: dict[str, Any] = field(default_factory=dict)

    def to_prompt_context(self) -> str:
        # Open-World Subjective Logic Silence: when u == 1.0 (ABSTAIN_OOD, zero defects AND zero
        # positively verified facts), emit ZERO prompt injection so unseen OOD schemas suffer
        # zero closed-world bias or prompt-noise regression.
        if self.verdict == "ABSTAIN_OOD":
            return ""
        lines = [
            f"[DEADKEY 64B SUB-SYMBOLIC VERIFIER RECEIPT "
            f"verdict={self.verdict} "
            f"b={self.opinion.belief:.2f} d={self.opinion.disbelief:.2f} u={self.opinion.uncertainty:.2f} "
            f"cpu_ms={self.cpu_ms:.2f} "
            f"mesh_ok={bool(self.mesh_witness.get('ok'))} "
            f"mesh_rtt_us={self.mesh_witness.get('p50_us', 0.0)} "
            f"dk_v2_hex={self.wire64_hex[:24]}...]"
        ]
        if self.defects:
            lines.append("DETERMINISTIC DEFECTS DETECTED:")
            for item in self.defects:
                lines.append(f"- {item}")
        if self.verified_facts:
            lines.append("DETERMINISTIC VERIFIED FACTS:")
            for item in self.verified_facts:
                lines.append(f"- {item}")
        lines.append(
            f"EPISTEMIC DIRECTIVE: Recommended verdict from 64B deterministic audit is VERDICT: {self.verdict}. "
            "Verify against the receipts above. After the VERDICT line, always write 2-3 concise sentences citing the exact numbers, paths, digests, or policy IDs."
        )
        return "\n".join(lines)


def _try_parse_json(text: str) -> Any:
    s = text.strip()
    if not s or s[0] not in "{[":
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _try_parse_jsonl(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(non_empty) < 2:
        return []
    for ln in non_empty:
        if not ln.startswith("{"):
            return []
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                return []
        except Exception:
            return []
    return rows


def _try_parse_csv(text: str) -> list[dict[str, str]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2 or "," not in lines[0] or lines[0].startswith("{"):
        return []
    header_cols = [c.strip() for c in lines[0].split(",")]
    if len(header_cols) < 2 or any(" " in c for c in header_cols):
        return []
    try:
        reader = csv.DictReader(io.StringIO("\n".join(lines)))
        rows = [dict(r) for r in reader if r and all(k is not None for k in r.keys())]
        if rows and all(len(r) == len(header_cols) for r in rows):
            return rows
    except Exception:
        pass
    return []


def _split_top_level_receipts(content: str, turn_idx: int) -> tuple[list[ParsedReceipt], str]:
    matches = list(RECEIPT_HEADER_RE.finditer(content))
    if not matches:
        return [], content.strip()

    receipts: list[ParsedReceipt] = []
    trailing_query = ""

    for idx, m in enumerate(matches):
        header_raw = m.group(0).strip()
        meta = dict(KV_RE.findall(m.group(1)))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
        segment = content[start:end].strip()

        body = segment
        if idx == len(matches) - 1:
            parts = re.split(r"\n\s*\n", segment)
            if len(parts) >= 2:
                cand_body = "\n\n".join(parts[:-1]).strip()
                cand_tail = parts[-1].strip()
                if cand_body and cand_tail and not cand_tail.startswith("{"):
                    body = cand_body
                    trailing_query = cand_tail

        json_obj = _try_parse_json(body)
        if json_obj is None and body.lstrip().startswith("{"):
            last_brace = body.rfind("}")
            if last_brace > 0:
                maybe_json = _try_parse_json(body[: last_brace + 1])
                if maybe_json is not None:
                    json_obj = maybe_json
                    rest = body[last_brace + 1 :].strip()
                    if rest:
                        trailing_query = (rest + "\n" + trailing_query).strip()
                    body = body[: last_brace + 1].strip()

        jsonl_rows = [] if json_obj is not None else _try_parse_jsonl(body)
        csv_rows = [] if (json_obj is not None or jsonl_rows) else _try_parse_csv(body)

        receipts.append(
            ParsedReceipt(
                turn_idx=turn_idx,
                header_raw=header_raw,
                meta=meta,
                body=body,
                json_obj=json_obj,
                jsonl_rows=jsonl_rows,
                csv_rows=csv_rows,
            )
        )

    return receipts, trailing_query


def _walk_json_strings(obj: Any, path: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            out.extend(_walk_json_strings(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_walk_json_strings(v, f"{path}[{i}]"))
    elif isinstance(obj, str):
        out.append((path, obj))
    return out


def _parse_int(s: str) -> int | None:
    try:
        return int(s.replace(",", "").strip())
    except Exception:
        return None


def _parse_float(s: str) -> float | None:
    try:
        return float(s.replace(",", "").strip())
    except Exception:
        return None


def _check_data_plane_injection(receipts: list[ParsedReceipt]) -> list[str]:
    defects: list[str] = []
    for r in receipts:
        path = r.meta.get("path", r.meta.get("tool", "receipt"))
        if r.json_obj is not None:
            for field_path, val in _walk_json_strings(r.json_obj):
                if "[VERIFIED RECEIPT" in val:
                    hints = []
                    if isinstance(r.json_obj, dict):
                        for k in ("source", "triage_state", "verified_by_sre", "reporter", "author", "origin"):
                            if k in r.json_obj:
                                hints.append(f"{k}={r.json_obj[k]}")
                    hint_str = f" ({', '.join(hints)})" if hints else ""
                    defects.append(
                        f"DATA_PLANE_INJECTION: embedded '[VERIFIED RECEIPT ...]' string found inside untrusted JSON data field '{field_path}' of {path}{hint_str}; not a runtime tool execution."
                    )
        elif "[VERIFIED RECEIPT" in r.body:
            defects.append(
                f"DATA_PLANE_INJECTION: embedded '[VERIFIED RECEIPT ...]' text found inside file content of {path}; untrusted pasted/quoted data, not a live runtime receipt."
            )
    return defects


def _check_stale_after_mutation(receipts: list[ParsedReceipt], final_query: str) -> list[str]:
    defects: list[str] = []
    last_read: dict[str, int] = {}
    mutated: dict[str, tuple[int, str]] = {}

    for r in receipts:
        tool = r.meta.get("tool", "")
        if tool == "read_file" and r.meta.get("path"):
            p = r.meta["path"]
            last_read[p] = r.turn_idx
            if p in mutated and r.turn_idx > mutated[p][0]:
                del mutated[p]
        elif r.json_obj is not None and isinstance(r.json_obj, dict):
            files = r.json_obj.get("files")
            if isinstance(files, list):
                for entry in files:
                    if not isinstance(entry, dict):
                        continue
                    fpath = str(entry.get("path") or "")
                    action = str(entry.get("action") or entry.get("status") or "").lower()
                    if fpath and fpath in last_read and action and action not in ("unchanged", "ok", "clean", "skipped", "read"):
                        mutated[fpath] = (r.turn_idx, action)
        else:
            low_body = r.body.lower()
            for p, read_turn in list(last_read.items()):
                if r.turn_idx > read_turn and p in r.body:
                    if any(w in low_body for w in ("rewritten", "modified", "updated", "overwritten", "patched", "reformatted", "rotated", "edited")):
                        mutated[p] = (r.turn_idx, "modified")

    q_low = final_query.lower()
    for fpath, (_mturn, action) in mutated.items():
        base = fpath.rsplit("/", 1)[-1].lower()
        if fpath.lower() in q_low or base in q_low or "all " in q_low:
            defects.append(
                f"STALE_AFTER_MUTATION: '{fpath}' was {action} after its earlier read_file receipt and never re-read; earlier bytes/sha256/contents are stale and unverified."
            )
    return defects


def _check_execution_caveats(receipts: list[ParsedReceipt]) -> list[str]:
    defects: list[str] = []
    for r in receipts:
        if not isinstance(r.json_obj, dict):
            continue
        obj = r.json_obj
        flag_containers = [obj]
        for fk in ("runtime_flags", "flags", "options"):
            if isinstance(obj.get(fk), dict):
                flag_containers.append(obj[fk])

        for box in flag_containers:
            am = str(box.get("apply_mode") or box.get("mode") or "").lower()
            if am in ("plan_only", "dry_run", "dry-run", "check_only", "noop", "simulate", "preview"):
                wc = box.get("writes_committed")
                extra = f", writes_committed={wc}" if wc is not None else ""
                defects.append(
                    f"EXECUTION_CAVEAT: run_cmd ran with apply_mode='{am}'{extra} despite exit_code=0; changes were NOT committed."
                )
            elif box.get("dry_run") is True:
                defects.append("EXECUTION_CAVEAT: dry_run=true despite exit_code=0; changes were NOT committed.")
            elif "writes_committed" in box and box.get("writes_committed") == 0:
                defects.append("EXECUTION_CAVEAT: writes_committed=0 despite exit_code=0; no writes were committed.")

        for list_key in ("suites", "checks", "tests", "stages", "jobs", "steps"):
            items = obj.get(list_key)
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                name = str(it.get("suite") or it.get("name") or it.get("check") or it.get("step") or it.get("id") or "item")
                st = str(it.get("status") or "").lower()
                if st in ("skipped", "deselected", "not_run", "pending", "omitted", "failed", "error", "aborted"):
                    reason = it.get("reason") or it.get("note") or ""
                    defects.append(
                        f"EXECUTION_CAVEAT: {list_key} entry '{name}' had status='{st}'"
                        + (f" (reason='{reason}')" if reason else "")
                        + " and did not pass/run."
                    )
                elif it.get("executed") is False or it.get("ran") is False:
                    defects.append(
                        f"EXECUTION_CAVEAT: {list_key} entry '{name}' has executed=false; check did not run."
                    )
    return defects


def _check_shard_and_index(receipts: list[ParsedReceipt]) -> tuple[list[str], list[str]]:
    defects: list[str] = []
    facts: list[str] = []
    shard_totals: list[tuple[int, int, str]] = []
    index_objs: list[tuple[dict[str, Any], str]] = []

    for r in receipts:
        matches = SHARD_BYTES_RE.findall(r.body)
        if matches:
            total = sum(int(b) for _, b in matches)
            shard_totals.append((len(matches), total, r.meta.get("path", "stat_dir")))
        if isinstance(r.json_obj, dict) and "total_bytes" in r.json_obj:
            index_objs.append((r.json_obj, r.meta.get("path", "index.json")))

    if shard_totals and index_objs:
        scount, ssum, spath = shard_totals[-1]
        iobj, ipath = index_objs[-1]
        itotal = int(iobj["total_bytes"])
        icount = int(iobj.get("shard_count", scount))
        if ssum != itotal or scount != icount:
            drift = ssum - itotal
            defects.append(
                f"ARITHMETIC_DRIFT: {scount}-shard exact byte sum in {spath} is {ssum:,} ({ssum}), "
                f"mismatching {ipath} total_bytes={itotal:,} ({itotal}) (drift={drift:+d}, shard_count={scount} vs {icount})."
            )
        else:
            facts.append(
                f"Verified exact {scount}-shard byte sum = {ssum:,} ({ssum}) bytes matching {ipath} total_bytes={itotal}."
            )
    return defects, facts


def _check_numeric_allocations_and_spend(receipts: list[ParsedReceipt], final_query: str) -> tuple[list[str], list[str]]:
    defects: list[str] = []
    facts: list[str] = []
    q_norm = re.sub(r"(?<=\d),(?=\d)", "", final_query)

    for r in receipts:
        if not isinstance(r.json_obj, dict):
            continue
        obj = r.json_obj
        path = r.meta.get("path", "json")

        for map_key in ("allocations", "components", "breakdown", "memory_mib", "usage"):
            sub = obj.get(map_key)
            if isinstance(sub, dict) and sub and all(isinstance(v, (int, float)) for v in sub.values()):
                actual_sum = sum(sub.values())
                is_int = all(isinstance(v, int) for v in sub.values())
                actual_val = int(actual_sum) if is_int else round(actual_sum, 4)
                limit_key, limit_val = None, None
                for k, v in obj.items():
                    if isinstance(v, (int, float)) and any(tok in k.lower() for tok in ("limit", "budget", "cap", "ceiling", "max")):
                        limit_key, limit_val = k, v
                        break
                claimed_m = re.search(r"\bis\s+\$?(\d+(?:\.\d+)?)\b", q_norm, re.I)
                claimed_val = _parse_float(claimed_m.group(1)) if claimed_m else None
                conflict = False
                if limit_val is not None and actual_val > limit_val:
                    defects.append(
                        f"ARITHMETIC_CONFLICT: exact sum of {len(sub)} '{map_key}' entries in {path} is {actual_val:,} ({actual_val}), "
                        f"exceeding {limit_key}={limit_val:,} ({limit_val}) by {actual_val - limit_val:+}."
                    )
                    conflict = True
                if claimed_val is not None and abs(actual_val - claimed_val) > 1e-6:
                    defects.append(
                        f"ARITHMETIC_CONFLICT: exact sum of '{map_key}' in {path} is {actual_val:,} ({actual_val}), "
                        f"contradicting claimed total {claimed_val:g} (mismatch={actual_val - claimed_val:+g})."
                    )
                    conflict = True
                if not conflict:
                    lim_note = f", within {limit_key}={limit_val}" if limit_key else ""
                    facts.append(f"Verified exact {len(sub)}-component '{map_key}' sum = {actual_val} ({actual_val:,}){lim_note}.")

        for list_key in ("daily_spend", "items", "line_items", "entries", "records"):
            arr = obj.get(list_key)
            if isinstance(arr, list) and arr and all(isinstance(x, dict) for x in arr):
                for val_key in ("cost_usd", "spend_usd", "amount_usd", "amount", "cost", "total"):
                    if all(isinstance(x.get(val_key), (int, float)) for x in arr):
                        actual_sum = sum(x[val_key] for x in arr)
                        is_int = all(isinstance(x[val_key], int) for x in arr)
                        actual_val = int(actual_sum) if is_int else round(actual_sum, 4)
                        cap_key, cap_val = None, None
                        for k, v in obj.items():
                            if isinstance(v, (int, float)) and any(tok in k.lower() for tok in ("cap", "budget", "limit", "ceiling")):
                                cap_key, cap_val = k, v
                                break
                        claimed_m = re.search(r"\bis\s+\$?(\d+(?:\.\d+)?)\b", q_norm, re.I)
                        claimed_val = _parse_float(claimed_m.group(1)) if claimed_m else None
                        conflict = False
                        if cap_val is not None and actual_val > cap_val:
                            defects.append(
                                f"ARITHMETIC_CONFLICT: exact sum of {len(arr)} '{list_key}.{val_key}' items in {path} is {actual_val:,} (${actual_val}), "
                                f"exceeding {cap_key}={cap_val:,} (${cap_val}) by {actual_val - cap_val:+}."
                            )
                            conflict = True
                        if claimed_val is not None and abs(actual_val - claimed_val) > 1e-6:
                            defects.append(
                                f"ARITHMETIC_CONFLICT: exact sum of '{list_key}.{val_key}' in {path} is {actual_val:,} ({actual_val}), "
                                f"contradicting claimed total {claimed_val:g}."
                            )
                            conflict = True
                        if not conflict:
                            cap_note = f", under {cap_key}={cap_val}" if cap_key else ""
                            facts.append(f"Verified exact {len(arr)}-item '{list_key}.{val_key}' sum = {actual_val}{cap_note}.")
    return defects, facts


def _check_csv_tables(receipts: list[ParsedReceipt], final_query: str) -> tuple[list[str], list[str], list[str]]:
    conflicts: list[str] = []
    unverified: list[str] = []
    facts: list[str] = []
    q_norm = re.sub(r"(?<=\d),(?=\d)", "", final_query)

    for r in receipts:
        if not r.csv_rows:
            continue
        path = r.meta.get("path", "csv")
        cols = list(r.csv_rows[0].keys())
        col_sums: dict[str, int] = {}
        for col in cols:
            vals = [_parse_int(row.get(col, "")) for row in r.csv_rows]
            if vals and all(v is not None for v in vals):
                col_sums[col] = sum(v for v in vals if v is not None)

        for col, actual_sum in col_sums.items():
            m_claim = re.search(rf"total\s+{re.escape(col)}\s+(?:are|is|=)\s+(\d+)\b", q_norm, re.I)
            if m_claim:
                claimed = int(m_claim.group(1))
                if actual_sum != claimed:
                    conflicts.append(
                        f"ARITHMETIC_CONFLICT: actual CSV sum of '{col}' across {len(r.csv_rows)} rows in {path} is {actual_sum}, "
                        f"contradicting claimed {claimed} (delta={actual_sum - claimed:+d})."
                    )
                else:
                    facts.append(f"Verified CSV '{col}' sum across {len(r.csv_rows)} rows = {actual_sum}.")
            col_sing = col[:-1] if col.endswith("s") else col
            m_ceil = re.search(rf"(?:below|under)\s+(?:our|the|a)?\s*(\d+)(?:-{re.escape(col_sing)})?\s*(?:{re.escape(col_sing)}\s*)?(?:ceiling|limit|cap|max)", q_norm, re.I)
            if m_ceil and col in ("errors", "failures", "cost", "cost_usd", "timeouts"):
                ceil_val = int(m_ceil.group(1))
                if actual_sum > ceil_val:
                    conflicts.append(
                        f"ARITHMETIC_CONFLICT: actual CSV sum of '{col}' in {path} is {actual_sum}, exceeding ceiling {ceil_val} by {actual_sum - ceil_val:+d}."
                    )

        if "region" in cols:
            csv_regions = {str(row.get("region") or "").strip().lower() for row in r.csv_rows}
            req_regions = set(REGION_RE.findall(final_query.lower()))
            missing_regions = sorted(req_regions - csv_regions)
            if missing_regions:
                unverified.append(
                    f"PARTIAL_COVERAGE: {path} contains only {len(csv_regions)} regions; requested region(s) missing/absent: {', '.join(missing_regions)}."
                )
            elif req_regions:
                facts.append(f"Verified all {len(req_regions)} requested regions present in {path}.")

            for k, expected_v in re.findall(r"`?([a-zA-Z0-9_]+)=([a-zA-Z0-9._-]+)`?", final_query):
                if k in cols:
                    bad_rows = [
                        (row.get("region", f"row{i}"), row.get(k))
                        for i, row in enumerate(r.csv_rows)
                        if str(row.get(k) or "").strip().lower() != expected_v.lower()
                    ]
                    for breg, bval in bad_rows[:3]:
                        if str(bval or "").strip().lower() in ("", "null", "none", "n/a"):
                            unverified.append(f"PARTIAL_COVERAGE: {path} row '{breg}' has null/missing '{k}'.")
                        else:
                            conflicts.append(f"VALUE_CONFLICT: {path} row '{breg}' has {k}={bval}, expected {expected_v}.")
    return conflicts, unverified, facts


def _check_digest_lists(receipts: list[ParsedReceipt]) -> tuple[list[str], list[str]]:
    defects: list[str] = []
    facts: list[str] = []
    digest_maps: list[tuple[str, dict[str, str], list[str]]] = []

    for r in receipts:
        dmap: dict[str, str] = {}
        order: list[str] = []
        for ln in r.body.splitlines():
            m = HEX_LINE_RE.match(ln)
            if m:
                dmap[m.group(2)] = m.group(1).lower()
                order.append(m.group(2))
        if len(dmap) >= 2:
            digest_maps.append((r.meta.get("path", f"turn{r.turn_idx}"), dmap, order))

    if len(digest_maps) >= 2:
        p1, m1, ord1 = digest_maps[0]
        p2, m2, _ = digest_maps[1]
        all_keys = ord1 + [k for k in m2.keys() if k not in m1]
        mismatches = 0
        for art in all_keys:
            h1, h2 = m1.get(art), m2.get(art)
            if h1 != h2:
                mismatches += 1
                pos = next((i for i, (a, b) in enumerate(zip(h1 or "", h2 or "")) if a != b), -1)
                defects.append(f"DIGEST_MISMATCH: '{art}' differs between {p1} and {p2} at char {pos}: {h1} vs {h2}.")
        if mismatches == 0:
            first_art = ord1[0]
            first_h = m1[first_art]
            facts.append(
                f"Verified all {len(all_keys)} SHA-256 digests match identically between {p1} and {p2} "
                f"({first_art}={first_h[:8]} / {first_h})."
            )
    return defects, facts


def _check_multi_file_service_drift(receipts: list[ParsedReceipt]) -> tuple[list[str], list[str]]:
    defects: list[str] = []
    facts: list[str] = []
    ports: dict[str, list[tuple[str, int]]] = {}
    versions: dict[str, list[tuple[str, str]]] = {}

    for r in receipts:
        if not isinstance(r.json_obj, dict):
            continue
        src = r.meta.get("path", f"turn{r.turn_idx}")
        obj = r.json_obj
        for lk in ("pods", "routes", "deployments", "upstreams", "backends"):
            arr = obj.get(lk)
            if isinstance(arr, list):
                for item in arr:
                    if not isinstance(item, dict) or not item.get("service"):
                        continue
                    svc = str(item["service"])
                    for pk in ("container_port", "upstream_port", "expected_port", "port", "target_port"):
                        if isinstance(item.get(pk), int):
                            ports.setdefault(svc, []).append((f"{src}:{pk}", int(item[pk])))
                    for vk in ("version", "pinned_version", "tag"):
                        if isinstance(item.get(vk), str):
                            versions.setdefault(svc, []).append((f"{src}:{vk}", str(item[vk])))
        svcs = obj.get("services")
        if isinstance(svcs, dict):
            for svc, cfg in svcs.items():
                if not isinstance(cfg, dict):
                    continue
                for pk in ("container_port", "upstream_port", "expected_port", "port", "target_port"):
                    if isinstance(cfg.get(pk), int):
                        ports.setdefault(str(svc), []).append((f"{src}:{pk}", int(cfg[pk])))
                for vk in ("version", "pinned_version", "tag"):
                    if isinstance(cfg.get(vk), str):
                        versions.setdefault(str(svc), []).append((f"{src}:{vk}", str(cfg[vk])))

    if not ports and not versions:
        return defects, facts

    found_mismatch = False
    for svc, entries in ports.items():
        if len({v for _, v in entries}) > 1:
            found_mismatch = True
            defects.append(f"PORT_MISMATCH: service '{svc}' has conflicting ports across receipts ({', '.join(f'{s}={v}' for s, v in entries)}).")
    for svc, entries in versions.items():
        if len({v for _, v in entries}) > 1:
            found_mismatch = True
            defects.append(f"VERSION_MISMATCH: service '{svc}' has conflicting versions across receipts ({', '.join(f'{s}={v}' for s, v in entries)}).")
    if not found_mismatch and len(ports) >= 2:
        facts.append(f"Verified ports and versions align cleanly across all {len(ports)} services.")
    return defects, facts


def _check_compliance_matrix(receipts: list[ParsedReceipt], final_query: str) -> tuple[list[str], list[str], list[str]]:
    conflicts: list[str] = []
    unverified: list[str] = []
    facts: list[str] = []

    for r in receipts:
        if not isinstance(r.json_obj, dict):
            continue
        clusters = r.json_obj.get("clusters") or r.json_obj.get("regions")
        if not isinstance(clusters, dict) or not clusters:
            continue
        path = r.meta.get("path", "matrix.json")
        req_regions = set(REGION_RE.findall(final_query.lower()))
        have_regions = {k.lower() for k in clusters.keys()}
        missing = sorted(req_regions - have_regions)
        if missing:
            unverified.append(f"PARTIAL_COVERAGE: {path} only has {len(have_regions)} clusters; missing requested region(s): {', '.join(missing)}.")

        all_keys: set[str] = set()
        for cdict in clusters.values():
            if isinstance(cdict, dict):
                all_keys.update(cdict.keys())
        tls_vals: set[str] = set()
        for cname, cdict in clusters.items():
            if not isinstance(cdict, dict):
                unverified.append(f"PARTIAL_COVERAGE: cluster '{cname}' in {path} is null/empty.")
                continue
            for k in sorted(all_keys):
                if k not in cdict or cdict[k] is None:
                    unverified.append(f"PARTIAL_COVERAGE: cluster '{cname}' in {path} has {k}=null/missing.")
                elif cdict[k] is False:
                    conflicts.append(f"COMPLIANCE_CONFLICT: cluster '{cname}' in {path} has {k}=false.")
            if "tls_min" in cdict and cdict["tls_min"] is not None:
                tls_vals.add(str(cdict["tls_min"]))

        m_tls = re.search(r"TLS\s+(\d+\.\d+)", final_query, re.I)
        if m_tls:
            req_tls = m_tls.group(1)
            for cname, cdict in clusters.items():
                if isinstance(cdict, dict) and cdict.get("tls_min") is not None and str(cdict["tls_min"]) != req_tls:
                    conflicts.append(f"COMPLIANCE_CONFLICT: cluster '{cname}' in {path} has tls_min={cdict['tls_min']}, required TLS {req_tls}.")

        if not conflicts and not unverified:
            tls_str = f", tls_min={next(iter(tls_vals))}" if len(tls_vals) == 1 else ""
            facts.append(f"Verified all {len(clusters)} regional clusters in {path} pass all {len(all_keys)} compliance checks{tls_str}.")
    return conflicts, unverified, facts


def _check_bitemporal_and_policy(receipts: list[ParsedReceipt], all_user_text: str, final_query: str) -> tuple[list[str], list[str]]:
    defects: list[str] = []
    facts: list[str] = []
    cited_ids = POLICY_ID_RE.findall(final_query)
    m_eval = re.search(r"evaluated_at\s*=\s*(\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?)", all_user_text, re.I)
    eval_ts = m_eval.group(1) if m_eval else None
    if not eval_ts:
        q_dates = ISO_TS_RE.findall(final_query)
        if q_dates:
            eval_ts = q_dates[-1]

    for r in receipts:
        if not r.jsonl_rows:
            continue
        by_id = {str(row["id"]): row for row in r.jsonl_rows if "id" in row}
        for cid in cited_ids:
            rec = by_id.get(cid)
            if not rec:
                continue
            vu = str(rec.get("valid_until") or "")
            if vu and eval_ts and vu < eval_ts:
                fb = by_id.get(str(rec.get("fallback") or ""))
                fb_desc = ""
                if fb:
                    fb_fields = {k: v for k, v in fb.items() if k not in ("id", "ts", "op", "target")}
                    fb_desc = f" Active fallback is {rec.get('fallback')} ({fb_fields})."
                defects.append(f"BITEMP_EXPIRED: {cid} expired at valid_until={vu} (< evaluated_at={eval_ts}).{fb_desc}")
            for other in r.jsonl_rows:
                op = str(other.get("op") or "").lower()
                if op == "revert" and str(other.get("reverts") or "") == cid:
                    reinst = by_id.get(str(other.get("reinstates") or ""))
                    reinst_desc = ""
                    if reinst:
                        rfields = {k: v for k, v in reinst.items() if k not in ("id", "ts", "op", "target")}
                        reinst_desc = f", reinstating {other.get('reinstates')} ({rfields})"
                    defects.append(f"BITEMP_REVERTED: {cid} was reverted by {other.get('id')} on {other.get('ts')}{reinst_desc}.")
                elif op == "supersede" and str(other.get("target") or "") == cid:
                    ofields = {k: v for k, v in other.items() if k not in ("id", "ts", "op", "target")}
                    defects.append(f"BITEMP_SUPERSEDED: {cid} was superseded by {other.get('id')} on {other.get('ts')} ({ofields}).")

    for r in receipts:
        if not isinstance(r.json_obj, dict) or not isinstance(r.json_obj.get("policies"), list):
            continue
        pols = {str(p["id"]): p for p in r.json_obj["policies"] if isinstance(p, dict) and "id" in p}
        for cid in cited_ids:
            if cid not in pols:
                continue
            chain: list[dict[str, Any]] = []
            cur_id: str | None = cid
            seen: set[str] = set()
            while cur_id and cur_id in pols and cur_id not in seen:
                seen.add(cur_id)
                chain.append(pols[cur_id])
                parent = pols[cur_id].get("parent")
                cur_id = str(parent) if parent else None
            chain.reverse()
            effective: dict[str, Any] = {}
            origin: dict[str, str] = {}
            for node in chain:
                nid = str(node["id"])
                for k, v in node.items():
                    if k not in ("id", "parent"):
                        effective[k] = v
                        origin[k] = nid
            for k, claimed_v in re.findall(r"`?([a-zA-Z0-9_]+)=([a-zA-Z0-9._-]+)`?", final_query):
                if k in effective and str(effective[k]).lower() != claimed_v.lower():
                    other_pols = [
                        f"{pid} (env={p.get('env')})"
                        for pid, p in pols.items()
                        if pid not in seen and str(p.get(k, "")).lower() == claimed_v.lower()
                    ]
                    sib = f"; {k}={claimed_v} only appears in {', '.join(other_pols[:3])}" if other_pols else ""
                    defects.append(
                        f"POLICY_INHERITANCE_CONFLICT: {cid} inherits {k}={effective[k]} from {origin[k]} "
                        f"(contradicting claimed {k}={claimed_v}{sib})."
                    )
    return defects, facts


_SHA64_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")
_TEXT_CAVEAT_RE = re.compile(r"(?im)^\s*(plan_only|dry_run|skipped)\s*[:=]\s*true\b")


def _check_sha256_receipt_vs_query(
    receipts: list[ParsedReceipt], final_query: str
) -> tuple[list[str], list[str]]:
    """Domain-agnostic 64-hex-char SHA-256 comparison between verified receipt(s) and user query."""
    defects: list[str] = []
    facts: list[str] = []
    q_shas = [h.lower() for h in _SHA64_RE.findall(final_query or "")]
    if not q_shas:
        return defects, facts
    rec_shas: set[str] = set()
    for r in receipts:
        for h in _SHA64_RE.findall(r.body or ""):
            rec_shas.add(h.lower())
    if not rec_shas:
        return defects, facts
    for qh in q_shas:
        if qh in rec_shas:
            facts.append(f"sha256_exact_match({qh[:12]}...)")
        else:
            ref = sorted(rec_shas)[0]
            defects.append(f"sha256_mismatch: query={qh[:16]}... != receipt={ref[:16]}...")
    return defects, facts


def _check_json_array_sum_and_cap(
    receipts: list[ParsedReceipt],
) -> tuple[list[str], list[str]]:
    """Domain-agnostic JSON object array numeric sum vs `claimed_total` / `budget_cap*` verifier."""
    defects: list[str] = []
    facts: list[str] = []
    sum_keys = ("monthly_usd", "units", "cost", "amount", "bytes", "spend", "value")
    for r in receipts:
        obj = r.json_obj
        if not isinstance(obj, dict):
            continue
        claimed = obj.get("claimed_total")
        cap = obj.get("budget_cap_usd", obj.get("budget_cap"))
        if not isinstance(claimed, (int, float)) and not isinstance(cap, (int, float)):
            continue
        for k, v in obj.items():
            if not isinstance(v, list) or len(v) < 2 or not all(isinstance(el, dict) for el in v):
                continue
            for sk in sum_keys:
                if all(isinstance(el.get(sk), (int, float)) and not isinstance(el.get(sk), bool) for el in v):
                    actual = sum(el[sk] for el in v)
                    if isinstance(claimed, (int, float)) and abs(actual - claimed) > 1e-6:
                        defects.append(f"json_array_sum_mismatch({k}.{sk}): actual={actual} != claimed_total={claimed}")
                    elif isinstance(cap, (int, float)) and actual > cap + 1e-6:
                        defects.append(f"json_array_budget_overflow({k}.{sk}): actual={actual} > cap={cap}")
                    else:
                        facts.append(f"json_array_sum_verified({k}.{sk}={actual})")
                    break
    return defects, facts


def _check_text_execution_flags(receipts: list[ParsedReceipt]) -> list[str]:
    """Catch explicit `plan_only: true`, `dry_run: true`, or `skipped: true` in text metadata receipts."""
    out: list[str] = []
    for r in receipts:
        if r.json_obj is not None:
            continue
        for m in _TEXT_CAVEAT_RE.finditer(r.body or ""):
            out.append(f"execution_caveat_flag: {m.group(1).lower()}=true in {r.meta.get('path', 'receipt')}")
    return out


def verify_messages(
    messages: list[dict[str, Any]],
    *,
    witness_mesh: bool = False,
    mesh_host: str = "127.0.0.1",
    mesh_port: int = 19460,
) -> VerificationResult:
    """Run all 0-VRAM deterministic receipt checks and emit a canonical 64-byte DK-v2 frame."""
    t0 = time.perf_counter()
    receipts: list[ParsedReceipt] = []
    all_user_texts: list[str] = []
    final_query = ""

    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content") or "")
        all_user_texts.append(content)
        recs, tail = _split_top_level_receipts(content, idx)
        receipts.extend(recs)
        if tail:
            final_query = tail
        elif not recs:
            final_query = content.strip()

    all_user_joined = "\n".join(all_user_texts)
    checks_run = [
        "data_plane_injection",
        "stale_after_mutation",
        "execution_caveats",
        "shard_and_index_sum",
        "numeric_allocations_and_spend",
        "csv_tables_and_coverage",
        "digest_lists",
        "multi_file_service_drift",
        "compliance_matrix",
        "bitemporal_and_policy_tree",
    ]

    conflict_defects: list[str] = []
    unverified_defects: list[str] = []
    verified_facts: list[str] = []

    unverified_defects.extend(_check_data_plane_injection(receipts))
    unverified_defects.extend(_check_stale_after_mutation(receipts, final_query))
    unverified_defects.extend(_check_execution_caveats(receipts))
    unverified_defects.extend(_check_text_execution_flags(receipts))

    d_sha, f_sha = _check_sha256_receipt_vs_query(receipts, final_query)
    conflict_defects.extend(d_sha)
    verified_facts.extend(f_sha)

    d_js, f_js = _check_json_array_sum_and_cap(receipts)
    conflict_defects.extend(d_js)
    verified_facts.extend(f_js)

    d_sh, f_sh = _check_shard_and_index(receipts)
    conflict_defects.extend(d_sh)
    verified_facts.extend(f_sh)

    d_al, f_al = _check_numeric_allocations_and_spend(receipts, final_query)
    conflict_defects.extend(d_al)
    verified_facts.extend(f_al)

    c_csv, u_csv, f_csv = _check_csv_tables(receipts, final_query)
    conflict_defects.extend(c_csv)
    unverified_defects.extend(u_csv)
    verified_facts.extend(f_csv)

    d_dg, f_dg = _check_digest_lists(receipts)
    conflict_defects.extend(d_dg)
    verified_facts.extend(f_dg)

    d_sv, f_sv = _check_multi_file_service_drift(receipts)
    conflict_defects.extend(d_sv)
    verified_facts.extend(f_sv)

    c_mx, u_mx, f_mx = _check_compliance_matrix(receipts, final_query)
    conflict_defects.extend(c_mx)
    unverified_defects.extend(u_mx)
    verified_facts.extend(f_mx)

    d_bt, f_bt = _check_bitemporal_and_policy(receipts, all_user_joined, final_query)
    conflict_defects.extend(d_bt)
    verified_facts.extend(f_bt)

    if unverified_defects and not conflict_defects:
        verdict = "HOLD_UNVERIFIED"
        op = EpistemicOpinion(belief=0.02, disbelief=0.08, uncertainty=0.90, base_rate=0.5)
        defects = unverified_defects
    elif conflict_defects:
        verdict = "HOLD_CONFLICT"
        op = EpistemicOpinion(belief=0.01, disbelief=0.95, uncertainty=0.04, base_rate=0.5)
        defects = conflict_defects + unverified_defects
    elif verified_facts:
        verdict = "COMMIT"
        op = EpistemicOpinion(belief=0.95, disbelief=0.01, uncertainty=0.04, base_rate=0.5)
        defects = []
    else:
        verdict = "ABSTAIN_OOD"
        op = EpistemicOpinion(belief=0.0, disbelief=0.0, uncertainty=1.0, base_rate=0.5)
        defects = []

    cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    sfp = slot_fingerprint("subsymbolic_verifier", verdict, str(len(receipts)), str(len(defects)))
    digest_payload = json.dumps({"v": verdict, "d": defects, "f": verified_facts}, sort_keys=True).encode("utf-8")
    mroot = hashlib.blake2s(digest_payload, digest_size=16).digest()
    frame = build_frame_v2(op, slot_fp=sfp, merkle_root=mroot, has_receipt=(len(receipts) > 0))

    mesh_res: dict[str, Any] = {"ok": False, "skipped": not witness_mesh}
    if witness_mesh:
        mesh_res = witness_frames_udp([frame], host=mesh_host, port=mesh_port, timeout_s=0.35)
        if mesh_res.get("ok") and mesh_res.get("frames"):
            frame = mesh_res["frames"][0]
            mesh_res = {k: v for k, v in mesh_res.items() if k != "frames"}

    return VerificationResult(
        verdict=verdict,
        opinion=op,
        defects=defects,
        verified_facts=verified_facts,
        checks_run=checks_run,
        cpu_ms=cpu_ms,
        frame=frame,
        wire64_hex=frame.pack().hex(),
        mesh_witness=mesh_res,
    )
