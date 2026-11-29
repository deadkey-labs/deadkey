"""Deadkey Universal Repository & Config World-Model Compiler (`deadkey-compile`).

Zero external dependencies. Zero GPU VRAM. Incremental bi-temporal AST + Config + Git compiler
that transforms any source repository into a compact SQLite Schema v2 (`entity_claims`) world-model
secured by a 64-byte `DK-v2` Merkle Provenance Lattice frame.

Why: Coding agents burn 40k-80k tokens repeatedly grepping files and hallucinating renamed symbols
or old port numbers. `deadkey-compile` compiles exact signatures, line spans, config keys, and
Git provenance into `<1 ms` Turn-0 `recall_hybrid` preload — automatically superseding changed
symbols (`CLAIM_TRANSITION`) and corroborating stable ones via Subjective Logic.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+ stdlib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from .epistemic_algebra import EpistemicOpinion
from .epistemic_ir_v2 import ProvenanceLattice, build_frame_v2, slot_fingerprint
from .hdc_index import BitwiseHDCIndex, bytes_to_hv, encode_text_hv, hamming_similarity, hv_to_bytes
from .memory_store import MemoryStore

DEFAULT_SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "node_modules", ".venv", ".venv-train", ".venv-voice", "venv", "env",
    "build", "dist", ".eggs", "htmlcov", ".tox", ".idea", ".vscode",
})
MAX_FILE_BYTES = 512 * 1024  # skip huge generated blobs


def _sha16_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _format_arg(arg: ast.arg) -> str:
    ann = f": {ast.unparse(arg.annotation)}" if getattr(arg, "annotation", None) is not None else ""
    return f"{arg.arg}{ann}"


def _format_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args = node.args
    parts: list[str] = []
    for a in getattr(args, "posonlyargs", []):
        parts.append(_format_arg(a))
    if getattr(args, "posonlyargs", []):
        parts.append("/")
    for a in args.args:
        parts.append(_format_arg(a))
    if args.vararg:
        parts.append("*" + _format_arg(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")
    for a in args.kwonlyargs:
        parts.append(_format_arg(a))
    if args.kwarg:
        parts.append("**" + _format_arg(args.kwarg))
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    sig = f"{prefix}{node.name}({', '.join(parts)}){ret}"
    return sig[:320]


def _git_metadata(repo_root: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
        if sha:
            meta["head_sha"] = sha
        branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
        if branch:
            meta["branch"] = branch
        log = subprocess.check_output(
            ["git", "-C", str(repo_root), "log", "-n", "5", "--oneline"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
        if log:
            meta["recent_commits"] = " | ".join(log.splitlines()[:5])[:500]
    except Exception:
        pass
    return meta


def compile_repo(
    repo_root: Path | str,
    db_path: Path | str,
    *,
    namespace: str | None = None,
    max_files: int = 2000,
) -> dict[str, Any]:
    """Compile a repository into Schema v2 `entity_claims` + 64-byte `DK-v2` Merkle provenance frame."""
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository path not found: {root}")
    ns = (namespace or root.name or "repo").strip()
    dbp = Path(db_path).resolve()
    dbp.parent.mkdir(parents=True, exist_ok=True)

    store = MemoryStore(dbp)
    store.conn.execute(
        """CREATE TABLE IF NOT EXISTS entity_claims_hdc (
            claim_id TEXT PRIMARY KEY,
            namespace TEXT NOT NULL,
            hv BLOB NOT NULL
        )"""
    )
    store.conn.execute("CREATE INDEX IF NOT EXISTS idx_ec_hdc_ns ON entity_claims_hdc(namespace)")
    store.conn.commit()
    lattice = ProvenanceLattice()

    files_scanned = 0
    raw_bytes = 0
    claims_inserted = 0
    claims_corroborated = 0
    claims_superseded = 0
    py_modules = 0
    py_classes = 0
    py_functions = 0
    config_files = 0
    doc_files = 0

    def _commit(etype: str, ekey: str, pred: str, val: Any, rhash: str) -> str:
        nonlocal claims_inserted, claims_corroborated, claims_superseded
        res = store.upsert_claim(
            namespace=ns,
            entity_type=etype,
            entity_key=ekey,
            predicate=pred,
            value=val,
            evidence_weight=6.0,
            receipt_hash=rhash,
            source="deadkey_compile",
            mode="supersede",
        )
        act = str(res.get("action") or "")
        cid = str(res.get("id") or "")
        if act in ("inserted", "superseded") and cid:
            val_preview = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, sort_keys=True)
            hv_blob = hv_to_bytes(encode_text_hv(f"{ekey} {ekey} {etype} {pred} {val_preview[:300]}"[:1200]))
            store.conn.execute(
                "INSERT OR REPLACE INTO entity_claims_hdc (claim_id, namespace, hv) VALUES (?, ?, ?)",
                (cid, ns, hv_blob),
            )
            retired = res.get("retired_id")
            if retired:
                store.conn.execute("DELETE FROM entity_claims_hdc WHERE claim_id = ?", (str(retired),))
        if act == "inserted":
            claims_inserted += 1
        elif act == "corroborated":
            claims_corroborated += 1
        elif act == "superseded":
            claims_superseded += 1
        return act

    try:
        # 1. Git provenance (if inside a git repo)
        gmeta = _git_metadata(root)
        if gmeta:
            gbytes = json.dumps(gmeta, sort_keys=True).encode("utf-8")
            _, gdig = lattice.add_leaf("git_meta", gbytes)
            for k, v in gmeta.items():
                _commit("git_repo", ns, k, v, gdig[:6].hex())

        # 2. Deterministic sorted file walk
        candidates: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_SKIP_DIRS and not d.startswith(".venv"))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix.lower() in {".py", ".json", ".toml", ".md"}:
                    candidates.append(p)
                    if len(candidates) >= max_files:
                        break
            if len(candidates) >= max_files:
                break

        for p in candidates:
            try:
                sz = p.stat().st_size
                if sz > MAX_FILE_BYTES or sz == 0:
                    continue
                raw = p.read_bytes()
            except OSError:
                continue

            files_scanned += 1
            raw_bytes += len(raw)
            rel = p.relative_to(root).as_posix()
            fsha = _sha16_bytes(raw)
            lattice.add_leaf(f"file:{rel}", raw)
            text = raw.decode("utf-8", errors="ignore")
            suf = p.suffix.lower()

            if suf == ".py":
                py_modules += 1
                try:
                    tree = ast.parse(text, filename=rel)
                except SyntaxError:
                    _commit("py_module", rel, "parse_status", "syntax_error", fsha[:12])
                    continue

                line_count = text.count("\n") + (0 if text.endswith("\n") else 1)
                doc = (ast.get_docstring(tree) or "").strip().splitlines()[0][:240] if ast.get_docstring(tree) else ""
                _commit("py_module", rel, "file_receipt", {"bytes": len(raw), "lines": line_count, "sha16": fsha}, fsha[:12])
                if doc:
                    _commit("py_module", rel, "summary", doc, fsha[:12])

                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                        py_functions += 1
                        sig = _format_func_sig(node)
                        span = f"L{node.lineno}-L{getattr(node, 'end_lineno', node.lineno)}"
                        _commit("py_function", f"{rel}::{node.name}", "signature", f"{sig} [{span}]", fsha[:12])
                    elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                        py_classes += 1
                        bases = [ast.unparse(b) for b in node.bases] if node.bases else []
                        methods = [
                            m.name for m in node.body
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")
                        ][:20]
                        span = f"L{node.lineno}-L{getattr(node, 'end_lineno', node.lineno)}"
                        _commit(
                            "py_class",
                            f"{rel}::{node.name}",
                            "structure",
                            {"bases": bases, "methods": methods, "span": span},
                            fsha[:12],
                        )

            elif suf == ".toml" and tomllib is not None:
                config_files += 1
                try:
                    data = tomllib.loads(text)
                except Exception:
                    continue
                proj = data.get("project") if isinstance(data.get("project"), dict) else None
                if proj:
                    if "name" in proj:
                        _commit("config", rel, "project_name", str(proj["name"]), fsha[:12])
                    if "version" in proj:
                        _commit("config", rel, "project_version", str(proj["version"]), fsha[:12])
                    if isinstance(proj.get("scripts"), dict):
                        _commit("config", rel, "cli_scripts", proj["scripts"], fsha[:12])
                    if isinstance(proj.get("dependencies"), list):
                        _commit("config", rel, "dependencies", proj["dependencies"], fsha[:12])
                else:
                    _commit("config", rel, "top_keys", sorted(list(data.keys()))[:25], fsha[:12])

            elif suf == ".json":
                config_files += 1
                try:
                    data = json.loads(text)
                except Exception:
                    continue
                if isinstance(data, dict):
                    _commit("config", rel, "top_keys", sorted(list(data.keys()))[:25], fsha[:12])
                elif isinstance(data, list):
                    _commit("config", rel, "item_count", len(data), fsha[:12])

            elif suf == ".md":
                doc_files += 1
                headings = [
                    f"L{idx}: {ln.strip()}"
                    for idx, ln in enumerate(text.splitlines(), 1)
                    if re.match(r"^#{1,3}\s+\S", ln)
                ][:20]
                if headings:
                    _commit("doc_index", rel, "headings", headings, fsha[:12])

        merkle_root = lattice.root()
        repo_op = EpistemicOpinion.from_evidence(
            positive=max(4.0, float(files_scanned)),
            negative=0.0,
            receipt_hash=merkle_root[:6].hex(),
        )
        frame = build_frame_v2(
            repo_op,
            slot_fp=slot_fingerprint(ns, "git_repo", ns, "merkle_root"),
            merkle_root=merkle_root,
            has_receipt=True,
        )
        merkle_act = _commit("git_repo", ns, "merkle_root_hex", merkle_root.hex(), merkle_root[:6].hex())
        if merkle_act != "corroborated":
            _commit("git_repo", ns, "dk_v2_frame_hex", frame.pack().hex(), merkle_root[:6].hex())
        store.conn.commit()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        db_bytes = dbp.stat().st_size if dbp.exists() else 0
        return {
            "ok": True,
            "namespace": ns,
            "repo_root": str(root),
            "db_path": str(dbp),
            "elapsed_ms": elapsed_ms,
            "files_scanned": files_scanned,
            "raw_source_bytes": raw_bytes,
            "est_raw_tokens": raw_bytes // 4,
            "db_bytes": db_bytes,
            "compression_ratio": round(raw_bytes / max(1, db_bytes), 2),
            "counts": {
                "py_modules": py_modules,
                "py_classes": py_classes,
                "py_functions": py_functions,
                "config_files": config_files,
                "doc_files": doc_files,
            },
            "claims": {
                "inserted": claims_inserted,
                "corroborated": claims_corroborated,
                "superseded": claims_superseded,
            },
            "merkle_root_hex": merkle_root.hex(),
            "dk_v2_frame_bytes": len(frame.pack()),
            "dk_v2_frame_hex": frame.pack().hex(),
            "gpu_vram_mib": 0,
        }
    finally:
        store.close()


def query_repo_hybrid(
    db_path: Path | str,
    query: str,
    *,
    namespace: str | None = None,
    k: int = 6,
    use_hdc: bool = True,
) -> dict[str, Any]:
    """Turn-0 Repo Query fusing exact SQLite FTS5 + 4,096-bit Bitwise HDC RRF (<2 ms CPU, 0 MiB VRAM)."""
    t0 = time.perf_counter()
    st = MemoryStore(Path(db_path))
    try:
        fts_raw = st.query_claims(query, namespace=namespace, k=max(k * 2, 10))
        fts_hits = [
            {
                "id": c["id"],
                "entity_type": c["entity_type"],
                "entity_key": c["entity_key"],
                "predicate": c["predicate"],
                "value": c["value"],
                "opinion": c["opinion"],
                "text": f"[{c['entity_type']} | {c['entity_key']}.{c['predicate']}] {c['value']}",
            }
            for c in fts_raw
        ]

        hdc_hits: list[dict[str, Any]] = []
        if use_hdc:
            q_hv = encode_text_hv(query)
            where = ["c.status = 'ACTIVE'"]
            params: list[Any] = []
            if namespace:
                where.append("h.namespace = ?")
                params.append(namespace)
            rows = st.conn.execute(
                f"""SELECT h.claim_id, h.hv, c.entity_type, c.entity_key, c.predicate, c.value_json,
                           c.belief, c.disbelief, c.uncertainty, c.base_rate
                    FROM entity_claims_hdc h
                    JOIN entity_claims c ON c.id = h.claim_id
                    WHERE {' AND '.join(where)}""",
                params,
            ).fetchall()
            scored: list[tuple[float, Any]] = []
            for r in rows:
                sim = hamming_similarity(q_hv, bytes_to_hv(bytes(r["hv"])))
                if sim >= 0.05:
                    scored.append((sim, r))
            scored.sort(key=lambda x: x[0], reverse=True)
            for sim, r in scored[: max(k * 2, 10)]:
                try:
                    val = json.loads(r["value_json"])
                except Exception:
                    val = r["value_json"]
                hdc_hits.append(
                    {
                        "id": r["claim_id"],
                        "hdc_sim": round(sim, 4),
                        "entity_type": r["entity_type"],
                        "entity_key": r["entity_key"],
                        "predicate": r["predicate"],
                        "value": val,
                        "text": f"[{r['entity_type']} | {r['entity_key']}.{r['predicate']}] {val}",
                    }
                )

        fused = BitwiseHDCIndex.fuse_rrf(fts_hits, hdc_hits, k=k) if use_hdc else fts_hits[:k]
        lines = ["### Verified Repo World-Model (FTS5 + 4096-bit Bitwise HDC, 0 MiB VRAM)"]
        for h in fused:
            src = h.get("match_source", "fts5")
            sim_tag = f" hdc={h['hdc_sim']:.2f}" if h.get("hdc_sim") is not None else ""
            lines.append(f"- [{src}{sim_tag}] {h['text']}")
        return {
            "ok": True,
            "query": query,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "fts_count": len(fts_hits),
            "hdc_count": len(hdc_hits),
            "hits": fused,
            "formatted_context": "\n".join(lines),
        }
    finally:
        st.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deadkey 0-VRAM Universal Repository World-Model Compiler.")
    ap.add_argument("repo", nargs="?", default=".", help="Path to repository root (default: .)")
    ap.add_argument("--db", default="./deadkey_repo_world_model.db", help="Output SQLite Schema v2 DB path")
    ap.add_argument("--namespace", default=None, help="Optional Schema v2 namespace")
    ap.add_argument("--query", default=None, help="Optional instant Turn-0 FTS5+HDC hybrid query after compile")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    rep = compile_repo(args.repo, args.db, namespace=args.namespace)
    if args.query:
        rep["query_result"] = query_repo_hybrid(args.db, args.query, namespace=rep["namespace"], k=6, use_hdc=True)

    if args.as_json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(f"=== Deadkey Repo Compiler ({rep['elapsed_ms']} ms, 0 MiB VRAM) ===")
        print(
            f"  Scanned {rep['files_scanned']} files ({rep['raw_source_bytes']:,} B, ~{rep['est_raw_tokens']:,} tokens) "
            f"-> {rep['db_bytes']:,} B SQLite ({rep['compression_ratio']}x)"
        )
        print(f"  AST/Config: {rep['counts']} | Claims: {rep['claims']}")
        print(f"  DK-v2 64B Frame: {rep['dk_v2_frame_hex'][:32]}... | Merkle Root: {rep['merkle_root_hex']}")
        if "query_result" in rep:
            qr = rep["query_result"]
            print(f"\n  Turn-0 Hybrid Query ({qr['elapsed_ms']} ms):")
            print(qr["formatted_context"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
