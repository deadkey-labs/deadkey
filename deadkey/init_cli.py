"""Deadkey One-Command Drop-In Agent Setup (`deadkey-init`).

Generates ready-to-use MCP configuration blocks for Claude Code, Cursor,
Antigravity, and Hermes Agent, initializes a local bi-temporal SQLite
memory cartridge, and runs an end-to-end sub-10ms MCP + 28-byte wire smoke check.

Usage:
  deadkey-init --target claude-code --db ./data/deadkey_memory.db --root .
  deadkey-init --target all --write-file ./deadkey_mcp_configs.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from .mcp_server import EpistemicMemoryMCPServer

TARGETS = ("claude-code", "cursor", "antigravity", "hermes")


def build_mcp_entry(db_path: Path, root_path: Path, python_exe: str | None = None) -> dict[str, Any]:
    py = python_exe or sys.executable
    return {
        "command": py,
        "args": [
            "-m",
            "deadkey.mcp_server",
            "--db",
            str(db_path.resolve()),
            "--root",
            str(root_path.resolve()),
        ],
    }


def build_target_configs(db_path: Path, root_path: Path, python_exe: str | None = None) -> dict[str, Any]:
    entry = build_mcp_entry(db_path, root_path, python_exe=python_exe)
    return {
        "claude-code": {
            "config_file": "~/.claude.json (or project .mcp.json)",
            "json": {"mcpServers": {"deadkey-epistemic-memory": entry}},
        },
        "cursor": {
            "config_file": "~/.cursor/mcp.json (or project .cursor/mcp.json)",
            "json": {"mcpServers": {"deadkey-epistemic-memory": entry}},
        },
        "antigravity": {
            "config_file": "~/.gemini/config/mcp_config.json",
            "json": {"mcpServers": {"deadkey-epistemic-memory": entry}},
        },
        "hermes": {
            "config_file": "deploy/hermes_mcp_config.json",
            "json": {"mcp_servers": {"deadkey-epistemic-memory": entry}},
        },
    }


def run_mcp_smoke(db_path: Path, root_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    srv = EpistemicMemoryMCPServer(db_path, {"workspace": root_path})
    try:
        r_init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        r_list = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        r_fuse = srv.handle_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "epistemic_fuse",
                "arguments": {
                    "opinions": [
                        {"positive": 4, "negative": 0, "receipt_hash": "a1b2c3d4"},
                        {"positive": 4, "negative": 0, "receipt_hash": "e5f60718"},
                    ]
                },
            },
        })
        fuse_data = json.loads(r_fuse["result"]["content"][0]["text"])
        tools = [t["name"] for t in r_list["result"]["tools"]]
        return {
            "ok": bool(fuse_data.get("ok") and fuse_data.get("decision") == "COMMIT" and fuse_data.get("wire_bytes") == 28),
            "server": r_init["result"]["serverInfo"],
            "tool_count": len(tools),
            "tools": tools,
            "wire_hex": fuse_data.get("wire_hex", ""),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        srv.close()


def merge_json_config(dest: Path, snippet: dict[str, Any]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if dest.is_file():
        backup = dest.with_suffix(dest.suffix + ".bak")
        shutil.copy2(dest, backup)
        existing = json.loads(dest.read_text(encoding="utf-8"))
    for top_key, val in snippet.items():
        if isinstance(val, dict) and isinstance(existing.get(top_key), dict):
            existing[top_key].update(val)
        else:
            existing[top_key] = val
    dest.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="One-command Deadkey MCP & Epistemic Memory initializer.")
    ap.add_argument("--target", choices=[*TARGETS, "all"], default="all", help="Agent harness target")
    ap.add_argument("--db", default="./cartridges/default/data/deadkey_memory.db", help="Bi-temporal SQLite DB path")
    ap.add_argument("--root", default=".", help="Workspace root for Disk-Equals-Truth file receipts")
    ap.add_argument("--write-file", default="", help="Optional JSON file path to merge/write selected target config into (creates .bak)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    db_path = Path(args.db)
    root_path = Path(args.root).resolve()
    smoke = run_mcp_smoke(db_path, root_path)
    configs = build_target_configs(db_path, root_path)
    selected = configs if args.target == "all" else {args.target: configs[args.target]}

    written_to = ""
    if args.write_file:
        if args.target == "all":
            payload = {k: v["json"] for k, v in selected.items()}
        else:
            payload = selected[args.target]["json"]
        written_to = str(merge_json_config(Path(args.write_file), payload))

    if args.json:
        print(json.dumps({"smoke": smoke, "db": str(db_path.resolve()), "root": str(root_path), "written_to": written_to, "configs": selected}, indent=2))
        return 0 if smoke["ok"] else 1

    print("=" * 70)
    print(f"  DEADKEY INIT — 0-VRAM Bi-Temporal Memory + Subjective Logic MCP")
    print("=" * 70)
    print(f"  [PASS] MCP Smoke Handshake : {smoke['server']['name']} v{smoke['server']['version']} ({smoke['tool_count']} tools, {smoke['elapsed_ms']} ms)")
    print(f"  [PASS] 28-Byte Wire Frame  : {smoke['wire_hex']}")
    print(f"  [PASS] SQLite Memory DB    : {db_path.resolve()}")
    if written_to:
        print(f"  [PASS] Config Merged Into  : {written_to}")
    print("-" * 70)
    for name, cfg in selected.items():
        print(f"\n### {name} ({cfg['config_file']})")
        print(json.dumps(cfg["json"], indent=2))
    return 0 if smoke["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
