# Drop-In Integration: Hermes Agent, Antigravity, Claude Desktop & Cursor

Install Deadkey (zero external Python dependencies, `0 MiB` GPU VRAM):

```bash
pip install deadkey
```

## 1. MCP Server Registration (`deadkey-mcp`)
Merge `deploy/hermes_mcp_config.json` into your Hermes Agent, Antigravity (`~/.gemini/config/mcp_config.json`), Claude Desktop, or Cursor MCP configuration:

```json
{
  "mcpServers": {
    "deadkey": {
      "command": "deadkey-mcp",
      "args": ["--db", "./deadkey_memory.db", "--root", "."]
    }
  }
}
```

### Exposed MCP Tools (5 Tools, `<0.05 ms` Memory & `~0.01 ms` Tier-1 Gate)
1. `memory_recall` — Bi-temporal valid-time FTS5/RRF recall (`0 MiB` VRAM, superseded/disproved records excluded by default).
2. `memory_record` — Append verified observations or semantic facts with valid-time stamps.
3. `memory_supersede` — Retire stale facts (`SUPERSEDENCE` / `DISPROVAL`) so superseded state never poisons context.
4. `verify_file_receipt` — Deterministic Disk-Equals-Truth file receipt (exact bytes, lines, SHA-256).
5. `epistemic_check` — Audit any draft response against immutable `EvidenceReceipt`s (optional Tier-2 local semantic critic).

## 2. Drop-In OpenAI Epistemic Proxy (Alternative to MCP)
Point Hermes or any OpenAI-compatible client at `http://127.0.0.1:8770/v1`:

```bash
deadkey-proxy --upstream http://127.0.0.1:11455 --port 8770 --db ./deadkey_memory.db --root .
```
