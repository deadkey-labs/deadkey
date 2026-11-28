# AGENTS.md — Deadkey Contributor & Coding-Agent Contract

Welcome! This file defines the engineering invariants for contributors and coding agents (Antigravity, Claude Code, Cursor, Hermes) working on **Deadkey** (`deadkey-labs/deadkey`, Apache-2.0).

## Core Invariants
1. **Zero External Runtime Dependencies:** Core `deadkey/` modules MUST use Python 3.10+ standard library only (`pyproject.toml` `dependencies = []`). Optional PyTorch/TRL scripts live cleanly isolated in training utilities.
2. **0 MiB GPU VRAM for Memory:** `deadkey/memory_store.py` and `deadkey/epistemic_algebra.py` must run purely on CPU + SQLite WAL/FTS5 with zero GPU memory footprint.
3. **Disk-Equals-Truth:** Never fabricate benchmark metrics, file sizes, or test outputs. Every published result in `README.md` must have a matching raw JSON receipt in `data/`.
4. **Honest Scope & Negative Findings:** Never claim universal 100% accuracy from small probe sets. Report exact sample sizes, confidence intervals, p-values, and negative/null results honestly.
5. **DCO Sign-Off:** Sign commits with `git commit -s` per `CONTRIBUTING.md`.

## Mandatory Local Checks
```bash
python -m bench.demo_break_vs_hold
python -m bench.reproduce_all --quick
python -m unittest discover -s tests
```
