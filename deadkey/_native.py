"""Optional Rust native extension loader (`_deadkey_core`) with automatic pure-Python fallback.

Set `DEADKEY_PURE_PYTHON=1` to force the zero-dependency Python standard-library path
(useful for cross-checking bit-exact parity or running in restricted environments).
"""
from __future__ import annotations

import os
from typing import Any

_LOADED_MODULE: Any = None
_IMPORT_ATTEMPTED: bool = False


def _pure_python_forced() -> bool:
    val = os.environ.get("DEADKEY_PURE_PYTHON", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def get_native_core() -> Any:
    """Return the compiled Rust `_deadkey_core` module if installed and not disabled, else `None`."""
    global _LOADED_MODULE, _IMPORT_ATTEMPTED
    if _pure_python_forced():
        return None
    if not _IMPORT_ATTEMPTED:
        _IMPORT_ATTEMPTED = True
        try:
            import _deadkey_core  # type: ignore[import-not-found]

            _LOADED_MODULE = _deadkey_core
        except Exception:
            _LOADED_MODULE = None
    return _LOADED_MODULE


def native_available() -> bool:
    """Return True iff the compiled Rust `_deadkey_core` fast-path is active."""
    return get_native_core() is not None


def native_backend_info() -> dict[str, Any]:
    """Describe the active acceleration backend (`rust_pyo3` vs `pure_python`)."""
    mod = get_native_core()
    if mod is not None:
        caps = "unknown"
        try:
            caps = str(mod.native_caps())
        except Exception:
            pass
        return {
            "available": True,
            "backend": "rust_pyo3",
            "version": str(getattr(mod, "__version__", "unknown")),
            "simd_caps": caps,
            "forced_pure_python": False,
        }
    return {
        "available": False,
        "backend": "pure_python",
        "version": None,
        "simd_caps": "python_stdlib",
        "forced_pure_python": _pure_python_forced(),
    }
