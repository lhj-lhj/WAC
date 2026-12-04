"""Reading layered JSON configs.

A config file may name parents in ``"extends"`` (a path or list of paths relative to the file).
Values are merged key by key; later parents and the file itself win. Top-level keys starting
with ``_`` are notes and are dropped by the typed parsers.
"""

from __future__ import annotations

from dataclasses import MISSING, fields
import json
from pathlib import Path
from typing import Any

# Keys of a ``paths`` section that are resolved against the file that states them.
PATH_FIELDS = ("dataset", "cache", "output", "flux_checkpoint", "ae_checkpoint", "text_encoder")


def merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; ``override`` wins, and ``null`` replaces a whole subtree."""
    if "mode" in override and "mode" in base and override["mode"] != base["mode"]:
        return dict(override)  # A different tagged variant owns a different set of fields.
    merged = dict(base)
    for key, value in override.items():
        merged[key] = merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def read_config(path: str | Path) -> dict:
    """Read a JSON config, resolving ``extends`` and absolutizing ``paths`` against its own file."""
    path = Path(path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    parents = payload.pop("extends", [])
    for key in PATH_FIELDS:
        value = payload.get("paths", {}).get(key)
        if value is not None:
            payload["paths"][key] = str((path.parent / Path(value).expanduser()).resolve())
    resolved: dict = {}
    for parent in [parents] if isinstance(parents, str) else parents:
        resolved = merge(resolved, read_config(path.parent / parent))
    return merge(resolved, payload)


def section(source: Any, name: str, cls: type) -> Any:
    """Build dataclass ``cls`` from a JSON object, rejecting missing and unknown keys."""
    known = {f.name for f in fields(cls)}
    required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
    if not isinstance(source, dict) or not required <= set(source) or set(source) - known:
        raise ValueError(f"{name}: missing {sorted(required - set(source or ()))}, "
                         f"unknown {sorted(set(source or ()) - known)}")
    return cls(**source)
