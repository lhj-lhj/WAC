"""Configuration helpers for rollout adaptation."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from wac.config.io import read_config, section
from wac.config.pretrain import TrainConfig, dump_config as dump_pretrain, load_config as load_pretrain
from wac.config.pretrain import parse_config as parse_pretrain

ROOT = Path(__file__).resolve().parents[3]
PROFILES = ("dexjoco_mixed8", "robotwin50")


def read_stage_config(path: str | Path) -> dict:
    """Read a stage config (``extends`` resolved), dropping top-level notes (keys starting with ``_``)."""
    return {key: value for key, value in read_config(path).items() if not key.startswith("_")}


def resolve_base(payload: dict) -> tuple[Path, TrainConfig]:
    """The pretraining config a stage builds on.

    ``base_config`` is a path relative to the repository root, or absolute. A resolved stage
    config additionally embeds the typed pretraining config as ``base``; it then wins, so a
    launched run never depends on later edits of the file.
    """
    if "base_config" not in payload:
        raise ValueError("A stage config names its pretraining config in base_config")
    path = Path(payload["base_config"])
    path = path if path.is_absolute() else ROOT / path
    base = parse_pretrain(payload["base"]) if payload.get("base") is not None else load_pretrain(path)
    if base.data.dataset_profile not in PROFILES:
        raise ValueError(f"Rollout adaptation supports the profiles {PROFILES}")
    return path, base


def build_sections(payload: dict, classes: dict[str, type], *, name: str) -> dict[str, Any]:
    """Typed sections of a stage config; a section may be omitted when all its fields have defaults."""
    return {key: section(_tuples(payload.get(key, {}), cls), f"{name}.{key}", cls) for key, cls in classes.items()}


def _tuples(values: Any, cls: type) -> Any:
    """JSON arrays become tuples for the sequence-typed fields of ``cls``."""
    if not isinstance(values, dict):
        return values
    sequences = {f.name for f in fields(cls) if "tuple" in str(f.type)}
    return {key: tuple(value) if key in sequences and isinstance(value, list) else value
            for key, value in values.items()}


def optional_path(payload: dict, key: str) -> Path | None:
    value = payload.get(key)
    return None if value is None else Path(value)


def check_keys(payload: dict, allowed: set[str], *, name: str) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"{name}: unknown keys {sorted(unknown)}")


def check_batching(gpus: tuple, microbatch: int, global_batch: int) -> None:
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise ValueError("Specify distinct GPU IDs")
    if microbatch < 1 or global_batch % (len(gpus) * microbatch):
        raise ValueError("global_batch must be divisible by GPUs * microbatch")


def check_run(optimization) -> None:
    """Validate the settings every stage's optimization section has."""
    o = optimization
    check_batching(o.gpus, o.microbatch, o.global_batch)
    if min(o.max_steps, o.checkpoint_interval, o.seed) < 1 or o.max_grad_norm <= 0:
        raise ValueError("Invalid step, checkpoint, seed or gradient-clip setting")
    if o.checkpoint_keep is not None and o.checkpoint_keep < 1:
        raise ValueError("checkpoint_keep must be positive, or null to keep every checkpoint")
    if any(type(step) is not int or not 0 < step <= o.max_steps for step in o.protected_checkpoint_steps):
        raise ValueError("protected_checkpoint_steps must be optimizer steps of this run")
    if o.log_with not in (None, "wandb") or o.tracker_mode not in ("offline", "online"):
        raise ValueError("log_with is null or 'wandb'; tracker_mode is 'offline' or 'online'")
    if not (len(o.betas) == 2 and 0 <= min(o.betas) and max(o.betas) < 1 and o.eps > 0 and o.weight_decay >= 0):
        raise ValueError("Invalid AdamW settings")


def dump_stage_config(config) -> dict:
    """JSON-serializable, fully resolved form of a stage config (the pretraining config embedded as ``base``)."""
    values = asdict(config)
    values["base"] = dump_pretrain(config.base)
    return json.loads(json.dumps(values, default=str))
