"""Typed configuration of rollout adaptation (Stage2).

A config is one JSON file::

    base_config    pretraining config of the source checkpoint (path relative to this file)
    weights        Stage1 export to adapt            eval_dataset   policy rollouts
    output         run directory                     name           run / tracker name
    data, objective, optimization                    sections below

``weights``, ``eval_dataset`` and ``output`` may be left out of the file and given on the command
line. Unknown keys are rejected; ``extends`` and ``_notes`` work as in the pretraining configs.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from wac.config.io import read_config, section
from wac.config.pretrain import (
    TrainConfig,
    dump_config as dump_pretrain,
    load_config as load_pretrain,
    parse_config as parse_pretrain,
)

ROOT = Path(__file__).resolve().parents[3]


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


DEFAULT_LOSS_WEIGHTS = dict(action_loss=0., image_loss=.5, future_state_loss=.4, reward_loss=.1, cont_loss=.1,
                            value_loss=.1, q_loss=.1)
WORLD_VALUE_RANKS = 8


@dataclass(frozen=True)
class Data:
    include_tasks: tuple[str, ...] | None = None    # adapt on these tasks only
    terminal_fraction: float = 0.02                 # forced successful-terminal anchors, as a share of the rows
    # RoboTwin: prepared rollout caches
    eval_cache: Path | None = None
    dataset_meta: Path | None = None
    expert_text_cache: Path | None = None


@dataclass(frozen=True)
class Objective:
    """Stage2 always inherits the Stage1 reward definition, balance and per-step TD discount."""

    cont_balance_alpha: float | None = None         # class balance of the continuation loss
    loss_weights: dict = field(default_factory=lambda: dict(DEFAULT_LOSS_WEIGHTS))


@dataclass(frozen=True)
class Optimization:
    gpus: tuple[int, ...]
    microbatch: int                                 # rows per GPU and forward pass (two rows per pair)
    global_batch: int
    max_steps: int
    seed: int = 42
    lr: float = 1e-5                                # reached after warmup
    lr_floor: float = 1e-6                          # warmup start and cosine floor (reached at the last step)
    warmup_steps: int = 500
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    checkpoint_interval: int = 1000
    checkpoint_keep: int | None = 2                 # newest checkpoints kept; null keeps all
    protected_checkpoint_steps: tuple[int, ...] = ()
    log_with: str | None = None                     # "wandb" or null
    tracker_mode: str = "offline"

    @property
    def accumulation(self) -> int:
        return self.global_batch // (len(self.gpus) * self.microbatch)


@dataclass(frozen=True)
class AdaptationConfig:
    base_config: Path
    base: TrainConfig
    name: str
    data: Data
    objective: Objective
    optimization: Optimization
    weights: Path | None = None
    eval_dataset: Path | None = None
    output: Path | None = None
    test_only: bool = False                         # label of a validation run

    def __post_init__(self) -> None:
        d, obj, o = self.data, self.objective, self.optimization
        check_run(o)
        robotwin = self.base.data.dataset_profile == "robotwin50"
        if not 0 <= d.terminal_fraction <= .5:
            raise ValueError("Invalid terminal_fraction")
        extras = (d.eval_cache, d.dataset_meta, d.expert_text_cache)
        if robotwin and None in extras:
            raise ValueError("RoboTwin adaptation needs eval_cache, dataset_meta "
                             "and expert_text_cache")
        if not robotwin and any(x is not None for x in extras):
            raise ValueError("eval_cache, dataset_meta and expert_text_cache are RoboTwin settings")
        targets = self.base.objectives
        if (targets.td.mode != "step_cost" or targets.reward_prediction_mode != "linear_mse"
                or targets.loss_weights["value_loss"] <= 0 or targets.loss_weights["reward_loss"] <= 0):
            raise ValueError("Stage2 requires a Stage1 frame reward head and step_cost V")
        if targets.loss_weights["q_loss"] <= 0:
            raise ValueError("Stage2 requires a Stage1 world Q head")
        if obj.cont_balance_alpha is not None and not 0 <= obj.cont_balance_alpha <= 1:
            raise ValueError("cont_balance_alpha must be null or in [0, 1]")
        weights = obj.loss_weights
        if weights.keys() != DEFAULT_LOSS_WEIGHTS.keys() or not all(
                type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in weights.values()):
            raise ValueError(f"Expected finite nonnegative loss weights for {sorted(DEFAULT_LOSS_WEIGHTS)}")
        if weights["action_loss"] != 0 or weights["value_loss"] <= 0 or weights["q_loss"] <= 0:
            raise ValueError("Stage2 requires positive value_loss and q_loss with action_loss set to zero")
        allowed_rows = (32, 48) if robotwin else (32,)
        if len(o.gpus) != WORLD_VALUE_RANKS or o.microbatch * o.accumulation not in allowed_rows:
            raise ValueError(f"Stage2 is sampled for {WORLD_VALUE_RANKS} GPUs x "
                             f"{' or '.join(map(str, allowed_rows))} rows per optimizer step")
        if o.microbatch % 2 or (o.microbatch * o.accumulation) % 4:
            raise ValueError("Paired rows need an even microbatch and a per-GPU batch divisible by four")
        if not (0 < o.lr_floor <= o.lr and o.warmup_steps >= 0):
            raise ValueError("Need 0 < lr_floor <= lr and a nonnegative warmup_steps")

    def require_paths(self) -> None:
        """Raise unless every path a run needs is set (in the file or on the command line)."""
        missing = [key for key in ("weights", "eval_dataset", "output") if getattr(self, key) is None]
        if missing:
            raise ValueError(f"Set {missing} in the config or on the command line")


SECTIONS = dict(data=Data, objective=Objective, optimization=Optimization)


def parse_config(payload: dict) -> AdaptationConfig:
    check_keys(payload, {"base_config", "base", "name", "test_only", "weights", "eval_dataset", "output", *SECTIONS},
               name="adaptation config")
    if "name" not in payload:
        raise ValueError("adaptation config: missing name")
    base_config, base = resolve_base(payload)
    data = dict(payload.get("data", {}))
    for key in ("eval_cache", "dataset_meta", "expert_text_cache"):
        data[key] = optional_path(data, key)
    sections = build_sections(dict(payload, data=data), SECTIONS, name="adaptation")
    return AdaptationConfig(base_config=base_config, base=base, name=payload["name"],
                            weights=optional_path(payload, "weights"),
                            eval_dataset=optional_path(payload, "eval_dataset"),
                            output=optional_path(payload, "output"), test_only=bool(payload.get("test_only", False)),
                            **sections)


def load_config(path: str | Path) -> AdaptationConfig:
    payload = {k: v for k, v in read_config(path).items() if not k.startswith("_")}
    directory = Path(path).resolve().parent
    for values, keys in ((payload, ("base_config", "weights", "eval_dataset", "output")),
                         (payload.get("data", {}), ("dataset_meta", "expert_text_cache", "eval_cache"))):
        for key in keys:
            if values.get(key) is not None:
                values[key] = str((directory / Path(values[key]).expanduser()).resolve())
    return parse_config(payload)


def dump_config(config: AdaptationConfig) -> dict:
    """JSON-serializable, fully resolved form; ``parse_config`` reads it back."""
    values = asdict(config)
    values["base"] = dump_pretrain(config.base)
    return json.loads(json.dumps(values, default=str))
