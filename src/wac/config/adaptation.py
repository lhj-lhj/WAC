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

import math
from dataclasses import dataclass, field
from pathlib import Path

from wac.config.posttrain import (
    build_sections, check_keys, check_run, dump_stage_config, optional_path, read_stage_config, resolve_base,
)
from wac.config.pretrain import TrainConfig

LOSSES = ("action_loss", "image_loss", "future_state_loss", "reward_loss", "cont_loss", "value_loss")
DEFAULT_LOSS_WEIGHTS = dict(action_loss=1., image_loss=.5, future_state_loss=.4, reward_loss=.1, cont_loss=.1,
                            value_loss=.1)
# World/value-only adaptation draws a fixed 3 expert + 13 rollout pairs on each of 8 ranks.
WORLD_VALUE_RANKS, WORLD_VALUE_LOCAL_ROWS = 8, 32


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
    reward_smoothing: dict                          # Gaussian reward targets, see wac.dataloader.rewards
    # Adapt only the world model and V with endpoint-discounted chunk rewards; the actor is not imitated.
    world_value_only: bool = False
    gamma_step: float | None = None                 # world_value_only: discount per control step
    td_gamma: float | None = None                   # frame rewards: discount between a row and its chunk endpoint
    reward_head_init: str = "preserve"              # keep the learned reward readout, or "zero" it
    reward_balance_alpha: float | None = None       # class balance of the reward loss (null: plain mean)
    cont_balance_alpha: float | None = None         # class balance of the continuation loss
    loss_weights: dict = field(default_factory=lambda: dict(DEFAULT_LOSS_WEIGHTS))

    @property
    def reward_aggregation(self) -> str:
        return "endpoint_discounted_chunk" if self.world_value_only else "frame"

    @property
    def discount(self) -> float:
        """Discount of the paired TD target: per control step (world/value-only) or per chunk."""
        if self.world_value_only:
            return self.gamma_step
        return 0.99 if self.td_gamma is None else self.td_gamma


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
        from wac.dataloader.rewards import validate_smoothing
        d, obj, o = self.data, self.objective, self.optimization
        check_run(o)
        robotwin = self.base.data.dataset_profile == "robotwin50"
        if not 0 <= d.terminal_fraction < 1:
            raise ValueError("Invalid terminal_fraction")
        extras = (d.eval_cache, d.dataset_meta, d.expert_text_cache)
        if robotwin and (None in extras or not obj.world_value_only):
            raise ValueError("RoboTwin adaptation is world/value-only and needs eval_cache, dataset_meta "
                             "and expert_text_cache")
        if not robotwin and any(x is not None for x in extras):
            raise ValueError("eval_cache, dataset_meta and expert_text_cache are RoboTwin settings")
        if validate_smoothing(obj.reward_smoothing) is None:
            raise ValueError("Adaptation predicts Gaussian linear-MSE rewards: set objective.reward_smoothing")
        if obj.reward_head_init not in ("preserve", "zero"):
            raise ValueError("reward_head_init must be 'preserve' or 'zero'")
        for alpha in (obj.reward_balance_alpha, obj.cont_balance_alpha):
            if alpha is not None and not 0 <= alpha <= 1:
                raise ValueError("Balance alphas must be null or in [0, 1]")
        weights = obj.loss_weights
        if set(weights) != set(LOSSES) or not all(math.isfinite(w) and w >= 0 for w in weights.values()):
            raise ValueError(f"loss_weights must give finite nonnegative values for exactly {sorted(LOSSES)}")
        if obj.world_value_only:
            if obj.gamma_step is None or not 0 < obj.gamma_step <= 1 or obj.td_gamma is not None:
                raise ValueError("world_value_only discounts per control step: set gamma_step, not td_gamma")
            if weights["action_loss"] != 0 or obj.reward_head_init != "preserve":
                raise ValueError("world_value_only has no action loss and preserves the reward readout")
            if len(o.gpus) != WORLD_VALUE_RANKS or o.microbatch * o.accumulation != WORLD_VALUE_LOCAL_ROWS:
                raise ValueError(f"world_value_only is sampled for {WORLD_VALUE_RANKS} GPUs x "
                                 f"{WORLD_VALUE_LOCAL_ROWS} rows per optimizer step")
        elif obj.gamma_step is not None or (obj.td_gamma is not None and not 0 < obj.td_gamma <= 1):
            raise ValueError("Frame-reward adaptation discounts per chunk: set td_gamma in (0, 1], not gamma_step")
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
    payload = read_stage_config(path)
    directory = Path(path).resolve().parent
    for values, keys in ((payload, ("base_config", "weights", "eval_dataset", "output")),
                         (payload.get("data", {}), ("dataset_meta", "expert_text_cache", "eval_cache"))):
        for key in keys:
            if values.get(key) is not None:
                values[key] = str((directory / Path(values[key]).expanduser()).resolve())
    return parse_config(payload)


def dump_config(config: AdaptationConfig) -> dict:
    """JSON-serializable, fully resolved form; ``parse_config`` reads it back."""
    return dump_stage_config(config)
