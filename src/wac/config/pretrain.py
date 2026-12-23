"""Typed Stage1 training configuration.

A config is one JSON file with the sections of :class:`TrainConfig`. It may
start from shared files through ``"extends"`` (a path or list of paths relative
to the file); later files and the file itself override earlier ones key by key,
so runs on different datasets share one set of model/flow/optimization values
and state only what differs. Top-level keys beginning with ``_`` are notes.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from wac.config.io import read_config, section
from wac.dataloader import PROFILES, WORLD_HORIZON, Profile
from wac.model.flow import FlowConfig


def _keys(obj, name, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = set(required) - obj.keys()
    unknown = obj.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{name}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def _shift_key(mode, weighting):
    if mode == "shifted_uniform":
        return "shift"
    if mode == "pi05_beta":
        # The bell weight is normalized over a shifted grid, even under Beta time sampling.
        return "weight_grid_shift" if weighting == "bell" else None
    raise ValueError(f"Unknown flow training mode {mode!r}")


def flow_config(obj, name):
    _keys(obj, name, ("training", "inference", "num_train_timesteps"))
    train, infer = obj["training"], obj["inference"]
    if not isinstance(train, dict):
        raise ValueError(f"{name}.training must be a JSON object")
    key = _shift_key(train.get("mode"), train.get("weighting"))
    _keys(train, f"{name}.training", ["mode", "weighting"] + ([key] if key else []))
    _keys(infer, f"{name}.inference", ("steps", "shift"), ("refine_last_steps",))
    return FlowConfig(training_time_sampling=train["mode"], training_loss_weighting=train["weighting"],
                      train_shift=train[key] if key else 1., num_train_timesteps=obj["num_train_timesteps"],
                      infer_shift=infer["shift"], num_inference_steps=infer["steps"],
                      refine_last_steps=infer.get("refine_last_steps", 1))


def flow_record(flow):
    train = dict(mode=flow.training_time_sampling, weighting=flow.training_loss_weighting)
    key = _shift_key(train["mode"], train["weighting"])
    if key:
        train[key] = flow.train_shift
    return dict(training=train, inference=dict(steps=flow.num_inference_steps, shift=flow.infer_shift,
                                               refine_last_steps=flow.refine_last_steps),
                num_train_timesteps=flow.num_train_timesteps)


@dataclass(frozen=True)
class TemporalDifference:
    mode: str
    discount: float

    def __post_init__(self):
        if self.mode != "step_cost" or type(self.discount) not in (int, float) or not 0 < self.discount < 1:
            raise ValueError("Expected step_cost with discount_per_step in (0, 1)")


def objective_fields(obj):
    _keys(obj, "objectives", ("loss_weights", "reward", "td"), ("cont_balance_alpha",))
    td, reward = obj["td"], obj["reward"]
    _keys(td, "objectives.td", ("mode", "discount_per_step"))
    _keys(reward, "objectives.reward", ("mode", "aggregation", "smoothing", "balance_alpha"))
    return dict(loss_weights=obj["loss_weights"], cont_balance_alpha=obj.get("cont_balance_alpha"),
                td=TemporalDifference(td["mode"], td["discount_per_step"]),
                reward_prediction_mode=reward["mode"], reward_aggregation=reward["aggregation"],
                reward_smoothing=reward["smoothing"], reward_balance_alpha=reward["balance_alpha"])


def objective_record(obj):
    reward = dict(mode=obj.reward_prediction_mode, aggregation=obj.reward_aggregation,
                  smoothing=obj.reward_smoothing, balance_alpha=obj.reward_balance_alpha)
    td = dict(mode=obj.td.mode, discount_per_step=obj.td.discount)
    return dict(loss_weights=obj.loss_weights, reward=reward, td=td, cont_balance_alpha=obj.cont_balance_alpha)


LOSSES = ("image_loss", "action_loss", "future_state_loss", "reward_loss", "cont_loss")


@dataclass(frozen=True)
class Paths:
    output: Path
    flux_checkpoint: Path
    ae_checkpoint: Path
    dataset: Path | None = None
    cache: Path | None = None
    text_encoder: Path | None = None


@dataclass(frozen=True)
class Data:
    dataset_profile: str
    fps: int
    action_dim: int
    state_dim: int
    image_profile: str
    latent_grid_height: int
    latent_grid_width: int
    chunk_horizon: int                       # actor horizon
    world_horizon: int | None = None         # defaults to chunk_horizon
    execution_horizon: int | None = None     # defaults to chunk_horizon
    terminal_fraction: float = 0.0           # share of each global batch reserved for successful ends
    context_tokens: int | None = None        # crop certified right-padding of the language cache

    @property
    def horizons(self) -> tuple[int, int, int]:
        return (self.chunk_horizon, self.chunk_horizon if self.world_horizon is None else self.world_horizon,
                self.chunk_horizon if self.execution_horizon is None else self.execution_horizon)


@dataclass(frozen=True)
class Model:
    expert_hidden_dim: int
    action_expert_mlp_ratio: float
    gradient_checkpointing: bool
    flux_params: dict[str, Any]
    state_tokens: int = 2
    future_state_tokens: int = 2

    def __post_init__(self) -> None:
        if type(self.state_tokens) is not int or self.state_tokens != 2:
            raise ValueError("Training requires two current-state tokens (arm, hand)")
        if type(self.future_state_tokens) is not int or self.future_state_tokens != 2:
            raise ValueError("Training requires two future-state tokens (arm, hand)")


@dataclass(frozen=True)
class Optimization:
    gpus: tuple[int, ...]
    microbatch: int
    global_batch: int
    num_workers: int
    max_steps: int
    warmup_steps: int
    lr: float                                # FLUX backbone
    robot_lr: float                          # newly initialized robot modules
    weight_decay: float
    min_lr_ratio: float
    max_grad_norm: float
    checkpoint_interval: int
    checkpoint_total_limit: int
    seed: int
    log_interval: int
    log_with: str | None
    tracker_project: str
    tracker_entity: str | None
    run_name: str
    # FLUX learning rate is 0 for the first N optimizer steps; robot modules train from step 1.
    backbone_freeze_steps: int = 1000
    # After the freeze the FLUX learning rate rejoins the schedule linearly over N steps (0: at once).
    backbone_warmup_steps: int = 0

    @property
    def accumulation(self) -> int:
        return self.global_batch // (len(self.gpus) * self.microbatch)


@dataclass(frozen=True)
class Objectives:
    loss_weights: dict[str, float]
    reward_prediction_mode: str
    reward_smoothing: dict
    reward_aggregation: str
    reward_balance_alpha: float
    td: TemporalDifference
    cont_balance_alpha: float | None = None


@dataclass(frozen=True)
class TrainConfig:
    paths: Paths
    data: Data
    model: Model
    action_flow: FlowConfig
    video_flow: FlowConfig
    optimization: Optimization
    objectives: Objectives

    @property
    def profile(self) -> Profile:
        return PROFILES[self.data.dataset_profile]

    def __post_init__(self) -> None:
        d, o, obj = self.data, self.optimization, self.objectives
        if d.dataset_profile not in PROFILES:
            raise ValueError(f"Unknown dataset profile {d.dataset_profile!r}; available: {sorted(PROFILES)}")
        p = self.profile
        if (d.action_dim, d.state_dim, d.image_profile, (d.latent_grid_height, d.latent_grid_width)) != (
                p.action_dim, p.state_dim, p.image_profile, p.latent_grid):
            raise ValueError(f"Robot dimensions, image profile or latent grid differ from {d.dataset_profile}: {p}")
        if d.fps < 0:
            raise ValueError("fps must not be negative")
        if d.context_tokens is not None and (type(d.context_tokens) is not int or not 1 <= d.context_tokens <= 512):
            raise ValueError("context_tokens must be an int in [1, 512]")
        if not 0 <= d.terminal_fraction < 1:
            raise ValueError("Invalid terminal sampling fraction")

        if not o.gpus or len(set(o.gpus)) != len(o.gpus) or min(o.gpus) < 0:
            raise ValueError("Specify distinct GPU IDs")
        if o.global_batch % (len(o.gpus) * o.microbatch):
            raise ValueError("global_batch must be divisible by GPUs * microbatch")
        if o.max_steps <= o.warmup_steps or min(o.microbatch, o.lr, o.robot_lr) <= 0 or o.weight_decay < 0:
            raise ValueError("Invalid step, batch, or learning-rate budget")
        if not 0 <= o.min_lr_ratio < 1 or min(o.checkpoint_interval, o.checkpoint_total_limit, o.log_interval) <= 0:
            raise ValueError("Invalid schedule / checkpoint / log settings")
        if type(o.backbone_freeze_steps) is not int or not 0 <= o.backbone_freeze_steps < o.max_steps:
            raise ValueError("backbone_freeze_steps must be an int in [0, max_steps)")
        if type(o.backbone_warmup_steps) is not int or not 0 <= o.backbone_warmup_steps < o.max_steps - o.backbone_freeze_steps:
            raise ValueError("backbone_warmup_steps must be an int in [0, max_steps - backbone_freeze_steps)")
        if self.model.action_expert_mlp_ratio <= 0:
            raise ValueError("action_expert_mlp_ratio must be positive")

        from wac.dataloader.rewards import validate_smoothing
        if (obj.reward_prediction_mode != "linear_mse" or obj.reward_aggregation != "frame"
                or validate_smoothing(obj.reward_smoothing) is None):
            raise ValueError("Stage1 requires linear_mse on Gaussian frame rewards")
        if type(obj.reward_balance_alpha) not in (float, int) or not 0 < obj.reward_balance_alpha < 1:
            raise ValueError("Reward balance_alpha must be in (0, 1)")
        if obj.cont_balance_alpha is not None and not 0 <= obj.cont_balance_alpha <= 1:
            raise ValueError("cont_balance_alpha must be null or in [0, 1]")
        expected = set(LOSSES) | {"value_loss", "q_loss"}
        if set(obj.loss_weights) != expected or any(not math.isfinite(w) or w < 0 for w in obj.loss_weights.values()):
            raise ValueError(f"loss_weights must give finite nonnegative values for exactly {sorted(expected)}")
        if o.microbatch % 2:
            raise ValueError("Paired value TD needs an even microbatch")
        if obj.loss_weights["value_loss"] <= 0 or obj.loss_weights["reward_loss"] <= 0:
            raise ValueError("Stage1 requires a trained reward head and paired V")

        if self.paths.dataset is None or self.paths.cache is None:
            raise ValueError("Set both paths.dataset and paths.cache")
        actor, world, execute = d.horizons
        if actor < world or (world, execute) != (WORLD_HORIZON, WORLD_HORIZON):
            raise ValueError("The actor must cover the 16 controls used for world prediction and execution")
        if d.dataset_profile == "dexjoco_mixed8" and d.terminal_fraction < .02:
            raise ValueError("DexJoCo needs >= 2% terminal samples for reward / continuation supervision")


def parse_config(payload: dict) -> TrainConfig:
    version = payload.get("schema_version")
    if type(version) is not int or version != 2:
        raise ValueError("Expected schema_version 2 for the pretraining recipe")
    payload = {key: value for key, value in payload.items() if key != "schema_version" and not key.startswith("_")}
    sections = {f.name: f.type for f in fields(TrainConfig)}
    if set(payload) != set(sections):
        raise ValueError(f"Config sections must be exactly {sorted(sections)}; got {sorted(payload)}")
    classes = dict(paths=Paths, data=Data, model=Model, action_flow=FlowConfig, video_flow=FlowConfig,
                   optimization=Optimization, objectives=Objectives)
    values = {name: dict(payload[name]) if isinstance(payload[name], dict) else payload[name] for name in classes}
    values["objectives"] = objective_fields(values["objectives"])
    if isinstance(values["paths"], dict):
        values["paths"] = {key: value if value is None else Path(value) for key, value in values["paths"].items()}
    if isinstance(values["optimization"], dict) and "gpus" in values["optimization"]:
        values["optimization"]["gpus"] = tuple(values["optimization"]["gpus"])
    return TrainConfig(**{name: flow_config(values[name], name) if cls is FlowConfig else section(values[name], name, cls)
                          for name, cls in classes.items()})


def load_config(path: str | Path) -> TrainConfig:
    return parse_config(read_config(path))


def dump_config(config: TrainConfig) -> dict:
    """JSON-serializable, fully resolved form; ``parse_config`` reads it back."""
    payload = json.loads(json.dumps(asdict(config), default=str))
    payload["schema_version"] = 2
    payload["objectives"] = objective_record(config.objectives)
    for name in ("action_flow", "video_flow"):
        payload[name] = flow_record(getattr(config, name))
    if config.paths.text_encoder is None:
        del payload["paths"]["text_encoder"]
    if not config.optimization.backbone_warmup_steps:
        del payload["optimization"]["backbone_warmup_steps"]
    return payload
