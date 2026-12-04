"""Typed Stage1 training configuration.

A config is one JSON file with the sections of :class:`TrainConfig`. It may
start from shared files through ``"extends"`` (a path or list of paths relative
to the file); later files and the file itself override earlier ones key by key,
so runs on different datasets share one set of model/flow/optimization values
and state only what differs. Top-level keys beginning with ``_`` are notes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
from typing import Any

from wac.config.pretrain_modes import TemporalDifference, flow_config, flow_record, objective_fields, objective_record
from wac.config.io import read_config, section
from wac.dataloader.profiles import PROFILES, Profile
from wac.model.flow import FlowConfig
from wac.model.runtime import InferenceSettings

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
        return (self.chunk_horizon, self.world_horizon or self.chunk_horizon,
                self.execution_horizon or self.chunk_horizon)


@dataclass(frozen=True)
class Model:
    expert_hidden_dim: int
    action_expert_mlp_ratio: float
    gradient_checkpointing: bool
    flux_params: dict[str, Any]
    success_threshold: float | None = None
    embodiments: tuple[str, ...] = ()
    action_embodiment: bool = False
    state_tokens: int = 2
    future_state_tokens: int = 2

    def __post_init__(self) -> None:
        if type(self.state_tokens) is not int or self.state_tokens != 2:
            raise ValueError("Training requires two current-state tokens (arm, hand)")
        if type(self.action_embodiment) is not bool or (self.action_embodiment and not self.embodiments):
            raise ValueError("action_embodiment requires a boolean and a vocabulary when enabled")
        if type(self.future_state_tokens) is not int or self.future_state_tokens != 2:
            raise ValueError("Training requires two future-state tokens (arm, hand)")

    @property
    def inference(self) -> InferenceSettings:
        return InferenceSettings(success_threshold=self.success_threshold)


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
    reward_prediction_mode: str = "bce"      # bce on binary labels, or linear_mse on Gaussian targets
    reward_smoothing: dict | None = None
    reward_aggregation: str = "frame"
    reward_balance_alpha: float | None = None
    cont_balance_alpha: float | None = None
    td: TemporalDifference = TemporalDifference("off")

    @property
    def paired_value_td(self) -> bool:
        return self.td.mode != "off"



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
        if self.model.embodiments:
            raise ValueError("Simulation profiles have a fixed embodiment")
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

        from wac.dataloader.rewards import stage1_reward_spec
        stage1_reward_spec(asdict(obj))
        for alpha in (obj.reward_balance_alpha, obj.cont_balance_alpha):
            if alpha is not None and not 0 <= alpha <= 1:
                raise ValueError("Balance alphas must be null or in [0, 1]")
        if obj.td.mode == "step_cost" or self.model.success_threshold is not None:
            raise ValueError("Unsupported target for cached simulation data")
        expected = set(LOSSES) | ({"value_loss", "q_loss"} if obj.paired_value_td else set())
        if set(obj.loss_weights) != expected or any(not math.isfinite(w) or w < 0 for w in obj.loss_weights.values()):
            raise ValueError(f"loss_weights must give finite nonnegative values for exactly {sorted(expected)}")
        if obj.paired_value_td and o.microbatch % 2:
            raise ValueError("Paired value TD needs an even microbatch")
        if obj.paired_value_td and obj.loss_weights["q_loss"] > 0 and obj.loss_weights["value_loss"] <= 0:
            raise ValueError("World Q requires a trained paired V for its bootstrap")

        if self.paths.dataset is None or self.paths.cache is None:
            raise ValueError("Set both paths.dataset and paths.cache")
        if d.horizons != (16, 16, 16):
            raise ValueError("Simulation datasets are cached and labelled for actor = world = execution = 16")
        if d.dataset_profile == "dexjoco_mixed8" and d.terminal_fraction < .02:
            raise ValueError("DexJoCo needs >= 2% terminal samples for reward / continuation supervision")
        if d.dataset_profile == "robotwin50" and not obj.paired_value_td:
            raise ValueError("RoboTwin is read as paired expert rows")

def parse_config(payload: dict) -> TrainConfig:
    version = payload.get("schema_version")
    if type(version) is not int or version != 2:
        raise ValueError("New pretraining recipes require schema_version 2; old flat recipes are unsupported")
    payload = {key: value for key, value in payload.items() if key != "schema_version" and not key.startswith("_")}
    sections = {f.name: f.type for f in fields(TrainConfig)}
    if set(payload) != set(sections):
        raise ValueError(f"Config sections must be exactly {sorted(sections)}; got {sorted(payload)}")
    classes = dict(paths=Paths, data=Data, model=Model, action_flow=FlowConfig, video_flow=FlowConfig,
                   optimization=Optimization, objectives=Objectives)
    values = {name: dict(payload[name]) if isinstance(payload[name], dict) else payload[name] for name in classes}
    values["objectives"] = objective_fields(values["objectives"])
    if isinstance(values["model"], dict) and "embodiments" in values["model"]:
        names = values["model"]["embodiments"]
        if not isinstance(names, (list, tuple)):
            raise ValueError("model.embodiments must be an ordered list of names")
        values["model"]["embodiments"] = tuple(names)
    if isinstance(values["paths"], dict):
        values["paths"] = {key: value if value is None else Path(value) for key, value in values["paths"].items()}
    if isinstance(values["optimization"], dict) and "gpus" in values["optimization"]:
        values["optimization"]["gpus"] = tuple(values["optimization"]["gpus"])
    # Older simulation checkpoints serialize these unused fields as null.
    for key in ("sources", "recipe", "online"):
        if values["data"].get(key) is None:
            values["data"].pop(key, None)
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
    if not config.model.action_embodiment:
        del payload["model"]["action_embodiment"]
    if not config.model.embodiments:
        del payload["model"]["embodiments"]
    if config.model.success_threshold is None:
        del payload["model"]["success_threshold"]
    if config.paths.text_encoder is None:
        del payload["paths"]["text_encoder"]
    if not config.optimization.backbone_warmup_steps:
        del payload["optimization"]["backbone_warmup_steps"]
    return payload
