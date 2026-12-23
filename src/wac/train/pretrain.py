"""Stage1 trains the actor, world model and critic from expert demonstrations."""

from __future__ import annotations

import math
from typing import Callable

import torch
from accelerate.utils import set_seed
from flux2.model import Flux2Params

from wac.checkpoint import describe_model
from wac.config.pretrain import TrainConfig, dump_config
from wac.dataloader import build_dataset, build_sampler
from wac.model.model import InferenceSettings, reward_spec
from wac.model.pretrained import (
    load_backbone_checkpoint,
    robot_parameter_names,
)
from wac.train.trainer import Trainer


def warmup_cosine(warmup_steps: int, total_steps: int, min_ratio: float = 0.0) -> Callable[[int], float]:
    """Linear warmup to 1, then cosine decay to ``min_ratio`` at ``total_steps``."""
    if not 0 <= warmup_steps < total_steps or not 0 <= min_ratio < 1:
        raise ValueError("Need 0 <= warmup_steps < total_steps and 0 <= min_ratio < 1")

    def factor(update: int) -> float:
        if update == 0:
            return 1.0 / (warmup_steps + 1)
        if update <= warmup_steps:
            return update / warmup_steps
        if update >= total_steps:
            return min_ratio
        cosine = 0.5 * (1 + math.cos(math.pi * (update - warmup_steps) / (total_steps - warmup_steps)))
        return cosine + min_ratio * (1 - cosine)

    return factor


def frozen_until(steps: int, factor: Callable[[int], float], ramp: int = 0) -> Callable[[int], float]:
    """Hold a parameter group at lr 0 for its first ``steps`` updates, then follow ``factor``.

    With ``ramp`` the group rejoins ``factor`` linearly over its next ``ramp`` updates instead of
    jumping to it. The group still receives gradients, so the optimizer state layout (and
    therefore resume) is unchanged; AdamW applies neither the update nor weight
    decay at lr 0.
    """
    def scaled(update: int) -> float:
        if update < steps:
            return 0.0
        return factor(update) * (min(1.0, (update - steps + 1) / ramp) if ramp else 1.0)

    return scaled


def build_optimizer_param_groups(model: torch.nn.Module, *, base_lr: float, robot_lr: float) -> list[dict]:
    """Keep the FLUX group first so optimizer state and LR schedules stay aligned."""
    robot_names = set(robot_parameter_names(model))
    backbone, robot = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = robot if name in robot_names else backbone
            group.append(parameter)

    return [dict(name=name, params=params, lr=lr) for name, params, lr in (
        ("flux_backbone", backbone, base_lr),
        ("robot_modules", robot, robot_lr),
    ) if params]


METRIC_NAMES = {"image_loss": "train/loss_video", "action_loss": "train/loss_action",
                "future_state_loss": "train/loss_future_state", "reward_loss": "train/loss_reward",
                "cont_loss": "train/loss_cont", "value_loss": "train/loss_value", "q_loss": "train/loss_q"}


class WACTrainer(Trainer):
    def __init__(self, config: TrainConfig, *, test_only: bool = False) -> None:
        d, o, obj = config.data, config.optimization, config.objectives
        self.config, self.test_only = config, test_only
        self.horizon, self.world_horizon, self.execution_horizon = d.horizons
        self.loss_weights = dict(obj.loss_weights)
        self.reward_spec = reward_spec(obj)
        self.action_scheduler = config.action_flow.training_scheduler()
        self.video_scheduler = config.video_flow.training_scheduler()
        self.objectives = obj
        self.cont_balance = obj.cont_balance_alpha
        tracker = dict(name=o.run_name, **({"entity": o.tracker_entity} if o.tracker_entity else {}))
        super().__init__(
            output=config.paths.output, max_steps=o.max_steps, microbatch=o.microbatch, accumulation=o.accumulation,
            mixed_precision="bf16", max_grad_norm=o.max_grad_norm, seed=o.seed, num_workers=o.num_workers,
            log_interval=o.log_interval, log_with=o.log_with, tracker_project=o.tracker_project,
            tracker_init=dict(wandb=tracker), tracker_config=dump_config(config),
            checkpoint_interval=o.checkpoint_interval, checkpoint_keep=o.checkpoint_total_limit)
        if self.ranks != len(o.gpus):
            raise RuntimeError(f"Launched with {self.ranks} processes but the config lists {len(o.gpus)} GPUs")

    # ------------------------------------------------------------------ construction
    def build_dataset(self):
        return build_dataset(self.config)

    def build_sampler(self, dataset):
        return build_sampler(self.config, dataset, ranks=self.ranks)

    def build_model(self):
        config, d, m = self.config, self.config.data, self.config.model
        model, report = load_backbone_checkpoint(
            str(config.paths.flux_checkpoint / "flux-2-klein-base-4b.safetensors"),
            params=Flux2Params(**m.flux_params), action_dim=d.action_dim, state_dim=d.state_dim,
            expert_hidden_dim=m.expert_hidden_dim, action_expert_mlp_ratio=m.action_expert_mlp_ratio,
            chunk_horizon=self.horizon, world_horizon=self.world_horizon,
            image_layout=config.profile.image_layout, state_tokens=m.state_tokens, future_state_tokens=m.future_state_tokens, world_q=self.loss_weights.get("q_loss", 0) > 0,
            reward=self.reward_spec, device=self.device, dtype=self.dtype)
        model.configure_inference(InferenceSettings(flow=config.action_flow, world_flow=config.video_flow))
        with torch.no_grad():
            model.reward_out.weight.zero_()
        model.gradient_checkpointing = m.gradient_checkpointing
        model.train()
        if self.is_main_process:
            self.logger.info("%s model from %s: FLUX params=%d, action_dim=%d, state_dim=%d, horizon=%d/%d/%d",
                             d.dataset_profile, report.checkpoint, report.checkpoint_parameters, d.action_dim,
                             d.state_dim, self.horizon, self.world_horizon, self.execution_horizon)
        return model

    def build_optimizer(self, model):
        o = self.config.optimization
        groups = build_optimizer_param_groups(model, base_lr=o.lr, robot_lr=o.robot_lr)
        return torch.optim.AdamW(groups, lr=o.lr, betas=(.9, .95), eps=1e-8, weight_decay=o.weight_decay,
                                 fused=True, foreach=False)

    def lr_lambdas(self, optimizer):
        o = self.config.optimization
        schedule = warmup_cosine(o.warmup_steps, o.max_steps, o.min_lr_ratio)
        names = [group.get("name") for group in optimizer.param_groups]
        if o.backbone_freeze_steps and "flux_backbone" not in names:
            raise ValueError("Backbone freeze requested but the optimizer has no flux_backbone group")
        return [frozen_until(o.backbone_freeze_steps, schedule, o.backbone_warmup_steps) if name == "flux_backbone" else schedule
                for name in names]

    def on_prepared(self) -> None:
        # Seed noise / timestep draws per rank only now, so model initialization is rank independent.
        set_seed(self.seed + self.rank)
        self.logger.info("Training RNG: base_seed=%d rank=%d process_seed=%d", self.seed, self.rank, torch.initial_seed())

    # ------------------------------------------------------------------ checkpoints
    def checkpoint_metadata(self) -> dict:
        return dict(stage="pretrain", config=dump_config(self.config), test_only=self.test_only,
                    **describe_model(self.raw_model))

    def metrics(self, losses: dict[str, float]) -> dict[str, float]:
        """Weighted objective contributions."""
        metrics = {METRIC_NAMES[name]: value * float(self.loss_weights[name]) for name, value in losses.items()}
        metrics["train/loss_total"] = sum(metrics.values())
        metrics["train/loss_shared"] = metrics["train/loss_action"] + metrics["train/loss_video"]
        return metrics
