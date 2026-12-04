"""Rollout adaptation on paired expert and policy trajectories."""

from __future__ import annotations

import math
import random
import time

import numpy as np
import torch

from wac.config.adaptation import AdaptationConfig
from wac.config.posttrain import dump_stage_config
from wac.dataloader.rollouts import PairedFrames, RealTransitions, real_sources
from wac.model.inference import image_geometry
from wac.train.adaptation.step import REWARD_MODE, paired_losses
from wac.train.objectives.losses import ContinuationWindow, RewardWindow, continuation_mask
from wac.train.objectives.paired_td import PairedLossWindow, configure_critic_heads
from wac.train.objectives.reward_semantics import initialize_reward_head
from wac.train.trainer import Trainer
from wac.train.utils.checkpointing import atomic_json, describe_model, load_checkpoint, open_checkpoint

# ZeRO-2 settings of the production runs.
ZERO_OPTIMIZATION = dict(stage=2, contiguous_gradients=True, overlap_comm=False,
                         reduce_bucket_size=50000000, allgather_bucket_size=50000000)


def subset(batch: dict, rows) -> dict:
    return {key: value[rows] for key, value in batch.items()}


def seed_rank(seed: int) -> None:
    """Seed every global random stream of this process."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


class PosttrainTrainer(Trainer):
    """Distributed engine settings for rollout adaptation.

    Every optimizer step writes one record of rank-pooled metrics to ``metrics.jsonl``.
    """

    stage: int            # 2 (rollout adaptation)
    stage_name: str       # the ``stage`` entry of the checkpoint metadata

    def __init__(self, config, *, resume: bool = False, mixed_precision: str | None = "bf16") -> None:
        config.require_paths()
        o = config.optimization
        self.config = config
        self.resolved = dump_stage_config(config)
        self.action_scheduler = config.base.action_flow.training_scheduler()
        self.video_scheduler = config.base.video_flow.training_scheduler()
        tracker = dict(name=config.name, id=config.name, mode=o.tracker_mode, dir=str(config.output),
                       resume="allow" if resume else "never")
        super().__init__(
            output=config.output, max_steps=o.max_steps, microbatch=o.microbatch, accumulation=o.accumulation,
            mixed_precision=mixed_precision, max_grad_norm=o.max_grad_norm, seed=o.seed, log_interval=1,
            log_with=o.log_with, tracker_project="WAC", tracker_init=dict(wandb=tracker),
            tracker_config=self.resolved, checkpoint_interval=o.checkpoint_interval,
            checkpoint_keep=o.checkpoint_keep, protected_steps=o.protected_checkpoint_steps)
        # The production runs multiplied FP32 matrices at full precision (no TF32).
        torch.backends.cuda.matmul.allow_tf32 = False
        if self.ranks != len(o.gpus):
            raise RuntimeError(f"Launched with {self.ranks} processes but the config lists {len(o.gpus)} GPUs")
        self._update_started = time.time()

    # ---- construction
    def setup_model(self) -> None:
        # The noise streams of a run start here: every rank seeds its global generators with
        # seed + rank immediately before the model is built. Samplers own private generators.
        seed_rank(self.seed + self.rank)
        super().setup_model()

    def build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        o = self.config.optimization
        # Base rate 1: ``lr_lambdas`` returns absolute learning rates, so the schedule values are
        # exactly those of the formula instead of a product with a base rate.
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.0, betas=tuple(o.betas),
                                 eps=o.eps, weight_decay=o.weight_decay, foreach=False)

    def learning_rate(self, update: int) -> float:
        """Learning rate of optimizer update ``update + 1``."""
        raise NotImplementedError

    def lr_lambdas(self, optimizer):
        return self.learning_rate

    def deepspeed_config(self) -> dict:
        return dict(zero_optimization=dict(ZERO_OPTIMIZATION), steps_per_print=100000, wall_clock_breakdown=False)

    # ---- metrics
    def interval_metrics(self) -> dict[str, float]:
        """Every step already logs its full record; the engine's weighted loss means are not repeated."""
        self._totals.clear()
        return {}

    def step_record(self, values: dict[str, float]) -> dict[str, float]:
        """Add the bookkeeping entries to this rank's values and pool the record over ranks."""
        now = time.time()
        values = dict(values, lr=self.learning_rate(self.step - 1), seconds=now - self._update_started,
                      memory_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.)
        self._update_started = now
        if self.grad_norm is not None:
            limit = self.config.optimization.max_grad_norm
            values.update({'grad/global_norm': self.grad_norm,
                           'grad/clip_scale': min(1., limit / (self.grad_norm + 1e-6))})
        return self.mean_across_ranks(values)

    # ---- checkpoints
    def checkpoint_metadata(self) -> dict:
        return dict(stage=self.stage_name, config=self.resolved, test_only=self.config.test_only,
                    **describe_model(self.raw_model))

    def rank_state(self) -> dict:
        return {"sampler": self.sampler.state_dict()}

    def load_rank_state(self, state: dict) -> None:
        self.sampler.load_state_dict(state["sampler"])

    def finish(self) -> None:
        if self.is_main_process and self.step == self.max_steps:
            atomic_json(self.output / "DONE.json", dict(stage=self.stage, step=self.step, completed_unix=time.time()))
        super().finish()


class AdaptationTrainer(PosttrainTrainer):
    """World model and critic adaptation on expert demonstrations and policy rollouts.

    Each optimizer step draws one window of adjacent (anchor, successor) rows per rank from the
    rank's own sampler stream. All loss denominators are global counts over ranks and
    accumulation passes, prepared in ``begin_update`` before the first forward.
    """

    stage, stage_name = 2, "adaptation"

    def __init__(self, config: AdaptationConfig, **kwargs) -> None:
        super().__init__(config, **kwargs)
        # Stage2 updates V with its paired target and leaves the Q loss disabled.
        self.loss_weights = dict(config.objective.loss_weights, q_loss=0.)
        self.missing_reward_updates = self.missing_cont_updates = 0
        self._batch = self._windows = None
        self._losses: dict[str, float] = {}
        self._data_seconds = 0.

    # ---- construction
    def build_dataset(self):
        config, d, obj = self.config, self.config.data, self.config.objective
        robotwin = dict(eval_cache=d.eval_cache, dataset_meta=d.dataset_meta, expert_text_cache=d.expert_text_cache)
        expert, evaluation = real_sources(config.base, eval_dataset=config.eval_dataset,
                                          include_tasks=d.include_tasks, robotwin=robotwin)
        if obj.world_value_only:
            from wac.train.adaptation.world_value import WorldValueTransitions
            return WorldValueTransitions(expert, evaluation, gamma_step=obj.gamma_step,
                                         reward_smoothing=obj.reward_smoothing)
        return RealTransitions(expert, evaluation, reward_smoothing=obj.reward_smoothing)

    def build_sampler(self, dataset):
        settings = dict(seed=self.seed, rank=self.rank, world_size=self.ranks,
                        terminal_fraction=self.config.data.terminal_fraction)
        if self.config.objective.world_value_only:
            from wac.train.adaptation.world_value import WorldValuePairedFrames
            return WorldValuePairedFrames(dataset, **settings)
        return PairedFrames(dataset, **settings)

    def build_model(self) -> torch.nn.Module:
        config, obj = self.config, self.config.objective
        source = open_checkpoint(config.weights, config.base)
        if source.stage != "pretrain" or (source.test_only and not config.test_only):
            raise ValueError("Stage2 requires a Stage1 initialization; production runs require production weights")
        if source.config["data"]["dataset_profile"] != config.base.data.dataset_profile:
            raise ValueError("Stage1 checkpoint and adaptation config have different benchmark profiles")
        model = load_checkpoint(config.weights, config=config.base, for_training=True, phase="stage2_real_critic")
        initialize_reward_head(model, aggregation=obj.reward_aggregation, smoothing=obj.reward_smoothing,
                               head_init=obj.reward_head_init, stage=self.stage, resume=False)
        configure_critic_heads(model, value=obj.loss_weights["value_loss"] > 0, q=False)
        if obj.world_value_only:
            from wac.train.adaptation.world_value import configure_world_value_only
            configure_world_value_only(model)
        return model

    def learning_rate(self, update: int) -> float:
        """Linear warmup from ``lr_floor`` to ``lr``, then a cosine back to ``lr_floor`` at the last update."""
        o = self.config.optimization
        span = o.lr - o.lr_floor
        if update < o.warmup_steps:
            return o.lr_floor + span * update / o.warmup_steps
        decay_steps = max(1, o.max_steps - 1 - o.warmup_steps)
        return o.lr_floor + span * .5 * (1 + math.cos(math.pi * min(1., (update - o.warmup_steps) / decay_steps)))

    # ---- one optimizer step
    def window(self) -> list[dict]:
        started = time.time()
        self._batch = self.sampler.sample(self.microbatch * self.accumulation)
        self._data_seconds = time.time() - started
        return [subset(self._batch, slice(i * self.microbatch, (i + 1) * self.microbatch))
                for i in range(self.accumulation)]

    def begin_update(self, window: list[dict]) -> None:
        obj, batch, device = self.config.objective, self._batch, self.device
        paired = PairedLossWindow([batch], device=device, accumulation=self.accumulation)
        reward = RewardWindow(batch['reward_target'].to(device), alpha=obj.reward_balance_alpha,
                              accumulation=self.accumulation, mode=REWARD_MODE,
                              sample_mask=batch['current_loss_mask'].to(device))
        cont = None
        if obj.cont_balance_alpha is not None:
            cont = ContinuationWindow(batch['cont'].to(device), sample_mask=continuation_mask(batch, device),
                                      alpha=obj.cont_balance_alpha, accumulation=self.accumulation)
        self._windows = dict(paired_window=paired, reward_window=reward, cont_window=cont)
        self._losses = {}

    def forward_step(self, batch: dict) -> dict:
        losses = paired_losses(
            self.model, batch, action_scheduler=self.action_scheduler, video_scheduler=self.video_scheduler,
            gamma=self.config.objective.discount, compute_action_loss=self.loss_weights['action_loss'] > 0,
            **self._windows, **image_geometry(batch, self.raw_model.image_layout))
        if set(losses) != set(self.loss_weights):
            raise ValueError('The paired objective must return every weighted term')
        for name, value in losses.items():
            self._losses[name] = self._losses.get(name, 0.) + float(value.detach()) / self.accumulation
        return losses

    def update(self) -> dict[str, float]:
        # The production runs computed the whole step, data to optimizer, under BF16 autocast.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return super().update()

    def end_update(self) -> dict[str, float]:
        metrics = self.step_record({**self._losses, 'time/data_seconds': self._data_seconds})
        reward, cont, paired = (self._windows[key] for key in ('reward_window', 'cont_window', 'paired_window'))
        metrics.update(reward.finish())
        self.missing_reward_updates += reward.missing
        metrics['reward/missing_class_updates'] = self.missing_reward_updates
        if cont is not None:
            metrics.update(cont.finish())
            self.missing_cont_updates += cont.missing
            metrics['cont/missing_class_updates'] = self.missing_cont_updates
        metrics.update(paired.metrics())
        if self.is_main_process:
            self.logger.info("Step[%d/%d] %s", self.step, self.max_steps, ", ".join(
                f"{name}: {metrics[name]:.4f}" for name in self._losses))
        return metrics

    # ---- checkpoints
    def state_dict(self) -> dict:
        return dict(super().state_dict(), reward_missing_updates=self.missing_reward_updates,
                    cont_missing_updates=self.missing_cont_updates)

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.missing_reward_updates = int(state["reward_missing_updates"])
        self.missing_cont_updates = int(state["cont_missing_updates"])
