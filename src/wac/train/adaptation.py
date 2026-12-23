"""Rollout adaptation on paired expert and policy trajectories."""

from __future__ import annotations

import math
import time

import torch
from accelerate.utils import set_seed

from wac.checkpoint import (
    Checkpoint,
    atomic_json,
    describe_model,
    load_checkpoint,
    open_checkpoint,
    read_normalization_stats,
)
from wac.config.adaptation import AdaptationConfig, dump_config
from wac.dataloader.base import FeatureNormalizer
from wac.dataloader.rollouts import WorldValuePairedFrames, WorldValueTransitions, real_sources
from wac.train.trainer import Trainer

ZERO_OPTIMIZATION = dict(stage=2, contiguous_gradients=True, overlap_comm=False,
                         reduce_bucket_size=50000000, allgather_bucket_size=50000000)


def _model_inputs(config: dict) -> dict:
    """Fields shared by Stage1 weights, the Stage2 reader and the exported model."""
    data = dict(config["data"])
    for key in ("world_horizon", "execution_horizon"):
        if data.get(key) is None:
            data[key] = data["chunk_horizon"]
    data.pop("terminal_fraction", None)
    model = dict(config["model"])
    model.pop("gradient_checkpointing", None)
    return {f"{section}.{name}": value for section, fields in (("data", data), ("model", model))
            for name, value in fields.items()}


def _check_stage1(source: Checkpoint, base: dict, stats: dict) -> None:
    # Stage2 will save its resolved base config. It must reconstruct the model we load here.
    if not source.config:
        raise ValueError("Stage1 checkpoint has no model configuration")
    actual, expected = _model_inputs(source.config), _model_inputs(base)
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if changed:
        raise ValueError(f"Stage1 checkpoint differs from base_config: {', '.join(changed)}")
    for name in ("reward", "td"):
        if source.config["objectives"][name] != base["objectives"][name]:
            raise ValueError(f"Stage1 checkpoint differs from base_config: objectives.{name}")
    source_q = source.config["objectives"]["loss_weights"]["q_loss"] > 0
    expected_q = base["objectives"]["loss_weights"]["q_loss"] > 0
    if source_q != expected_q:
        raise ValueError("Stage1 checkpoint differs from base_config: world Q head")
    saved = read_normalization_stats(source.directory)
    if not saved or "default" not in saved or not stats or "default" not in stats:
        raise ValueError("Stage2 requires Stage1 and dataset normalization statistics")
    normalizer = FeatureNormalizer.from_payload(saved["default"])
    if not normalizer.matches(FeatureNormalizer.from_payload(stats["default"])):
        raise ValueError("Stage1 normalization differs from the Stage2 dataset")


class AdaptationTrainer(Trainer):
    """Adapt the world model and critic on mixed expert and policy trajectories."""

    save_sampler = True

    def __init__(self, config: AdaptationConfig, *, resume: bool = False) -> None:
        config.require_paths()
        o = config.optimization
        self.config = config
        self.objectives = config.base.objectives
        self.cont_balance = config.objective.cont_balance_alpha
        self.loss_weights = config.objective.loss_weights
        self.resolved = dump_config(config)
        self.action_scheduler = config.base.action_flow.training_scheduler()
        self.video_scheduler = config.base.video_flow.training_scheduler()
        tracker = dict(name=config.name, id=config.name, mode=o.tracker_mode, dir=str(config.output),
                       resume="allow" if resume else "never")
        super().__init__(
            output=config.output, max_steps=o.max_steps, microbatch=o.microbatch, accumulation=o.accumulation,
            mixed_precision="bf16", max_grad_norm=o.max_grad_norm, seed=o.seed, log_interval=1,
            log_with=o.log_with, tracker_project="WAC", tracker_init=dict(wandb=tracker),
            tracker_config=self.resolved, checkpoint_interval=o.checkpoint_interval,
            checkpoint_keep=o.checkpoint_keep, protected_steps=o.protected_checkpoint_steps)
        torch.backends.cuda.matmul.allow_tf32 = False
        if self.ranks != len(o.gpus):
            raise RuntimeError(f"Launched with {self.ranks} processes but the config lists {len(o.gpus)} GPUs")
        self._update_started = time.time()

    # ---- construction
    def setup_model(self) -> None:
        # The noise streams of a run start here: every rank seeds its global generators with
        # seed + rank immediately before the model is built. Samplers own private generators.
        set_seed(self.seed + self.rank)
        super().setup_model()

    def build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        o = self.config.optimization
        # Base rate 1: ``lr_lambdas`` returns absolute learning rates, so the schedule values are
        # exactly those of the formula instead of a product with a base rate.
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.0, betas=tuple(o.betas),
                                 eps=o.eps, weight_decay=o.weight_decay, foreach=False)

    def lr_lambdas(self, optimizer):
        return self.learning_rate

    def deepspeed_config(self) -> dict:
        return dict(zero_optimization=dict(ZERO_OPTIMIZATION), steps_per_print=100000, wall_clock_breakdown=False)

    # ---- metrics
    def interval_metrics(self) -> dict[str, float]:
        values = self.take_losses()
        values["time/data_seconds"] = self._data_seconds
        now = time.time()
        values = dict(values, lr=self.learning_rate(self.step - 1), seconds=now - self._update_started,
                      memory_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.)
        self._update_started = now
        if self.grad_norm is not None:
            limit = self.config.optimization.max_grad_norm
            values.update({'grad/global_norm': self.grad_norm,
                           'grad/clip_scale': min(1., limit / (self.grad_norm + 1e-6))})
        metrics = self.mean_across_ranks(values)
        if self.is_main_process:
            self.logger.info("Step[%d/%d] %s", self.step, self.max_steps, ", ".join(
                f"{name}: {metrics[name]:.4f}" for name in self.loss_weights))
        return metrics

    # ---- checkpoints
    def checkpoint_metadata(self) -> dict:
        return dict(stage="adaptation", config=self.resolved, test_only=self.config.test_only,
                    **describe_model(self.raw_model))

    def finish(self) -> None:
        if self.is_main_process and self.step == self.max_steps:
            atomic_json(self.output / "DONE.json", dict(stage=2, step=self.step, completed_unix=time.time()))
        super().finish()

    def build_dataset(self):
        config, d = self.config, self.config.data
        robotwin = dict(eval_cache=d.eval_cache, dataset_meta=d.dataset_meta, expert_text_cache=d.expert_text_cache)
        expert, evaluation = real_sources(config.base, eval_dataset=config.eval_dataset,
                                          include_tasks=d.include_tasks, robotwin=robotwin)
        return WorldValueTransitions(expert, evaluation, reward_smoothing=config.base.objectives.reward_smoothing)

    def build_sampler(self, dataset):
        return WorldValuePairedFrames(dataset, seed=self.seed, rank=self.rank, world_size=self.ranks,
                                      terminal_fraction=self.config.data.terminal_fraction)

    def build_model(self) -> torch.nn.Module:
        config = self.config
        source = open_checkpoint(config.weights)
        if source.stage != "pretrain" or (source.test_only and not config.test_only):
            raise ValueError("Stage2 requires a Stage1 initialization; production runs require production weights")
        _check_stage1(source, self.resolved["base"], self.normalization_stats())
        model = load_checkpoint(source, phase="stage2_real_critic")
        model.gradient_checkpointing = config.base.model.gradient_checkpointing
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
        batch = self.sampler.sample(self.microbatch * self.accumulation)
        self._data_seconds = time.time() - started
        return [{key: value[i:i + self.microbatch] for key, value in batch.items()}
                for i in range(0, self.microbatch * self.accumulation, self.microbatch)]

    def update(self) -> dict[str, float]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().update()
