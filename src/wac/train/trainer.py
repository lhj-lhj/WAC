"""Step-based distributed training loop on Accelerate (DeepSpeed ZeRO-2 on multi-GPU).

The engine owns what every training stage needs: device / precision setup, the
optimizer-step loop with gradient accumulation and clipping, metrics, and
committed checkpoints with exact resume (weights, optimizer, scheduler, RNG,
per-rank state and the data-stream position). A stage is a subclass:

* A supervised stage (pretraining, rollout adaptation) supplies ``build_*`` and
  ``forward_step``; the default ``update`` runs one accumulation window.

A checkpoint is one directory per saved step, ``<output>/checkpoints/step_XXXXXX``, in the
format of :mod:`wac.train.utils.checkpointing`: weights, the stage's metadata, the
normalization statistics of its data, and the resume state. It is resumable only once its
completion marker exists; the marker is written last, after every rank has finished writing
and the payload has been flushed. A resume requires the statistics of the checkpoint to be
those of the run's dataset.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Callable, Sequence

import psutil
import torch
from accelerate import Accelerator, DistributedType
from accelerate.utils import DataLoaderConfiguration, ProjectConfiguration, release_memory, set_seed
from safetensors.torch import load_file
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from wac.dataloader.sampling import RankBatches, StepSampler
from wac.train.utils.checkpointing import (
    COMPLETE_FILE, WEIGHTS_FILE, plain, read_normalization_stats, write_checkpoint,
)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, None: torch.float32, "no": torch.float32}


def _logger(path: Path | None) -> logging.Logger:
    logger = logging.getLogger("wac.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers = [logging.StreamHandler()] + ([logging.FileHandler(path)] if path else [])
    for handler in logger.handlers:
        handler.setFormatter(logging.Formatter("%(asctime)-15s %(message)s"))
    return logger


def _merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


class Trainer:
    # Checkpoint layout: <output>/<checkpoint_folder>/<directory matching checkpoint_pattern>.
    checkpoint_folder = "checkpoints"
    checkpoint_pattern = re.compile(r"step_(?P<step>\d{6})$")
    complete_marker = COMPLETE_FILE
    metrics_file = "metrics.jsonl"
    loss_weights: dict[str, float] = {}

    def __init__(self, *, output: str | Path, max_steps: int, microbatch: int, accumulation: int = 1,
                 mixed_precision: str | None = "bf16", max_grad_norm: float | None = None, seed: int = 42,
                 num_workers: int = 0, log_interval: int = 10, log_with: str | None = None,
                 tracker_project: str | None = None, tracker_init: dict | None = None,
                 tracker_config: dict | None = None, checkpoint_interval: int = 1000,
                 checkpoint_keep: int | None = 2, protected_steps: Sequence[int] = ()) -> None:
        """``checkpoint_keep`` newest checkpoints are retained (``None``: never prune);
        ``protected_steps`` are always saved and never pruned."""
        if min(max_steps, microbatch, accumulation, log_interval, checkpoint_interval) < 1 or seed <= 0 or (
                checkpoint_keep is not None and checkpoint_keep < 1):
            raise ValueError("Invalid step, batch, interval or seed setting")
        set_seed(seed)
        output = Path(output)
        self.accelerator = Accelerator(
            gradient_accumulation_steps=accumulation, mixed_precision=mixed_precision, log_with=log_with,
            project_config=ProjectConfiguration(project_dir=str(output), logging_dir=str(output / "logs")),
            dataloader_config=DataLoaderConfiguration(split_batches=False))
        self.accelerator.init_trackers(tracker_project or output.name, config=tracker_config,
                                       init_kwargs=tracker_init or {})
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.output, self.model_dir = output, output / self.checkpoint_folder
        self.max_steps, self.microbatch, self.accumulation = max_steps, microbatch, accumulation
        self.max_grad_norm, self.seed, self.num_workers = max_grad_norm, seed, num_workers
        self.log_interval, self.checkpoint_interval, self.checkpoint_keep = log_interval, checkpoint_interval, checkpoint_keep
        self.protected_steps = frozenset(int(step) for step in protected_steps)
        self.grad_norm: float | None = None            # global gradient norm (before clipping) of the last update
        self.stop_step: int | None = None              # end this process after that step; schedules still span max_steps
        self.dtype = _DTYPES[mixed_precision]
        self.step = 0                                  # completed optimizer steps
        self.dataset = self.sampler = self.model = self.optimizer = self.scheduler = None
        self._batches = None
        self._totals: dict[str, list[float]] = {}
        log_path = None
        if self.is_main_process:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            (output / "logs").mkdir(parents=True, exist_ok=True)
            log_path = output / "logs" / f"train_{time.strftime('%Y-%m-%d-%H%M%S')}.log"
        self.logger = _logger(log_path)
        if self.deepspeed is not None:
            config = self.deepspeed.deepspeed_config
            config["zero_force_ds_cpu_optimizer"] = False
            config["train_micro_batch_size_per_gpu"] = microbatch
            if max_grad_norm is not None:  # ZeRO clips inside engine.step(); Accelerate only reports the norm.
                config["gradient_clipping"] = float(max_grad_norm)
        self.accelerator.register_for_checkpointing(self)
        self.accelerator.register_save_state_pre_hook(self._save_model)
        self.accelerator.register_load_state_pre_hook(self._load_model)

    # ================================================================== stage interface
    # ---- construction
    def build_dataset(self) -> Dataset | None:
        return None

    def build_sampler(self, dataset) -> StepSampler | None:
        return None

    def build_model(self) -> torch.nn.Module:
        raise NotImplementedError

    def build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        raise NotImplementedError

    def lr_lambdas(self, optimizer: torch.optim.Optimizer) -> Callable | Sequence[Callable]:
        """Learning-rate multiplier(s): ``lambda(k)`` scales optimizer update ``k + 1``."""
        return lambda update: 1.0

    def deepspeed_config(self) -> dict:
        """Overrides merged into the ZeRO config before the engine is created."""
        return {}

    def on_prepared(self) -> None:
        """Called once after the model and optimizer are wrapped, before any resume."""

    # ---- one optimizer step
    collate = staticmethod(torch.utils.data.default_collate)

    def prepare_batch(self, batch: dict) -> dict[str, Tensor]:
        """Prepare a collated batch before moving its tensors to the rank's device."""
        return batch

    def window(self) -> list[dict[str, Tensor]]:
        """The microbatches of one optimizer step, on this rank's device."""
        if self._batches is None:
            self._batches = iter(self._dataloader())
        return [{key: value.to(self.device, non_blocking=True)
                 for key, value in self.prepare_batch(next(self._batches)).items()}
                for _ in range(self.accumulation)]

    def begin_update(self, window: list[dict]) -> None:
        """Called with all microbatches of the step before their forward passes."""

    def forward_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Return the named, unweighted losses of one microbatch."""
        raise NotImplementedError

    def end_update(self) -> dict[str, float]:
        """Metrics of the optimizer step that just finished."""
        return {}

    def update(self) -> dict[str, float] | None:
        """Run optimizer step ``self.step`` and return its metrics. Supervised default."""
        window = self.window()
        self.begin_update(window)
        for batch in window:
            with self.accelerator.accumulate(self.model):
                self.backward(self.total_loss(self.forward_step(batch)))
        return self.end_update()

    # ---- checkpoints
    def checkpoint_due(self, step: int) -> bool:
        return step % self.checkpoint_interval == 0 or step == self.max_steps or step in self.protected_steps

    def checkpoint_dir(self, step: int) -> Path:
        return self.model_dir / f"step_{step:06d}"

    def checkpoint_metadata(self) -> dict:
        """What a loader needs to rebuild the model; saved with ``step`` as the checkpoint's metadata."""
        return {}

    def normalization_stats(self) -> dict | None:
        """Statistics the data of this run is normalized with (source name -> statistics)."""
        return None if self.dataset is None else self.dataset.normalization_stats

    def export_model(self, state: dict[str, Tensor], directory: Path) -> None:
        """Write weights, metadata and normalization statistics into a checkpoint directory; main process only."""
        write_checkpoint(directory, state, dict(self.checkpoint_metadata(), step=self.step), self.normalization_stats())

    def import_model(self, directory: Path) -> dict[str, Tensor]:
        """Read back the weights (used when the backend does not restore them itself)."""
        return load_file(str(directory / WEIGHTS_FILE), device="cpu")

    def check_checkpoint(self, directory: Path) -> None:
        """Raise unless this run may resume the committed checkpoint: its data must be normalized the same way."""
        if read_normalization_stats(directory) != plain(self.normalization_stats()):
            raise ValueError(f"Normalization statistics of {directory} differ from those of this run's dataset")

    def rank_state(self) -> dict | None:
        """State owned by this rank (e.g. a sampler position); saved as ``rank_<r>.pt``."""
        return None

    def load_rank_state(self, state: dict) -> None:
        raise NotImplementedError

    def state_dict(self) -> dict:
        """State shared by all ranks, saved once."""
        return {"step": self.step}

    def load_state_dict(self, state: dict) -> None:
        self.step = int(state["step"])

    def save_payload(self, directory: Path) -> None:
        """Write model, optimizer, scheduler and RNG state. Called on every rank."""
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            # Frozen parameters stay in the ZeRO payload so a strict resume restores them.
            self.accelerator.save_state(str(directory), exclude_frozen_parameters=False)
        else:
            self.accelerator.save_state(str(directory))

    def load_payload(self, directory: Path) -> None:
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            self.accelerator.load_state(str(directory), load_module_strict=True)
        else:
            self.accelerator.load_state(str(directory), strict=True)

    def prune(self) -> None:
        """Retention after a commit: keep the newest ``checkpoint_keep`` checkpoints and every protected step."""
        if self.checkpoint_keep is None:
            return
        removable = [(step, path) for step, path in self.checkpoints() if step not in self.protected_steps]
        for _, path in removable[:-self.checkpoint_keep]:
            shutil.rmtree(path)
            self.logger.info("Removed old checkpoint: %s", path)

    # ---- metrics
    def metrics(self, losses: dict[str, float]) -> dict[str, float]:
        """Metric names for the window means of the unweighted losses."""
        metrics = {f"train/{name}": value * float(self.loss_weights[name]) for name, value in losses.items()}
        metrics["train/loss_total"] = sum(metrics.values())
        return metrics

    # ================================================================== runtime
    @property
    def deepspeed(self):
        return getattr(self.accelerator.state, "deepspeed_plugin", None)

    @property
    def is_main_process(self) -> bool:
        return self.accelerator.is_main_process

    @property
    def device(self) -> torch.device:
        return self.accelerator.device

    @property
    def rank(self) -> int:
        return self.accelerator.process_index

    @property
    def ranks(self) -> int:
        return self.accelerator.num_processes

    @property
    def global_batch(self) -> int:
        return self.microbatch * self.ranks * self.accumulation

    @property
    def raw_model(self) -> torch.nn.Module:
        return self.accelerator.unwrap_model(self.model, keep_torch_compile=False)

    def mean_across_ranks(self, values: dict[str, float]) -> dict[str, float]:
        """Average per-rank scalars over all ranks (keys must be identical on every rank)."""
        if self.ranks == 1:
            return dict(values)
        keys = sorted(values)
        tensor = torch.tensor([float(values[key]) for key in keys], device=self.device, dtype=torch.float64)
        return dict(zip(keys, self.accelerator.reduce(tensor, reduction="mean").tolist()))

    # ================================================================== setup
    def prepare(self) -> None:
        self.setup_data()
        self.setup_model()
        self.on_prepared()

    def setup_data(self) -> None:
        self.dataset = self.build_dataset()
        self.sampler = self.build_sampler(self.dataset)

    def setup_model(self) -> None:
        model = self.build_model()
        optimizer = self.build_optimizer(model)
        scheduler = LambdaLR(optimizer, lr_lambda=self.lr_lambdas(optimizer))
        if self.deepspeed is not None:
            _merge(self.deepspeed.deepspeed_config, self.deepspeed_config())
        self.model, self.optimizer, self.scheduler = self.accelerator.prepare(model, optimizer, scheduler)
        # One scheduler step per optimizer step, independent of the number of ranks.
        self.scheduler.split_batches = True
        if self.deepspeed is not None and self.max_grad_norm is not None:
            if float(self.model.gradient_clipping()) != float(self.max_grad_norm):
                raise ValueError("DeepSpeed gradient clipping differs from the configured limit")

    def _dataloader(self) -> DataLoader:
        # self.step is the step being run (1-based), so its data is block step - 1.
        batches = RankBatches(self.sampler, rank=self.rank, ranks=self.ranks, microbatch=self.microbatch,
                              accumulation=self.accumulation, start=self.step - 1)
        workers = self.num_workers
        # A private generator seeds the workers, so starting a loader never advances the training RNG
        # and a resumed run continues the exact noise stream of an uninterrupted one.
        return DataLoader(self.dataset, batch_sampler=batches, num_workers=workers, pin_memory=True,
                          collate_fn=self.collate, persistent_workers=workers > 0,
                          prefetch_factor=4 if workers > 0 else None,
                          generator=torch.Generator().manual_seed(self.seed + self.rank))

    # ================================================================== loop
    def train(self) -> None:
        if self.is_main_process:
            self.logger.info("ranks=%d microbatch=%d accumulation=%d global_batch=%d start_step=%d max_steps=%d",
                             self.ranks, self.microbatch, self.accumulation, self.global_batch, self.step,
                             self.max_steps)
        self._tic = time.time()
        last = self.max_steps if self.stop_step is None else min(self.max_steps, self.stop_step)
        while self.step < last:
            self.step += 1
            metrics = dict(self.update() or {})
            if self.step % self.log_interval == 0:
                metrics.update(self.interval_metrics())
            if metrics:
                self.log_metrics(metrics, self.step)
            if self.checkpoint_due(self.step):
                self.checkpoint()
        self.finish()

    def finish(self) -> None:
        self.accelerator.wait_for_everyone()
        self.accelerator.end_training()

    def total_loss(self, losses: dict[str, Tensor]) -> Tensor:
        """Weighted sum for backward; records rank-averaged unweighted terms for logging."""
        reduced = {name: value.mean() for name, value in losses.items()}
        for name, value in reduced.items():
            total = self._totals.setdefault(name, [0.0, 0])
            total[0] += float(self.accelerator.gather(value.detach()).mean())
            total[1] += 1
        return sum(value * float(self.loss_weights[name]) for name, value in reduced.items())

    def backward(self, loss: Tensor, *, before_step: Callable[[], None] | None = None) -> None:
        """Backward pass and, at the accumulation boundary, the optimizer and scheduler step.

        Call inside ``self.accelerator.accumulate(self.model)``. ``before_step`` runs after the
        last backward of the window and before clipping and the optimizer step, e.g. to add
        externally computed gradients.
        """
        invalid = (~torch.isfinite(loss.detach()).all()).to(torch.int32)
        if self.ranks > 1:
            invalid = self.accelerator.reduce(invalid, reduction="sum")
        if bool(invalid.item()):
            raise FloatingPointError("Nonfinite loss; restore the last complete checkpoint")
        boundary = self.accelerator.sync_gradients
        norm = None
        if self.deepspeed is not None:
            if before_step is None:
                self.accelerator.backward(loss)
            else:
                # Same calls as Accelerate's DeepSpeed backward, with the hook before the ZeRO step
                # (which clips, updates and zeroes the accumulated gradients).
                self.model.set_gradient_accumulation_boundary(is_boundary=boundary)
                self.model.backward(loss)
                if boundary:
                    before_step()
                    self.model.step()
            if boundary:
                norm = self.model.get_global_grad_norm()
        else:
            self.accelerator.backward(loss)
            if boundary and before_step is not None:
                before_step()
            if boundary and self.max_grad_norm is not None:
                norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()
        if boundary:
            self.grad_norm = None if norm is None else float(norm)
            if self.grad_norm is not None and not torch.isfinite(torch.tensor(self.grad_norm)):
                raise FloatingPointError("Nonfinite gradient norm; restore the last complete checkpoint")

    # ================================================================== metrics
    def learning_rates(self) -> dict[str, float]:
        optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
        return {str(group.get("name", index)): float(group["lr"]) for index, group in enumerate(optimizer.param_groups)}

    def interval_metrics(self) -> dict[str, float]:
        """Window means of the losses, learning rates and throughput since the last interval."""
        losses = {name: total / count for name, (total, count) in self._totals.items()}
        self._totals.clear()
        now = time.time()
        elapsed, self._tic = max(now - self._tic, 1e-9), now
        rate = self.log_interval / elapsed
        lrs = self.learning_rates()
        metrics = self.metrics(losses) if losses else {}
        metrics.update({f"train/lr_{name}": value for name, value in lrs.items()})
        if self.grad_norm is not None:
            metrics["train/grad_norm"] = self.grad_norm
        metrics.update({"performance/steps_per_sec": rate, "performance/samples_per_sec": rate * self.global_batch,
                        "performance/seconds_per_step": 1 / rate})
        if self.is_main_process:
            memory = psutil.virtual_memory()
            eta = datetime.timedelta(seconds=int((self.max_steps - self.step) / rate))
            self.logger.info(
                "Step[%d/%d] eta: %s, %.3f s/step, %.1f samples/s, lr: %s, cpu_mem: %.0f/%.0f GB, %s",
                self.step, self.max_steps, eta, 1 / rate, rate * self.global_batch,
                " ".join(f"{name}={value:.3e}" for name, value in lrs.items()), memory.used / 2**30,
                memory.total / 2**30, ", ".join(f"{name}: {value:.4f}" for name, value in losses.items()))
        return metrics

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """One record per step: ``<output>/metrics.jsonl`` and the configured tracker (main process)."""
        if not self.is_main_process:
            return
        with (self.output / self.metrics_file).open("a") as stream:
            stream.write(json.dumps({"step": step, **metrics}) + "\n")
        self.accelerator.log(metrics, step)

    # ================================================================== checkpoints
    def _checkpoint_step(self, path: Path) -> int | None:
        match = self.checkpoint_pattern.fullmatch(path.name)
        return int(match["step"]) if match and path.is_dir() and not path.is_symlink() else None

    def is_complete(self, path: Path) -> bool:
        step = self._checkpoint_step(path)
        try:
            payload = json.loads((path / self.complete_marker).read_text())
        except (OSError, ValueError):
            return False
        return bool(step is not None and isinstance(payload, dict) and payload.get("step") == step
                    and all(p.stat().st_size > 0 for p in path.rglob("*") if p.is_file()))

    def checkpoints(self) -> list[tuple[int, Path]]:
        """Committed checkpoints, oldest first."""
        return sorted((self._checkpoint_step(path), path) for path in self.model_dir.iterdir()
                      if self._checkpoint_step(path) is not None and self.is_complete(path))

    def checkpoint(self) -> None:
        """Save and commit the state after optimizer step ``self.step``."""
        directory = self.checkpoint_dir(self.step)
        if self.is_main_process:
            # Clear failed writes first; committed checkpoints stay until the new one is committed.
            for path in list(self.model_dir.iterdir()):
                if self._checkpoint_step(path) is not None and (path == directory or not self.is_complete(path)):
                    shutil.rmtree(path)
        release_memory()
        self.accelerator.wait_for_everyone()
        self.save_payload(directory)
        state = self.rank_state()
        if state is not None:
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(state, directory / f"rank_{self.rank}.pt")
        self.accelerator.wait_for_everyone()
        if self.is_main_process:
            files = [p for p in directory.rglob("*") if p.is_file()]
            for path in files:
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
            if not files or any(p.stat().st_size == 0 for p in files):
                raise RuntimeError(f"Empty checkpoint payload: {directory}")
            pending = directory / (self.complete_marker + ".tmp")
            pending.write_text(json.dumps({"step": self.step}) + "\n")
            os.replace(pending, directory / self.complete_marker)
            self.prune()
        self.accelerator.wait_for_everyone()

    def resume(self, checkpoint: str | Path | None = None) -> None:
        """Restore the latest (or the given) committed checkpoint; never falls back to a fresh start."""
        if checkpoint is None:
            complete = self.checkpoints()
            if not complete:
                raise RuntimeError(f"Resume requested but no complete checkpoint exists in {self.model_dir}")
            checkpoint = complete[-1][1]
        checkpoint = Path(checkpoint)
        if not self.is_complete(checkpoint):
            raise ValueError(f"Cannot resume an uncommitted checkpoint: {checkpoint}")
        self.check_checkpoint(checkpoint)
        self.load_payload(checkpoint)
        rank_file = checkpoint / f"rank_{self.rank}.pt"
        if rank_file.exists():
            self.load_rank_state(torch.load(rank_file, map_location="cpu", weights_only=False))
        self._batches = None
        if self.is_main_process:
            self.logger.info("Resumed %s at step %d", checkpoint, self.step)

    def _save_model(self, models: list, weights: list, output_dir: str) -> None:
        state = weights.pop() if weights else self.accelerator.get_state_dict(models[0])
        if self.is_main_process:
            self.export_model(state, Path(output_dir))

    def _load_model(self, models: list, input_dir: str) -> None:
        if models:  # non-DeepSpeed backends load here; ZeRO restores its own module payload.
            models.pop().load_state_dict(self.import_model(Path(input_dir)), strict=True)
