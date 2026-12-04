"""One action/video flow contract shared by training and inference.

The scheduler is ImageWAM's continuous flow scheduler, kept in
``wac.model.flow_scheduler`` with pinned source provenance.  DexRSIv2 owns the
configuration and the conversion from ImageWAM's 0..N time to the unit time
expected by its FLUX and action expert modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

# Reuse ImageWAM's WanContinuousFlowMatchScheduler for shifted training-time
# sampling, normalized loss weights, and shifted Euler inference steps.
from wac.model.flow_scheduler import (
    WanContinuousFlowMatchScheduler,
)


@dataclass(frozen=True)
class FlowConfig:
    training_time_sampling: str = "shifted_uniform"
    training_loss_weighting: str = "bell"
    train_shift: float = 5.0
    infer_shift: float = 5.0
    num_train_timesteps: int = 1000
    num_inference_steps: int = 10
    # Split only the final (lowest-noise) Euler interval sigma_last -> 0 into this many
    # uniform sub-steps. 1 keeps the plain shifted grid; the high-noise steps never change.
    refine_last_steps: int = 1

    def __post_init__(self) -> None:
        if self.training_time_sampling not in ("shifted_uniform", "pi05_beta") or self.training_loss_weighting not in ("bell", "uniform"):
            raise ValueError("Unknown flow training sampling/weighting")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (self.train_shift, self.infer_shift)):
            raise ValueError("flow shifts must be positive")
        if any(type(x) is not int or x < 1 for x in (self.num_train_timesteps, self.num_inference_steps)):
            raise ValueError("flow timestep and inference-step counts must be positive")
        if type(self.refine_last_steps) is not int or self.refine_last_steps < 1:
            raise ValueError("refine_last_steps must be >= 1")

    def training_scheduler(self) -> WanContinuousFlowMatchScheduler:
        scheduler = WanContinuousFlowMatchScheduler(self.num_train_timesteps, self.train_shift)
        scheduler.training_time_sampling = self.training_time_sampling
        scheduler.training_loss_weighting = self.training_loss_weighting
        return scheduler

    def inference_scheduler(self) -> WanContinuousFlowMatchScheduler:
        return WanContinuousFlowMatchScheduler(self.num_train_timesteps, self.infer_shift)


def sample_training_sigma(scheduler: WanContinuousFlowMatchScheduler, batch: int,
                          device: torch.device, dtype: torch.dtype, *,
                          generator: torch.Generator | None = None) -> Tensor:
    # ImageWAM returns 0..num_train_timesteps; DexRSIv2 model modules take 0..1.
    if getattr(scheduler, "training_time_sampling", "shifted_uniform") == "pi05_beta":
        # Beta(1.5,1) inverse CDF: same distribution as Pi0.5.
        # One uniform draw per row preserves the original world/noise RNG consumption.
        u = torch.rand((batch,), device=device, dtype=torch.float32, generator=generator)
        return 0.001 + 0.999 * u.pow(2.0 / 3.0)
    time = scheduler.sample_training_t(batch, device, dtype, generator=generator)
    return time.float() / scheduler.num_train_timesteps


def training_weight(scheduler: WanContinuousFlowMatchScheduler, sigma: Tensor) -> Tensor:
    # Use the same bell-shaped, discrete-grid-normalized weight as ImageWAM.
    if getattr(scheduler, "training_loss_weighting", "bell") == "uniform":
        return torch.ones_like(sigma, dtype=torch.float32)
    return scheduler.training_weight(sigma.float() * scheduler.num_train_timesteps)


def add_noise_and_target(
    scheduler: WanContinuousFlowMatchScheduler, clean: Tensor, sigma: Tensor, *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    # ImageWAM forms noise and the velocity target in the model's dtype.
    noise = (torch.randn_like(clean) if generator is None else
             torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator))
    time = (sigma.float() * scheduler.num_train_timesteps).to(clean.dtype)
    return scheduler.add_noise(clean, noise, time), scheduler.training_target(clean, noise, time)


def inference_sigmas(config: FlowConfig, *, device: torch.device | str) -> Tensor:
    # ImageWAM's inference scheduler owns the shifted Euler grid. Its returned
    # timesteps omit the terminal zero, which we append for DexRSIv2's sampler.
    scheduler = config.inference_scheduler()
    time, _ = scheduler.build_inference_schedule(config.num_inference_steps, torch.device(device), torch.float32)
    sigmas = time / scheduler.num_train_timesteps
    if config.refine_last_steps > 1:
        # Replace the single last jump sigma_last -> 0 with uniform sub-steps.
        tail = torch.linspace(float(sigmas[-1]), 0.0, config.refine_last_steps + 1, device=sigmas.device, dtype=sigmas.dtype)
        return torch.cat((sigmas[:-1], tail))
    return torch.cat((sigmas, sigmas.new_zeros(1)))
