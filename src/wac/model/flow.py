"""Flow matching for action and video. The ImageWAM scheduler uses time in [0, N].

WAC uses unit time for the FLUX and policy expert inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


class WanContinuousFlowMatchScheduler:
    """Continuous-time Flow-Matching scheduler with shift-based sampling."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, eps: float = 1e-10):
        if num_train_timesteps <= 0:
            raise ValueError(f"`num_train_timesteps` must be positive, got {num_train_timesteps}")
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.eps = float(eps)
        self._y_min, self._weight_norm_const = self._precompute_training_weight_stats()

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def _precompute_training_weight_stats(self) -> tuple[float, float]:
        steps = self.num_train_timesteps
        u_grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
        t_grid = self._phi(u_grid, self.shift) * float(steps)
        y_grid = torch.exp(-2.0 * ((t_grid - (steps / 2.0)) / steps) ** 2)
        y_min = float(y_grid.min().item())
        y_shifted_grid = y_grid - y_min
        norm_const = float(y_shifted_grid.mean().item())
        return y_min, norm_const

    def sample_training_t(self, batch_size: int, device: torch.device, dtype: torch.dtype,
                          *, generator: torch.Generator | None = None) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError(f"`batch_size` must be positive, got {batch_size}")
        u = torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator)
        sigma = self._phi(u, self.shift)
        timestep = sigma * float(self.num_train_timesteps)
        return timestep.to(dtype=dtype)

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep.to(dtype=torch.float32)
        steps = float(self.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        y_shifted = y - self._y_min
        weight = y_shifted / (self._weight_norm_const + self.eps)
        if weight.numel() == 1:
            return weight.reshape(())
        return weight

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sigma = (timestep / float(self.num_train_timesteps)).to(
            original_samples.device, dtype=original_samples.dtype
        )
        if sigma.ndim == 0:
            return (1 - sigma) * original_samples + sigma * noise
        sigma = sigma.view(-1, *([1] * (original_samples.ndim - 1)))
        return (1 - sigma) * original_samples + sigma * noise

    @staticmethod
    def training_target(sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return noise - sample

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {num_inference_steps}")
        shift = self.shift if shift_override is None else float(shift_override)
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")

        u_steps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32)
        sigma_steps = self._phi(u_steps, shift)
        timesteps = sigma_steps[:-1] * float(self.num_train_timesteps)
        deltas = sigma_steps[1:] - sigma_steps[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def step(model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        delta = delta.view(-1, *([1] * (sample.ndim - 1)))
        return sample + model_output * delta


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
    # ImageWAM returns 0..num_train_timesteps; WAC model modules take 0..1.
    if getattr(scheduler, "training_time_sampling", "shifted_uniform") == "pi05_beta":
        # Beta(1.5,1) inverse CDF: same distribution as Pi0.5.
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
    # timesteps omit the terminal zero, which we append for WAC's sampler.
    scheduler = config.inference_scheduler()
    time, _ = scheduler.build_inference_schedule(config.num_inference_steps, torch.device(device), torch.float32)
    sigmas = time / scheduler.num_train_timesteps
    if config.refine_last_steps > 1:
        # Replace the single last jump sigma_last -> 0 with uniform sub-steps.
        tail = torch.linspace(float(sigmas[-1]), 0.0, config.refine_last_steps + 1, device=sigmas.device, dtype=sigmas.dtype)
        return torch.cat((sigmas[:-1], tail))
    return torch.cat((sigmas, sigmas.new_zeros(1)))
