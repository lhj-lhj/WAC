"""Frame labels for the simulation benchmarks. Only successful episodes have a reward peak."""

from __future__ import annotations

import math

import torch

SMOOTHING_KEYS = {"kind", "sigma_frames", "window_frames", "normalization"}


def validate_smoothing(spec: dict | None) -> dict | None:
    """Check a ``reward_smoothing`` block; ``None`` keeps the binary labels."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) != SMOOTHING_KEYS:
        raise ValueError("Explicit Gaussian parameters required")
    if spec["kind"] != "pre_success_gaussian" or spec["normalization"] != "peak_one":
        raise ValueError("Unsupported reward transform")
    sigma, window = spec["sigma_frames"], spec["window_frames"]
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Positive finite sigma required")
    if type(window) is not int or window < 0:
        raise ValueError("Nonnegative integer window required")
    return dict(spec)


def smooth_terminal_reward(frame: int, length: int, successful: bool, *, kind: str = "pre_success_gaussian",
                           sigma_frames: float = 16., window_frames: int = 48,
                           normalization: str = "peak_one") -> float:
    """Peak-one half Gaussian on control frames up to and including successful completion."""
    validate_smoothing(dict(kind=kind, sigma_frames=sigma_frames, window_frames=window_frames,
                            normalization=normalization))
    if (type(length) is not int or type(frame) is not int or length < 1 or not 0 <= frame < length
            or type(successful) is not bool):
        raise ValueError("Invalid observation index/outcome")
    if not successful:
        return 0.
    distance = length - 1 - frame
    return math.exp(-.5 * (distance / sigma_frames) ** 2) if distance <= window_frames else 0.


def label_reward(sample: dict, frame: int, length: int, successful: bool, *, smoothing: dict | None) -> dict:
    """Keep the recorded outcome alongside the current observation's regression target."""
    if smoothing is not None:
        sample["reward_raw"] = sample["reward_target"].clone()
        point = smooth_terminal_reward(frame, length, successful, **smoothing)
        sample["reward_target"] = torch.full_like(sample["reward_target"], point, dtype=torch.float32)
    return sample
