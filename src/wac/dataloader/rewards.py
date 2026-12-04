"""Reward labels of a row: Gaussian pre-success smoothing and frame / chunk aggregation.

The binary label marks completion in a successful episode (``reward_raw`` after smoothing).
Two opt-in transforms derive regression targets from the recorded outcome.

* **Smoothing** (``reward_smoothing``): the unit reward is spread over the frames before success
  with a half Gaussian that ends at completion. The kernel can have unit mass or peak at one and
  plateau from completion onwards. A failed episode stays zero everywhere.
* **Aggregation** (``reward_aggregation``): ``"frame"`` targets the smoothed reward of the current
  frame. ``"endpoint_chunk_sum"`` targets the undiscounted sum of the smoothed rewards over the
  frames that led to the current observation, ``(frame - window, frame]``; ``window`` is the
  length of the preceding transition (at most one action chunk) and is written to the row as
  ``reward_window``.

:func:`label_reward` applies both to a row.
"""

from __future__ import annotations

from functools import lru_cache
import math

import torch

FRAME = "frame"
CHUNK = "endpoint_chunk_sum"
DISCOUNTED_CHUNK = "endpoint_discounted_chunk"    # Stage2 world/value adaptation labels its own rows
HORIZON = 16                                      # frames per action chunk of the simulation datasets

SMOOTHING_KEYS = {"kind", "sigma_frames", "window_frames", "normalization"}


def validate_smoothing(spec: dict | None) -> dict | None:
    """Check a ``reward_smoothing`` block; ``None`` keeps the binary labels."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) != SMOOTHING_KEYS:
        raise ValueError("Explicit Gaussian parameters required")
    if spec["kind"] != "pre_success_gaussian" or spec["normalization"] not in ("episode_sum_one", "peak_one"):
        raise ValueError("Unsupported reward transform")
    sigma, window = spec["sigma_frames"], spec["window_frames"]
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Positive finite sigma required")
    if type(window) is not int or window < 0:
        raise ValueError("Nonnegative integer window required")
    return dict(spec)


def validate_aggregation(mode: str, *, smoothing: dict | None = None, prediction_mode: str = "linear_mse") -> str:
    """Check a ``reward_aggregation`` mode; chunk rewards exist only for Gaussian linear-MSE targets."""
    if mode not in (FRAME, CHUNK, DISCOUNTED_CHUNK):
        raise ValueError("Unknown reward aggregation")
    if mode in (CHUNK, DISCOUNTED_CHUNK) and (smoothing is None or prediction_mode != "linear_mse"):
        raise ValueError("Chunk rewards require explicit Gaussian linear-MSE targets")
    return mode


@lru_cache(maxsize=256)
def _weights(last: int, sigma_frames: float, window_frames: int) -> tuple[float, ...]:
    """Normalized weights by distance to the last frame, for an episode whose last frame is ``last``."""
    raw = tuple(math.exp(-.5 * (distance / sigma_frames) ** 2) for distance in range(min(last, window_frames) + 1))
    total = math.fsum(raw)
    return tuple(weight / total for weight in raw)


def smooth_terminal_reward(frame: int, length: int, successful: bool, *, kind: str = "pre_success_gaussian",
                           sigma_frames: float = 16., window_frames: int = 48,
                           normalization: str = "episode_sum_one", completion_frame: int | None = None,
                           steps_per_frame: float = 1.) -> float:
    """Smoothed reward of observation ``frame`` in an episode of ``length`` observations.

    Frame indices use the recording clock. Kernel widths use control steps.
    The default completion is the last observation. Only peak-one targets plateau after completion.
    """
    validate_smoothing(dict(kind=kind, sigma_frames=sigma_frames, window_frames=window_frames,
                            normalization=normalization))
    if (type(length) is not int or type(frame) is not int or length < 1 or not 0 <= frame < length
            or type(successful) is not bool):
        raise ValueError("Invalid observation index/outcome")
    if not successful:
        return 0.
    completion = length - 1 if completion_frame is None else completion_frame
    if type(completion) is not int or not 0 <= completion < length:
        raise ValueError("Completion frame outside the episode")
    if normalization == "peak_one":
        distance = max(0, completion - frame) * steps_per_frame
        return math.exp(-.5 * (distance / sigma_frames) ** 2) if distance <= window_frames else 0.
    end = round(completion * steps_per_frame)
    distance = end - round(frame * steps_per_frame)
    return _weights(end, sigma_frames, window_frames)[distance] if 0 <= distance <= window_frames else 0.


def chunk_reward(endpoint: int, length: int, successful: bool, window: int, *, smoothing: dict,
                 completion_frame: int | None = None, steps_per_frame: float = 1.) -> float:
    """Sum of the smoothed rewards of the ``window`` frames ending at ``endpoint`` (start excluded).

    No discount and no new normalization: the Gaussian stays normalized once over the episode.
    Frame zero is an initial observation, not the result of an action, so ``window`` cannot reach
    before it.
    """
    if type(window) is not int or not 0 <= window <= min(HORIZON, endpoint):
        raise ValueError("Reward window must fit the actual preceding interval")
    # Validate the episode and outcome even for an empty interval.
    kernel = dict(smoothing, completion_frame=completion_frame, steps_per_frame=steps_per_frame)
    smooth_terminal_reward(endpoint, length, successful, **kernel)
    return min(1., math.fsum(smooth_terminal_reward(frame, length, successful, **kernel)
                            for frame in range(endpoint - window + 1, endpoint + 1)))


def label_reward(sample: dict, frame: int, length: int, successful: bool, *, smoothing: dict | None,
                 aggregation: str = FRAME, window: int | None = None, completion_frame: int | None = None,
                 steps_per_frame: float = 1.) -> dict:
    """Replace ``reward_target`` of a row by its derived target, in place.

    Without ``smoothing`` the row keeps its binary label. Otherwise the binary label moves to
    ``reward_raw`` (once) and ``reward_target`` becomes the smoothed frame reward, or, for chunk
    aggregation, the chunk sum over ``window`` frames (default: a full chunk, shorter at the
    episode start); chunk rows also carry ``reward_window`` and ``reward_frame_target``.
    """
    if smoothing is None:
        if aggregation != FRAME:
            raise ValueError("Missing Gaussian specification")
        return sample
    if "reward_raw" not in sample:
        sample["reward_raw"] = sample["reward_target"].clone()
    point = smooth_terminal_reward(frame, length, successful, completion_frame=completion_frame,
                                   steps_per_frame=steps_per_frame, **smoothing)
    value = point
    if aggregation == CHUNK:
        window = min(HORIZON, frame) if window is None else window
        value = chunk_reward(frame, length, successful, window, smoothing=smoothing, completion_frame=completion_frame,
                             steps_per_frame=steps_per_frame)
        sample["reward_window"] = torch.tensor(window, dtype=torch.long)
        sample["reward_frame_target"] = torch.full_like(sample["reward_target"], point, dtype=torch.float32)
    elif aggregation != FRAME:
        raise ValueError("Unknown reward aggregation")
    sample["reward_target"] = torch.full_like(sample["reward_target"], value, dtype=torch.float32)
    return sample


def stage1_reward_spec(objectives: dict) -> dict:
    """Reward head of a pretraining run from its ``objectives``: binary BCE, or linear MSE on Gaussian targets."""
    mode = objectives.get("reward_prediction_mode", "bce")
    smoothing = validate_smoothing(objectives.get("reward_smoothing"))
    if mode not in ("bce", "linear_mse"):
        raise ValueError("Unknown reward prediction mode")
    if mode == "linear_mse" and smoothing is None:
        raise ValueError("Linear-MSE reward needs Gaussian reward smoothing")
    if mode == "bce" and smoothing is not None:
        raise ValueError("BCE reward uses the original binary labels")
    aggregation = validate_aggregation(objectives.get("reward_aggregation", FRAME), smoothing=smoothing,
                                       prediction_mode=mode)
    result = dict(mode=mode, smoothing=smoothing)
    if aggregation == CHUNK:
        result["aggregation"] = aggregation
    return result

