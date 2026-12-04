"""Learning-rate multipliers. ``lr_lambda(k)`` scales optimizer update ``k + 1``."""

from __future__ import annotations

import math
from typing import Callable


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
