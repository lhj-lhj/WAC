"""Declared runtime state of a WAC model: reward semantics and inference settings.

Both are small immutable records owned by the model (``model.reward``,
``model.inference``). They are fixed when the model is constructed or loaded and
changed only through ``WACModel.set_reward`` / ``WACModel.configure_inference``,
so no caller has to guess what a model predicts or how it is sampled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from wac.model.flow import FlowConfig

REWARD_MODES = ("bce", "linear_mse")
FRAME = "frame"
CHUNK_SUM = "endpoint_chunk_sum"
DISCOUNTED_CHUNK = "endpoint_discounted_chunk"
REWARD_AGGREGATIONS = (FRAME, CHUNK_SUM, DISCOUNTED_CHUNK)
# How imagination may consume the reward head, per aggregation of a linear-MSE model.
REWARD_CONSUMERS = {FRAME: "linear_raw", DISCOUNTED_CHUNK: "endpoint_discounted_linear_raw"}


@dataclass(frozen=True)
class RewardSpec:
    """What the reward head predicts and how its output may be used.

    mode            ``bce``: binary success logit; ``linear_mse``: raw Gaussian-smoothed reward
    aggregation     ``frame``: the reward of the current frame; ``endpoint_chunk_sum`` /
                    ``endpoint_discounted_chunk``: the (discounted) sum over the preceding
                    interval, whose length is given to the reward query
    smoothing       Gaussian target specification the head was trained on (``None`` for binary labels)
    terminal_value  convention the checkpoint recorded for V at a terminal observation; ``"zero"`` is
                    the one current training uses, ``None`` means the checkpoint predates the record
    consumer        the admitted imagination consumer of the raw reward, or ``None`` when the model
                    has not been admitted for rollouts
    """
    mode: str = "bce"
    aggregation: str = FRAME
    smoothing: dict | None = None
    terminal_value: str | None = None
    consumer: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in REWARD_MODES:
            raise ValueError(f"Unknown reward mode {self.mode!r}")
        if self.aggregation not in REWARD_AGGREGATIONS:
            raise ValueError(f"Unknown reward aggregation {self.aggregation!r}")
        if self.chunked and self.mode != "linear_mse":
            raise ValueError("Chunk rewards are linear-MSE predictions")
        if self.consumer is not None and (self.mode != "linear_mse"
                                          or self.consumer != REWARD_CONSUMERS.get(self.aggregation)):
            raise ValueError(f"Reward consumer {self.consumer!r} does not match a "
                             f"{self.mode}/{self.aggregation} reward head")

    @property
    def chunked(self) -> bool:
        """Whether the reward query is conditioned on the length of the preceding interval."""
        return self.aggregation != FRAME


@dataclass(frozen=True)
class InferenceSettings:
    """How a model is sampled outside the training forward.

    flow                denoising grid of action sampling and world-model rollouts
    forward_microbatch  fixed leading dimension of every frozen-prefix and policy-expert forward
                        (short chunks are padded and the padding discarded), so the same rows
                        give the same numbers in every batch composition; ``None`` runs a batch as is
    """
    flow: FlowConfig = field(default_factory=FlowConfig)
    forward_microbatch: int | None = None
    success_threshold: float | None = None    # decision boundary for predicted success proximity

    world_flow: FlowConfig | None = None       # None uses the single explicit rollout grid for both branches

    def __post_init__(self) -> None:
        threshold = self.success_threshold
        if threshold is not None and (type(threshold) not in (float, int) or not 0 <= threshold <= 1):
            raise ValueError("success_threshold must be a number in [0, 1] or None")
        size = self.forward_microbatch
        if size is not None and (type(size) is not int or size < 1):
            raise ValueError("forward_microbatch must be a positive integer or None")
