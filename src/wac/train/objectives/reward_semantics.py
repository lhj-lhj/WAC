"""Carrying the reward head of a loaded model over to the reward semantics of a new run."""
from dataclasses import replace

import torch

from wac.dataloader.rewards import CHUNK
from wac.model.runtime import DISCOUNTED_CHUNK


def initialize_reward_head(model, *, aggregation, smoothing, head_init, stage, resume) -> None:
    """Carry a loaded model over to the reward semantics of an adaptation / RL run.

    The model arrives with the :class:`~wac.model.runtime.RewardSpec` of its source checkpoint;
    the run predicts a linear-MSE Gaussian reward with the given ``aggregation`` and ``smoothing``.
    ``head_init='preserve'`` keeps the learned reward readout and therefore requires the same
    prediction mode and Gaussian targets; ``'zero'`` resets the final reward layer for a fresh
    linear-MSE head. A same-output resume never changes semantics.
    """
    if head_init not in ('preserve', 'zero'):
        raise ValueError("reward_head_init must be 'preserve' or 'zero'")
    source = model.reward
    if resume and source.terminal_value != 'zero':
        raise ValueError('Resume would change terminal-V semantics; use an explicit new run')
    if aggregation == DISCOUNTED_CHUNK:
        if resume and source.aggregation != aggregation:
            raise ValueError('Cannot change forward reward semantics on resume')
        if head_init != 'preserve':
            raise ValueError('Endpoint-discounted adaptation preserves the learned reward readout')
    elif source.aggregation != aggregation:
        if resume or stage != 2 or head_init != 'zero':
            raise ValueError('Checkpoint reward aggregation mismatch; retrain explicitly')
        if aggregation != CHUNK:
            raise ValueError('Cannot downgrade chunk checkpoint semantics')
    if resume or head_init == 'preserve':
        if source.mode != 'linear_mse':
            raise ValueError('Checkpoint reward semantics mismatch')
        if head_init == 'preserve' and source.smoothing != smoothing:
            raise ValueError('Preserved reward head requires identical Gaussian targets')
    else:
        with torch.no_grad():
            model.reward_out.weight.zero_()
    model.set_reward(replace(source, mode='linear_mse', aggregation=aggregation, smoothing=smoothing,
                             terminal_value='zero'))
