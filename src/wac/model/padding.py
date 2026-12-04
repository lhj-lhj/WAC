"""Zero padding of absent robot dimensions and camera tokens.

Embodiments that lack an arm or a camera (single-arm DexJoCo tasks in the bimanual layout) keep
those action / state dimensions and image tokens at *normalized zero* everywhere: in dataset rows,
after noising, during sampling and in imagined rollouts. The batch carries one boolean mask per
kind -- ``action_dim_mask`` ``[B, action_dim]``, ``state_dim_mask`` ``[B, state_dim]`` and
``image_token_mask`` ``[B, tokens]`` -- and the same masks exclude the padding from the losses.
Batches without a mask (fully populated embodiments) pass through unchanged.
"""

from __future__ import annotations

import torch
from torch import Tensor

MASK_KEYS = {"action": "action_dim_mask", "state": "state_dim_mask", "image": "image_token_mask"}


def mask_value(value: Tensor, batch: dict, kind: str) -> Tensor:
    """Zero the padded entries of ``value``.

    ``kind`` selects the mask: ``"action"`` / ``"state"`` values are ``[B, D]`` or ``[B, steps, D]``
    and are masked along ``D``; ``"image"`` values are ``[B, tokens, channels]`` and are masked
    along ``tokens``.
    """
    mask = batch.get(MASK_KEYS[kind])
    if mask is None:
        return value
    mask = mask.to(device=value.device, dtype=value.dtype)
    if kind == "image":
        mask = mask.unsqueeze(-1)
    elif value.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.shape[0] != value.shape[0]:
        raise ValueError("Padding batch mismatch")
    return value * mask


def element_mask(batch: dict, key: str, value: Tensor) -> Tensor | None:
    """The boolean mask ``batch[key]`` shaped to broadcast against a loss over ``value``.

    ``image_token_mask`` becomes ``[B, tokens, 1]``; dimension masks become ``[B, 1, D]``.
    Returns ``None`` when the batch has no such mask.
    """
    mask = batch.get(key)
    if mask is None:
        return None
    mask = mask.to(device=value.device, dtype=torch.bool)
    return mask.unsqueeze(-1) if key == "image_token_mask" else mask.unsqueeze(1)
