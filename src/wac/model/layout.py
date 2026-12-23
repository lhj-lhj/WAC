"""Token positions, attention masks and padding for missing views and robot dimensions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

# ImageWAM places the reference and target on separate FLUX time coordinates.
REF_IMAGE_TIME_ID = 10
TARGET_IMAGE_TIME_ID = 0


def text_position_ids(batch_size: int, length: int, device: torch.device) -> Tensor:
    ids = torch.zeros(batch_size, length, 4, device=device, dtype=torch.long)
    ids[:, :, 3] = torch.arange(length, device=device)
    return ids


def image_position_ids(
    batch_size: int,
    *,
    grid_height: int,
    grid_width: int,
    time_coord: Tensor,
    device: torch.device,
    view_count: int = 1,
) -> Tensor:
    if view_count < 1 or grid_height % view_count:
        raise ValueError("Image grid must contain complete per-view rows")
    if view_count > 1:
        return torch.cat([image_position_ids(batch_size, grid_height=grid_height//view_count,
            grid_width=grid_width, time_coord=time_coord+view, device=device)
            for view in range(view_count)],dim=1)
    height = torch.arange(grid_height, device=device)
    width = torch.arange(grid_width, device=device)
    spatial = torch.cartesian_prod(height, width)
    ids = torch.zeros(
        batch_size,
        grid_height * grid_width,
        4,
        device=device,
        dtype=torch.long,
    )
    ids[:, :, 0] = time_coord.to(device=device, dtype=torch.long).reshape(batch_size, 1)
    ids[:, :, 1:3] = spatial[None]
    return ids


@dataclass(frozen=True)
class SequenceSegments:
    """FLUX order: [packed L/S | I | R | U | G | optional Q | noisy S-prime | noisy I-prime].

    language is the FLUX text stream, including the proprioceptive tokens and trailing
    padding. The proprio index is sample-specific, so attention uses explicit
    state_positions rather than treating this entire slice as language L.
    """
    language: slice
    current_image: slice
    reward: slice
    cont: slice
    clean_action: slice
    world_q: slice
    future_state: slice
    future_image: slice
    total_length: int

    @property
    def condition(self) -> slice:
        return slice(0, self.current_image.stop)

    @classmethod
    def from_lengths(cls, *, text: int, ref_image: int, clean_action: int,
                     future_state: int, future_image: int, world_q: bool = False) -> "SequenceSegments":
        lengths = (text, ref_image, 1, 1, clean_action, int(world_q), future_state, future_image)
        if any(type(length) is not int or length < 0 for length in lengths):
            raise ValueError("FLUX segment lengths must be non-negative integers")
        if text < 1 or ref_image < 1 or future_state != 2 or future_image < 1:
            raise ValueError("Expected packed text/proprio, current image, two future-state tokens and future image")
        slices, offset = [], 0
        for length in lengths:
            slices.append(slice(offset, offset + length))
            offset += length
        return cls(*slices, total_length=offset)


def build_attention_bias(segments: SequenceSegments, *, state_positions: Tensor,
                         context_mask: Tensor, batch_size: int, dtype: torch.dtype,
                         device: torch.device | str, image_token_mask: Tensor | None = None,
                         prefix_only: bool = False) -> Tensor:
    """Return [B,1,N,N] bias for every FLUX double/single block.

    L->L; S->L/S; I->C; R->C/R; U->C/U; G->C/G; Q->C/G/Q;
    S-prime->C/G/S-prime; I-prime->C/G/I-prime. No R/U or target cross reads.
    """
    if not dtype.is_floating_point:
        raise TypeError("Attention bias requires a floating dtype")
    text = segments.language.stop
    if context_mask.shape != (batch_size, text):
        raise ValueError("context_mask must describe the packed FLUX text stream")
    if state_positions.shape != (batch_size, 2) or state_positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("state_positions must index each current-state token in every row")
    context_mask = context_mask.to(device=device, dtype=torch.bool)
    state_positions = state_positions.to(device=device, dtype=torch.long)
    positions = torch.arange(text, device=device)
    # pack_state_tokens places both state tokens immediately after valid text.
    n = segments.clean_action.start if prefix_only else segments.total_length
    allowed = torch.zeros(batch_size, n, n, device=device, dtype=torch.bool)
    is_state = context_mask & (positions[None] >= state_positions[:, :1])
    is_language = context_mask & ~is_state
    allowed[:, :text, :text] = (
        is_language[:, :, None] & is_language[:, None, :]
    ) | (is_state[:, :, None] & context_mask[:, None, :])
    c, g = segments.condition, segments.clean_action
    for query in (segments.current_image, segments.reward, segments.cont, g, segments.world_q,
                  segments.future_state, segments.future_image):
        allowed[:, query, c] = True
    for query in (g, segments.world_q, segments.future_state, segments.future_image):
        allowed[:, query, g] = True
    for query in (segments.reward, segments.cont, g, segments.world_q,
                  segments.future_state, segments.future_image):
        allowed[:, query, query] = True
    valid_keys = torch.ones(batch_size, n, device=device, dtype=torch.bool)
    valid_keys[:, :text] = context_mask
    if image_token_mask is not None:
        im = image_token_mask.to(device=device, dtype=torch.bool)
        if im.shape != (batch_size, segments.current_image.stop-segments.current_image.start):
            raise ValueError("Image padding mask shape mismatch")
        valid_keys[:, segments.current_image] = im
        if not prefix_only:
            valid_keys[:, segments.future_image] = im
    allowed &= valid_keys[:, None, :]
    padded_batch, padded_index = torch.where(~context_mask)
    allowed[padded_batch, padded_index, :] = False
    allowed[padded_batch, padded_index, padded_index] = True
    return torch.zeros(batch_size, 1, n, n, device=device, dtype=dtype).masked_fill(
        ~allowed[:, None], float("-inf"))


def build_policy_attention_mask(condition_key_mask: Tensor, horizon: int) -> Tensor:
    """V and noisy actions each see the condition and their own group."""
    if condition_key_mask.ndim != 2 or condition_key_mask.dtype != torch.bool:
        raise ValueError("condition_key_mask must be boolean [B,C]")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Policy horizon must be a positive integer")
    batch, c = condition_key_mask.shape
    allowed = condition_key_mask.new_zeros((batch, 1 + horizon, c + 1 + horizon))
    allowed[:, :, :c] = condition_key_mask[:, None, :]
    allowed[:, 0, c] = True
    allowed[:, 1:, c + 1:] = True
    return allowed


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
