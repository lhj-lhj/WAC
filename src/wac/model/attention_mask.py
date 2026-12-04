"""Every-layer visibility for the two fixed attention routes of the WAC model."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor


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

    @property
    def clean_condition(self) -> slice:
        return self.condition

    @classmethod
    def from_lengths(cls, *, text: int, ref_image: int, clean_action: int,
                     future_state: int, future_image: int, world_q: bool = False) -> "SequenceSegments":
        lengths = (text, ref_image, 1, 1, clean_action, int(world_q), future_state, future_image)
        if any(type(length) is not int or length < 0 for length in lengths):
            raise ValueError("FLUX segment lengths must be non-negative integers")
        if text < 1 or ref_image < 1 or future_state not in (1, 2) or future_image < 1:
            raise ValueError("Expected packed text/proprio, current image, one or two future-state tokens and future image")
        slices, offset = [], 0
        for length in lengths:
            slices.append(slice(offset, offset + length))
            offset += length
        return cls(*slices, total_length=offset)


def build_attention_bias(segments: SequenceSegments, *, state_positions: Tensor,
                         context_mask: Tensor, batch_size: int, dtype: torch.dtype,
                         device: torch.device | str, image_token_mask: Tensor | None = None) -> Tensor:
    """Return [B,1,N,N] bias for every FLUX double/single block.

    L->L; S->L/S; I->C; R->C/R; U->C/U; G->C/G; Q->C/G/Q;
    S-prime->C/G/S-prime; I-prime->C/G/I-prime. No R/U or target cross reads.
    """
    if not dtype.is_floating_point:
        raise TypeError("Attention bias requires a floating dtype")
    text = segments.language.stop
    if context_mask.shape != (batch_size, text):
        raise ValueError("context_mask must describe the packed FLUX text stream")
    if state_positions.ndim == 1:
        state_positions = state_positions[:, None]
    if (state_positions.ndim != 2 or state_positions.shape[0] != batch_size or state_positions.shape[1] not in (1, 2)
            or state_positions.dtype not in (torch.int32, torch.int64)):
        raise ValueError("state_positions must index each current-state token in every row")
    context_mask = context_mask.to(device=device, dtype=torch.bool)
    state_positions = state_positions.to(device=device, dtype=torch.long)
    positions = torch.arange(text, device=device)
    valid_counts = context_mask.sum(1)
    count = state_positions.shape[1]
    expected = valid_counts[:, None] - count + torch.arange(count, device=device)
    if (bool(torch.any(valid_counts < count))
            or not torch.equal(context_mask, positions[None] < valid_counts[:, None])
            or not torch.equal(state_positions, expected)):
        raise ValueError("Packed text must contain valid L, then S, then only padding")
    n = segments.total_length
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
        valid_keys[:, segments.future_image] = im
    allowed &= valid_keys[:, None, :]
    padded_batch, padded_index = torch.where(~context_mask)
    allowed[padded_batch, padded_index, :] = False
    allowed[padded_batch, padded_index, padded_index] = True
    return torch.zeros(batch_size, 1, n, n, device=device, dtype=dtype).masked_fill(
        ~allowed[:, None], float("-inf"))


def build_policy_attention_mask(condition_key_mask: Tensor, horizon: int, *, with_q: bool = True) -> Tensor:
    """Policy reads C and its own group. Only Q also reads the clean action."""
    if condition_key_mask.ndim != 2 or condition_key_mask.dtype != torch.bool:
        raise ValueError("condition_key_mask must be boolean [B,C]")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Policy horizon must be a positive integer")
    batch, c = condition_key_mask.shape
    q = (1 + horizon) * (2 if with_q else 1)
    allowed = torch.zeros(batch, q, c + q, device=condition_key_mask.device,
                          dtype=torch.bool)
    allowed[:, :, :c] = condition_key_mask[:, None, :]
    a, g = slice(1, 1 + horizon), slice(1 + horizon, 1 + 2 * horizon)
    allowed[:, 0, c] = True
    allowed[:, a, c + a.start:c + a.stop] = True
    if with_q:
        allowed[:, g, c + g.start:c + g.stop] = True
        allowed[:, -1, c + g.start:c + g.stop] = True
        allowed[:, -1, -1] = True
    return allowed
