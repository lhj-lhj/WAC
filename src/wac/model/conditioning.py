"""Encode robot state and pack its tokens after the valid FLUX text tokens."""
from __future__ import annotations

import torch
from torch import Tensor, nn


# Native state contracts: (arm or wrist channels, hand or gripper channels).
STATE_CHANNELS = {
    46: ((*range(7), *range(23, 30)), (*range(7, 23), *range(30, 46))),
    14: ((*range(6), *range(7, 13)), (6, 13)),
}


class ArmHandEncoder(nn.Module):
    """Two independent projections of normalized values and their presence masks."""

    def __init__(self, state_dim: int, width: int):
        super().__init__()
        if state_dim not in STATE_CHANNELS:
            raise ValueError(f"No arm/hand channel layout for state_dim={state_dim}")
        self.arm_channels, self.hand_channels = STATE_CHANNELS[state_dim]
        self.arm = nn.Linear(2 * len(self.arm_channels), width)
        self.hand = nn.Linear(2 * len(self.hand_channels), width)

    def forward(self, state: Tensor, mask: Tensor) -> Tensor:
        values = state.masked_fill(~mask, 0)
        inputs = torch.stack((values, mask.to(values.dtype)), dim=1)
        arm = self.arm(inputs[:, :, self.arm_channels].flatten(1))
        hand = self.hand(inputs[:, :, self.hand_channels].flatten(1))
        return torch.stack((arm, hand), dim=1)


class FutureStateEncoder(nn.Module):
    """Project the two groups of one noisy endpoint into FLUX token space."""

    def __init__(self, state_dim: int, width: int):
        super().__init__()
        self.arm_channels, self.hand_channels = STATE_CHANNELS[state_dim]
        self.arm = nn.Linear(len(self.arm_channels), width, bias=False)
        self.hand = nn.Linear(len(self.hand_channels), width, bias=False)

    def forward(self, state: Tensor) -> Tensor:
        return torch.cat((self.arm(state[..., self.arm_channels]),
                          self.hand(state[..., self.hand_channels])), dim=1)


class FutureStateDecoder(nn.Module):
    """Map the two predicted velocities back to one vector in native dataset order."""

    def __init__(self, state_dim: int, width: int):
        super().__init__()
        self.state_dim = state_dim
        self.arm_channels, self.hand_channels = STATE_CHANNELS[state_dim]
        self.arm = nn.Linear(width, len(self.arm_channels), bias=False)
        self.hand = nn.Linear(width, len(self.hand_channels), bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        arm = self.arm(tokens[:, :1])
        hand = self.hand(tokens[:, 1:2])
        velocity = arm.new_zeros(arm.shape[0], 1, self.state_dim)
        velocity[..., self.arm_channels] = arm
        velocity[..., self.hand_channels] = hand
        return velocity


def pack_state_tokens(context: Tensor, context_mask: Tensor | None, tokens: Tensor):
    """Pack valid text, all state tokens, then padding. Return their exact positions."""
    batch, length, width = context.shape
    if tokens.shape != (batch, 2, width):
        raise ValueError("Expected arm and hand tokens matching the text context")
    if context_mask is None:
        context_mask = torch.ones(batch, length, device=context.device, dtype=torch.bool)
    if context_mask.shape != (batch, length):
        raise ValueError("context_mask must match [batch,text_tokens]")
    context_mask = context_mask.to(device=context.device, dtype=torch.bool)
    count = tokens.shape[1]
    text_lengths = context_mask.sum(1, keepdim=True)
    state_positions = text_lengths + torch.arange(count, device=context.device)
    valid_rank = context_mask.cumsum(1) - 1
    invalid_rank = (~context_mask).cumsum(1) - 1
    indices = torch.where(context_mask, valid_rank, text_lengths + count + invalid_rank)
    indices = torch.cat((indices, state_positions), dim=1)
    packed = torch.empty(batch, length + count, width, device=context.device, dtype=context.dtype)
    packed.scatter_(1, indices[..., None].expand(-1, -1, width), torch.cat((context, tokens), dim=1))
    mask = torch.arange(length + count, device=context.device) < text_lengths + count
    return packed, mask, state_positions
