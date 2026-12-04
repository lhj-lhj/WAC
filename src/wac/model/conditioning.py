"""Encode robot state and pack its tokens after the valid FLUX text tokens."""
from __future__ import annotations

import torch
from torch import Tensor, nn


# Native state contracts: (arm or wrist channels, hand or gripper channels).
# The RoCo embodiment additionally uses the five torso slots after the hand blocks.
STATE_CHANNELS = {
    80: ((*range(9), *range(34, 43)), (*range(9, 34), *range(43, 68))),
    62: (tuple(range(18)), tuple(range(18, 62))),
    46: ((*range(7), *range(23, 30)), (*range(7, 23), *range(30, 46))),
    23: (tuple(range(7)), tuple(range(7, 23))),
    14: ((*range(6), *range(7, 13)), (6, 13)),
}
HAND_TYPE = {
    "sharpa_north": "sharpa_wave", "ftp1_sharpa_north": "sharpa_wave",
    "roco_north": "sharpa_wave", "trex_vega": "sharpa_wave", "galbot": "sharpa_wave",
    "droid_franka": "parallel_gripper", "dexjoco": "dexjoco_hand",
}


def state_channels(state_dim, embodiments):
    arm, hand = STATE_CHANNELS[state_dim]
    if "roco_north" in embodiments:
        if state_dim != 80:
            raise ValueError("RoCo joint conditioning requires the unified 80-D layout")
        arm = (*arm, *range(68, 73))
    return arm, hand


class ActionEmbedding(nn.Linear):
    """Project each physical action and add a learned offset for its embodiment.

    The extra weight columns store the embedding table alongside the continuous
    projection. Their indices are internal and never enter action normalization.
    """
    def __init__(self, action_dim: int, width: int, num_embodiments: int = 0):
        super().__init__(action_dim + num_embodiments, width, bias=False)
        self.action_dim = action_dim
        self.num_embodiments = num_embodiments
        if num_embodiments:
            with torch.no_grad():
                self.weight[:, action_dim:].zero_()

    def forward(self, action: Tensor, embodiment_id: Tensor | None = None) -> Tensor:
        if not self.num_embodiments:
            return super().forward(action)
        if embodiment_id is None or embodiment_id.shape != (action.shape[0],):
            raise ValueError("Action conditioning requires one embodiment ID per sample")
        projected = nn.functional.linear(action, self.weight[:, :self.action_dim])
        table = self.weight[:, self.action_dim:].T
        bias = nn.functional.embedding(embodiment_id.to(table.device), table)
        return projected + bias[:, None].to(projected.dtype)


class ArmHandEncoder(nn.Module):
    """Two independent projections of normalized values and their presence masks."""

    def __init__(self, state_dim: int, width: int, embodiments: tuple[str, ...]):
        super().__init__()
        if state_dim not in STATE_CHANNELS:
            raise ValueError(f"No arm/hand channel layout for state_dim={state_dim}")
        self.arm_channels, self.hand_channels = state_channels(state_dim, embodiments)
        self.arm = nn.Linear(2 * len(self.arm_channels), width)
        self.hand = nn.Linear(2 * len(self.hand_channels), width)
        # On fixed hardware the projection biases already identify the two roles.
        self.hand_embedding = None
        if embodiments:
            hand_types = tuple(HAND_TYPE[name] for name in embodiments)
            vocabulary = tuple(dict.fromkeys(hand_types))
            self.register_buffer("hand_ids", torch.tensor([vocabulary.index(h) for h in hand_types]))
            self.hand_embedding = nn.Embedding(len(vocabulary), width,
                                               _weight=torch.zeros(len(vocabulary), width))

    def forward(self, state: Tensor, mask: Tensor, embodiment_id: Tensor | None) -> Tensor:
        values = state.masked_fill(~mask, 0)
        inputs = torch.stack((values, mask.to(values.dtype)), dim=1)
        arm = self.arm(inputs[:, :, self.arm_channels].flatten(1))
        hand = self.hand(inputs[:, :, self.hand_channels].flatten(1))
        if self.hand_embedding is not None:
            hand = hand + self.hand_embedding(self.hand_ids.index_select(0, embodiment_id)).to(hand.dtype)
        return torch.stack((arm, hand), dim=1)


class FutureStateEncoder(nn.Module):
    """Project the two groups of one noisy endpoint into FLUX token space."""

    def __init__(self, state_dim: int, width: int, embodiments=()):
        super().__init__()
        self.arm_channels, self.hand_channels = state_channels(state_dim, embodiments)
        self.arm = nn.Linear(len(self.arm_channels), width, bias=False)
        self.hand = nn.Linear(len(self.hand_channels), width, bias=False)

    def forward(self, state: Tensor) -> Tensor:
        return torch.cat((self.arm(state[..., self.arm_channels]),
                          self.hand(state[..., self.hand_channels])), dim=1)


class FutureStateDecoder(nn.Module):
    """Map the two predicted velocities back to one vector in native dataset order."""

    def __init__(self, state_dim: int, width: int, embodiments=()):
        super().__init__()
        self.state_dim = state_dim
        self.arm_channels, self.hand_channels = state_channels(state_dim, embodiments)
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
    if tokens.ndim != 3 or tokens.shape[0] != batch or tokens.shape[-1] != width:
        raise ValueError("State tokens must match the batch and width of the text context")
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
