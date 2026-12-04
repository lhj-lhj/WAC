"""One policy expert body with masked action, V and Q token groups."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from flux2.model import MLPEmbedder, Modulation, timestep_embedding
from wac.model.conditioning import ActionEmbedding
from wac.model.expert_blocks import ScalarHead, SlimDoubleBlock, SlimSingleBlock, _mixed_query_attention


def _stitch(parts: list[tuple[int, tuple[Tensor, Tensor, Tensor]]]):
    return tuple(torch.cat([value[index].expand(-1, length, -1)
                            for length, value in parts], dim=1)
                 for index in range(3))


class PolicyExpert(nn.Module):
    """Slim FLUX-shaped body shared by the action, V and Q token groups.

    Pretraining supervises action imitation (and V with paired TD); the V/Q queries and
    readouts that a stage does not supervise stay frozen.
    """
    def __init__(self, *, action_dim: int, horizon: int, hidden_dim: int,
                 num_heads: int, attn_head_dim: int, num_layers_double: int,
                 num_layers_single: int, mlp_ratio: float, num_embodiments: int = 0):
        super().__init__()
        if min(action_dim, horizon, hidden_dim, num_heads, attn_head_dim) <= 0:
            raise ValueError("Policy dimensions and horizon must be positive")
        self.action_dim, self.horizon = int(action_dim), int(horizon)
        self.hidden_dim, self.num_heads = int(hidden_dim), int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.with_q = False
        self.value_slice = slice(0, 1)
        self.action_slice = slice(1, 1 + self.horizon)
        self.action_encoder = ActionEmbedding(action_dim, hidden_dim, num_embodiments)
        self.value_token = nn.Embedding(1, hidden_dim)
        self.q_token = nn.Embedding(1, hidden_dim)
        nn.init.normal_(self.value_token.weight, std=0.02)
        nn.init.normal_(self.q_token.weight, std=0.02)
        self.time_in = MLPEmbedder(256, hidden_dim, disable_bias=True)
        self.double_stream_modulation_img = Modulation(hidden_dim, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(hidden_dim, double=False, disable_bias=True)
        block_args = (hidden_dim, num_heads, attn_head_dim, mlp_ratio)
        self.double_blocks = nn.ModuleList(SlimDoubleBlock(*block_args) for _ in range(num_layers_double))
        self.single_blocks = nn.ModuleList(SlimSingleBlock(*block_args) for _ in range(num_layers_single))
        self.action_head = ScalarHead(hidden_dim, action_dim)
        self.value_head = ScalarHead(hidden_dim)
        self.q_head = ScalarHead(hidden_dim)
        self.freeze_unsupervised_readouts()

    @property
    def token_count(self):
        return (1 + self.horizon) * (2 if self.with_q else 1)

    def position_ids(self, robot_ids, batch, device):
        groups = [(1, 8), (self.horizon, 3)]  # V and noisy action
        if self.with_q:
            groups.extend(((self.horizon, 4), (1, 9)))
        return torch.cat([robot_ids(batch_size=batch, length=n, segment_id=sid, device=device)
                          for n, sid in groups], dim=1)

    def freeze_unsupervised_readouts(self) -> None:
        """Stage1 retains V/Q structure without unlabelled trainable readouts."""
        for module in (self.value_token, self.q_token, self.value_head, self.q_head):
            module.requires_grad_(False)

    def prepare(self, noisy_action: Tensor, clean_action: Tensor | None, timestep: Tensor, embodiment_id: Tensor | None = None):
        batch = noisy_action.shape[0]
        expected = (batch, self.horizon, self.action_dim)
        if noisy_action.shape != expected:
            raise ValueError(f"Noisy policy action must have shape {expected}")
        if timestep.shape not in ((batch,), (batch,self.horizon)):
            raise ValueError("Policy timestep must have shape [B]")
        dtype = self.action_encoder.weight.dtype
        action = self.action_encoder(noisy_action.to(dtype=dtype), embodiment_id)
        parts = [self.value_token.weight[None].expand(batch, -1, -1), action]
        if self.with_q:
            if clean_action is None or clean_action.shape != expected:
                raise ValueError(f"Q requires clean policy action with shape {expected}")
            parts.extend((self.action_encoder(clean_action.to(dtype=dtype), embodiment_id),
                          self.q_token.weight[None].expand(batch, -1, -1)))
        tokens = torch.cat(parts, dim=1)
        clean_vec = self.time_in(timestep_embedding(timestep.new_zeros(batch), 256).to(dtype=dtype))
        action_vec = self.time_in(timestep_embedding(timestep.reshape(-1), 256).to(dtype=dtype))
        if timestep.ndim==2: action_vec=action_vec.reshape(batch,self.horizon,-1)
        return tokens, clean_vec, action_vec

    def modulations(self, clean_vec: Tensor, action_vec: Tensor):
        clean_double = self.double_stream_modulation_img(clean_vec)
        action_double = self.double_stream_modulation_img(action_vec)
        groups = [(1, clean_double), (self.horizon, action_double)]
        if self.with_q:
            groups.extend(((self.horizon, clean_double), (1, clean_double)))
        double = tuple(_stitch([(length, mod[index]) for length, mod in groups])
                       for index in range(2))
        clean_single = self.single_stream_modulation(clean_vec)[0]
        action_single = self.single_stream_modulation(action_vec)[0]
        single_groups = [(1, clean_single), (self.horizon, action_single)]
        if self.with_q:
            single_groups.extend(((self.horizon, clean_single), (1, clean_single)))
        single = _stitch(single_groups)
        return double, single

    def advance(self, block, tokens: Tensor, pe: Tensor, modulation,
                condition_k: Tensor, condition_v: Tensor, mask: Tensor):
        """Read attached SFT C K/V and masked own tokens once per FLUX layer."""
        batch, length = tokens.shape[:2]
        expected = (batch, length, condition_k.shape[1] + length)
        if (length != self.token_count
                or condition_k.shape != condition_v.shape
                or mask.shape != expected or mask.dtype != torch.bool):
            raise ValueError("Policy mixed-attention shape or mask mismatch")
        state = block.prepare_qkv(tokens, pe, modulation)
        k = torch.cat((condition_k, state["k"]), dim=1)
        v = torch.cat((condition_v, state["v"]), dim=1)
        attention = _mixed_query_attention(state["q"], k, v, num_heads=self.num_heads,
                                           head_dim=self.attn_head_dim, key_mask=mask)
        return block.apply_post(attention, state)

    def predict(self, tokens: Tensor, clean_vec: Tensor, action_vec: Tensor):
        """Return action velocity, V and optional Q (absent on the compact route)."""
        action = self.action_head(tokens[:, self.action_slice], action_vec)
        value = self.value_head(tokens[:, self.value_slice], clean_vec).squeeze(1)
        q_value = self.q_head(tokens[:, -1:], clean_vec).squeeze(1) if self.with_q else None
        return action, value, q_value
