"""Slim FLUX-compatible blocks for the policy expert.

The block adapter follows the pinned ImageWAM FLUX.2 action expert. It keeps
FLUX attention head width while allowing a smaller independent expert body.
"""

from __future__ import annotations

import torch
from einops import rearrange
from flux2.model import MLPEmbedder, Modulation, QKNorm, SiLUActivation, apply_rope, timestep_embedding
from torch import Tensor, nn
from torch.nn import functional as F


def _flatten_heads(value: Tensor) -> Tensor:
    return value.transpose(1, 2).reshape(
        value.shape[0], value.shape[2], value.shape[1] * value.shape[3]
    )

def _mixed_query_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    num_heads: int,
    head_dim: int,
    key_mask: Tensor,
) -> Tensor:
    """Run ImageWAM-style mixed attention for expert queries only."""

    batch, query_length, _ = q.shape
    key_length = k.shape[1]
    q = q.view(batch, query_length, num_heads, head_dim).transpose(1, 2)
    k = k.view(batch, key_length, num_heads, head_dim).transpose(1, 2)
    v = v.view(batch, key_length, num_heads, head_dim).transpose(1, 2)
    if key_mask.ndim == 2 and key_mask.shape == (batch, key_length):
        mask = key_mask[:, None, None, :].expand(batch, 1, query_length, key_length)
    elif key_mask.ndim == 3 and key_mask.shape == (batch, query_length, key_length):
        # Each policy token group preserves its own dependency rows.
        mask = key_mask[:, None]
    else:
        raise ValueError("Mixed attention mask must match [B,K] or [B,Q,K]")
    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    )
    return out.transpose(1, 2).reshape(batch, query_length, num_heads * head_dim)

class SlimSelfAttention(nn.Module):
    """ImageWAM-compatible slim attention with full FLUX head width."""

    def __init__(self, hidden_dim: int, num_heads: int, attn_head_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.qkv = nn.Linear(self.hidden_dim, 3 * self.attn_dim, bias=False)
        self.norm = QKNorm(self.attn_head_dim)
        self.proj = nn.Linear(self.attn_dim, self.hidden_dim, bias=False)

class SlimDoubleBlock(nn.Module):
    """The image branch of ImageWAM's slim FLUX.2 double block."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        attn_head_dim: int,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_dim = int(num_heads) * int(attn_head_dim)
        mlp_hidden_dim = int(round(hidden_dim * float(mlp_ratio)))
        self.img_norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_attn = SlimSelfAttention(hidden_dim, num_heads, attn_head_dim)
        self.img_norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim * 2, bias=False),
            SiLUActivation(),
            nn.Linear(mlp_hidden_dim, hidden_dim, bias=False),
        )

    def prepare_qkv(self, x: Tensor, pe: Tensor, modulation) -> dict[str, Tensor]:
        mod1, mod2 = modulation
        shift1, scale1, gate1 = mod1
        shift2, scale2, gate2 = mod2
        x_mod = (1 + scale1) * self.img_norm1(x) + shift1
        qkv = self.img_attn.qkv(x_mod)
        q, k, v = rearrange(
            qkv, "b l (three h d) -> three b h l d", three=3, h=self.num_heads
        )
        q, k = self.img_attn.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        return {
            "q": _flatten_heads(q),
            "k": _flatten_heads(k),
            "v": _flatten_heads(v),
            "residual": x,
            "shift2": shift2,
            "scale2": scale2,
            "gate1": gate1,
            "gate2": gate2,
        }

    def apply_post(self, attention: Tensor, state: dict[str, Tensor]) -> Tensor:
        x = state["residual"] + state["gate1"] * self.img_attn.proj(attention)
        return x + state["gate2"] * self.img_mlp(
            (1 + state["scale2"]) * self.img_norm2(x) + state["shift2"]
        )

class SlimSingleBlock(nn.Module):
    """ImageWAM's slim FLUX.2 single block, unchanged in computation."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        attn_head_dim: int,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_dim = int(num_heads) * int(attn_head_dim)
        self.mlp_hidden_dim = int(round(hidden_dim * float(mlp_ratio)))
        self.linear1 = nn.Linear(
            hidden_dim,
            3 * self.attn_dim + self.mlp_hidden_dim * 2,
            bias=False,
        )
        self.linear2 = nn.Linear(self.attn_dim + self.mlp_hidden_dim, hidden_dim, bias=False)
        self.norm = QKNorm(attn_head_dim)
        self.pre_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp_act = SiLUActivation()

    def prepare_qkv(self, x: Tensor, pe: Tensor, modulation) -> dict[str, Tensor]:
        shift, scale, gate = modulation
        x_mod = (1 + scale) * self.pre_norm(x) + shift
        qkv, mlp = torch.split(
            self.linear1(x_mod),
            [3 * self.attn_dim, self.mlp_hidden_dim * 2],
            dim=-1,
        )
        q, k, v = rearrange(
            qkv, "b l (three h d) -> three b h l d", three=3, h=self.num_heads
        )
        q, k = self.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        return {
            "q": _flatten_heads(q),
            "k": _flatten_heads(k),
            "v": _flatten_heads(v),
            "mlp": mlp,
            "gate": gate,
            "residual": x,
        }

    def apply_post(self, attention: Tensor, state: dict[str, Tensor]) -> Tensor:
        output = self.linear2(torch.cat((attention, self.mlp_act(state["mlp"])), dim=2))
        return state["residual"] + state["gate"] * output

class ScalarHead(nn.Module):
    """ImageWAM-style AdaLN readout for a scalar or an action vector."""

    def __init__(self, hidden_dim: int, output_dim: int = 1) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, output_dim, bias=False)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=False)
        )

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        if vec.ndim==2: shift,scale=shift[:,None],scale[:,None]
        return self.linear((1 + scale) * self.norm_final(x) + shift)

def _resize_tensor_to_shape(source: Tensor, target_shape: tuple[int, ...]) -> Tensor:
    """ImageWAM's axis-wise linear interpolation used for slim expert init."""

    if tuple(source.shape) == target_shape:
        return source
    output = source.float()
    while output.ndim < len(target_shape):
        output = output.unsqueeze(0)
    while output.ndim > len(target_shape):
        if output.shape[0] != 1:
            raise ValueError(
                f"cannot reduce source shape {tuple(source.shape)} to {target_shape}"
            )
        output = output.squeeze(0)
    for dimension, new_size in enumerate(target_shape):
        if output.shape[dimension] == new_size:
            continue
        permutation = [index for index in range(output.ndim) if index != dimension] + [dimension]
        inverse = [0] * output.ndim
        for index, original in enumerate(permutation):
            inverse[original] = index
        transposed = output.permute(*permutation).contiguous()
        flat = transposed.reshape(-1, 1, transposed.shape[-1])
        flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
        output = flat.reshape(*transposed.shape[:-1], new_size).permute(*inverse).contiguous()
    return output.to(dtype=source.dtype)


@torch.no_grad()
def initialize_expert_from_backbone(expert: nn.Module, flux: nn.Module, *, alpha_scaling: bool = True) -> tuple[int, int]:
    """Transfer only the slim body/modulation from official FLUX parameters.

    The action adapter, V query and readout heads are initialized from scratch.
    Missing body tensors are errors; initialization never silently leaves them random.
    """
    source_state, target_state = flux.state_dict(), expert.state_dict()
    fresh_prefixes = ("action_encoder.", "value_token.", "action_head.", "value_head.")
    expected_missing = {name for name in target_state if name.startswith(fresh_prefixes)}
    mapped, copied, resized = {}, 0, 0
    for name, target in target_state.items():
        if name in expected_missing:
            continue
        if name not in source_state:
            raise RuntimeError(f"Missing FLUX source for policy body tensor: {name}")
        source = source_state[name]
        if source.shape == target.shape:
            value = source
            copied += 1
        else:
            value = _resize_tensor_to_shape(source, tuple(target.shape))
            if alpha_scaling and source.ndim >= 2 and source.shape[-1] != target.shape[-1]:
                value = value.float() * (float(source.shape[-1]) / float(target.shape[-1])) ** 0.5
            resized += 1
        mapped[name] = value.to(device=target.device, dtype=target.dtype)
    result = expert.load_state_dict(mapped, strict=False)
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(f"Policy expert transfer mismatch: {result}")
    return copied, resized


def _stitch(parts: list[tuple[int, tuple[Tensor, Tensor, Tensor]]]):
    return tuple(torch.cat([value[index].expand(-1, length, -1)
                            for length, value in parts], dim=1)
                 for index in range(3))


class PolicyExpert(nn.Module):
    """Shared action and V expert. Only the world backbone reads clean actions for Q."""

    def __init__(self, *, action_dim: int, horizon: int, hidden_dim: int,
                 num_heads: int, attn_head_dim: int, num_layers_double: int,
                 num_layers_single: int, mlp_ratio: float):
        super().__init__()
        if min(action_dim, horizon, hidden_dim, num_heads, attn_head_dim) <= 0:
            raise ValueError("Policy dimensions and horizon must be positive")
        self.action_dim, self.horizon = int(action_dim), int(horizon)
        self.hidden_dim, self.num_heads = int(hidden_dim), int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.value_slice = slice(0, 1)
        self.action_slice = slice(1, 1 + self.horizon)
        self.action_encoder = nn.Linear(action_dim, hidden_dim, bias=False)
        self.value_token = nn.Embedding(1, hidden_dim)
        nn.init.normal_(self.value_token.weight, std=0.02)
        self.time_in = MLPEmbedder(256, hidden_dim, disable_bias=True)
        self.double_stream_modulation_img = Modulation(hidden_dim, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(hidden_dim, double=False, disable_bias=True)
        block_args = (hidden_dim, num_heads, attn_head_dim, mlp_ratio)
        self.double_blocks = nn.ModuleList(SlimDoubleBlock(*block_args) for _ in range(num_layers_double))
        self.single_blocks = nn.ModuleList(SlimSingleBlock(*block_args) for _ in range(num_layers_single))
        self.action_head = ScalarHead(hidden_dim, action_dim)
        self.value_head = ScalarHead(hidden_dim)

    @property
    def token_count(self):
        return 1 + self.horizon

    def position_ids(self, robot_ids, batch, device):
        groups = [(1, 8), (self.horizon, 3)]  # V and noisy action
        return torch.cat([robot_ids(batch_size=batch, length=n, segment_id=sid, device=device)
                          for n, sid in groups], dim=1)

    def prepare(self, noisy_action: Tensor, timestep: Tensor):
        batch = noisy_action.shape[0]
        expected = (batch, self.horizon, self.action_dim)
        if noisy_action.shape != expected:
            raise ValueError(f"Noisy policy action must have shape {expected}")
        if timestep.shape != (batch,):
            raise ValueError("Policy timestep must have shape [B]")
        dtype = self.action_encoder.weight.dtype
        action = self.action_encoder(noisy_action.to(dtype=dtype))
        parts = [self.value_token.weight[None].expand(batch, -1, -1), action]
        tokens = torch.cat(parts, dim=1)
        clean_vec = self.time_in(timestep_embedding(timestep.new_zeros(batch), 256).to(dtype=dtype))
        action_vec = self.time_in(timestep_embedding(timestep, 256).to(dtype=dtype))
        return tokens, clean_vec, action_vec

    def modulations(self, clean_vec: Tensor, action_vec: Tensor):
        clean_double = self.double_stream_modulation_img(clean_vec)
        action_double = self.double_stream_modulation_img(action_vec)
        groups = [(1, clean_double), (self.horizon, action_double)]
        double = tuple(_stitch([(length, mod[index]) for length, mod in groups])
                       for index in range(2))
        clean_single = self.single_stream_modulation(clean_vec)[0]
        action_single = self.single_stream_modulation(action_vec)[0]
        single_groups = [(1, clean_single), (self.horizon, action_single)]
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
        """Return action velocity and state value."""
        action = self.action_head(tokens[:, self.action_slice], action_vec)
        value = self.value_head(tokens[:, self.value_slice], clean_vec).squeeze(1)
        return action, value
