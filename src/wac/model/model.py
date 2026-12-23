"""The WAC model: a FLUX world model with reward / continuation queries and one masked policy expert."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import torch
from flux2.model import Flux2, Flux2Params, apply_rope, timestep_embedding
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from wac.model.conditioning import ArmHandEncoder, FutureStateDecoder, FutureStateEncoder, pack_state_tokens
from wac.model.expert import PolicyExpert, _flatten_heads
from wac.model.flow import FlowConfig
from wac.model.layout import (
    SequenceSegments,
    build_attention_bias,
    build_policy_attention_mask,
    text_position_ids,
)


@dataclass(frozen=True)
class RewardSpec:
    """The scalar head regresses proximity to success at the current observation."""

    smoothing: dict = field(default_factory=lambda: dict(
        kind="pre_success_gaussian", sigma_frames=16., window_frames=48, normalization="peak_one"))
    mode: str = "linear_mse"
    aggregation: str = "frame"
    terminal_value: str = "zero"

    def __post_init__(self) -> None:
        if self.mode != "linear_mse" or self.aggregation != "frame" or self.terminal_value != "zero":
            raise ValueError("Expected a frame MSE reward and zero terminal V")


@dataclass(frozen=True)
class InferenceSettings:
    """Each checkpoint supplies its actor and world denoising grids."""
    flow: FlowConfig = field(default_factory=FlowConfig)
    world_flow: FlowConfig = field(default_factory=FlowConfig)


def reward_spec(objectives) -> RewardSpec:
    return RewardSpec(mode=objectives.reward_prediction_mode, aggregation=objectives.reward_aggregation,
                      smoothing=objectives.reward_smoothing, terminal_value="zero")


@dataclass
class WACOutput:
    image: Tensor
    action: Tensor
    future_state: Tensor
    reward: Tensor
    cont: Tensor
    value: Tensor
    segments: SequenceSegments
    world_q: Tensor | None


def _expand(value: Tensor, length: int) -> Tensor:
    if value.ndim == 2:
        value = value[:, None, :]
    return value.expand(-1, length, -1)


def _stitch_triple(parts: Iterable):
    parts = list(parts)
    return tuple(torch.cat([_expand(mod[i], n) for n, mod in parts], dim=1) for i in range(3))


def _stitch_double(parts: Iterable):
    parts = list(parts)
    return (_stitch_triple((n, mod[0]) for n, mod in parts),
            _stitch_triple((n, mod[1]) for n, mod in parts))


class WACModel(Flux2):
    """Two-module architecture with a strict per-layer information boundary.

    FLUX: [L, S_t, I_t, R, U, G, optional Q, noisy S', noisy I'].
    The policy expert reads the FLUX condition K/V with tokens [V, noisy A].
    The world backbone scores clean actions with Q.
    """

    def __init__(self, params: Flux2Params, *, action_dim: int, state_dim: int,
                 chunk_horizon: int = 16, world_horizon: int | None = None, expert_hidden_dim: int | None = None,
                 action_expert_mlp_ratio: float = 4.0, reward: RewardSpec = RewardSpec(),
                 state_tokens: int = 2, world_q: bool = False,
                 future_state_tokens: int = 2, image_layout: tuple[int, int, int] | None = None) -> None:
        if type(chunk_horizon) is not int or chunk_horizon <= 0:
            raise ValueError("chunk_horizon must be a positive integer")
        super().__init__(params)
        self.params = params
        self.image_layout = image_layout
        self.action_dim, self.state_dim = int(action_dim), int(state_dim)
        self.chunk_horizon = chunk_horizon
        self.world_horizon = chunk_horizon if world_horizon is None else world_horizon
        if type(self.world_horizon) is not int or not 0 < self.world_horizon <= chunk_horizon:
            raise ValueError('Invalid world action horizon')
        self.expert_hidden_dim = int(min(1024, self.hidden_size) if expert_hidden_dim is None else expert_hidden_dim)
        self.action_expert_mlp_ratio = float(action_expert_mlp_ratio)
        if min(self.action_dim, self.state_dim, self.expert_hidden_dim, self.action_expert_mlp_ratio) <= 0:
            raise ValueError("Model dimensions and expert MLP ratio must be positive")
        if state_tokens != 2 or future_state_tokens != 2:
            raise ValueError("WAC requires two current and two future state tokens")
        self.state_tokens = self.future_state_tokens = 2
        self.proprio_encoder = ArmHandEncoder(self.state_dim, params.context_in_dim)
        self.action_in = nn.Linear(self.action_dim, self.hidden_size, bias=False)
        self.future_state_in = FutureStateEncoder(self.state_dim, self.hidden_size)
        self.state_out = FutureStateDecoder(self.state_dim, self.hidden_size)
        self.reward_token = nn.Embedding(1, self.hidden_size)
        self.cont_token = nn.Embedding(1, self.hidden_size)
        nn.init.normal_(self.reward_token.weight, std=0.02)
        nn.init.normal_(self.cont_token.weight, std=0.02)
        self.reward_out = nn.Linear(self.hidden_size, 1, bias=False)
        self.cont_out = nn.Linear(self.hidden_size, 1, bias=False)
        self.policy_expert = PolicyExpert(
            action_dim=self.action_dim, horizon=chunk_horizon,
            hidden_dim=self.expert_hidden_dim, num_heads=self.num_heads,
            attn_head_dim=self.hidden_size // self.num_heads,
            num_layers_double=len(self.double_blocks),
            num_layers_single=len(self.single_blocks), mlp_ratio=self.action_expert_mlp_ratio)
        self.partial_checkpoint = True
        self.gradient_checkpointing = False
        self.inference = InferenceSettings()
        self.reward = reward
        self.world_q_token = nn.Embedding(1, self.hidden_size) if world_q else None
        self.world_q_out = nn.Linear(self.hidden_size, 1, bias=False) if world_q else None
        if world_q:
            nn.init.normal_(self.world_q_token.weight, std=0.02)
        self.set_training_phase("world_policy")

    def world_action_tokens(self, action: Tensor) -> tuple[Tensor, Tensor]:
        """The clean action and its optional Q query use identical inputs in both forward paths."""
        batch, horizon, _ = action.shape
        tokens = self.action_in(action)
        ids = self._robot_ids(batch_size=batch, length=horizon, segment_id=4, device=action.device)
        if self.world_q_token is not None:
            query = self.world_q_token.weight.expand(batch, 1, -1)
            query_ids = self._robot_ids(batch_size=batch, length=1, segment_id=8, device=action.device)
            tokens = torch.cat((tokens, query), dim=1)
            ids = torch.cat((ids, query_ids), dim=1)
        return tokens, ids

    def world_q_readout(self, hidden: Tensor, seg: SequenceSegments) -> Tensor | None:
        return self.world_q_out(hidden[:, seg.world_q]).squeeze(1) if self.world_q_out is not None else None

    def configure_inference(self, settings: InferenceSettings) -> None:
        """Set the policy and world denoising grids."""
        self.inference = settings

    def reward_query(self, batch: int) -> Tensor:
        return self.reward_token.weight[None].expand(batch, 1, -1)

    def reward_readout(self, hidden: Tensor) -> Tensor:
        return self.reward_out(hidden).squeeze(1)

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False

    def set_training_phase(self, phase: str) -> tuple[str, ...]:
        """Stage2 trains shared features, V and world Q while freezing the actor's input and output layers."""
        if phase not in ("world_policy", "stage2_real_critic"):
            raise ValueError(f"Unsupported training phase: {phase}")
        self.requires_grad_(True)
        if phase == "stage2_real_critic":
            self.policy_expert.action_encoder.requires_grad_(False)
            self.policy_expert.action_head.requires_grad_(False)
        return tuple(name for name, parameter in self.named_parameters() if parameter.requires_grad)

    def _condition_vec(self, timestep: Tensor, guidance: Tensor | None) -> Tensor:
        vec = self.time_in(timestep_embedding(timestep, 256).to(self.time_in.in_layer.weight.dtype))
        if self.use_guidance_embed:
            if guidance is None:
                raise ValueError("guidance is required by this FLUX configuration")
            vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(vec.dtype))
        return vec

    @staticmethod
    def _robot_ids(*, batch_size, length, segment_id, device, dtype=torch.long):
        ids = torch.zeros(batch_size, length, 4, device=device, dtype=dtype)
        ids[..., 0] = segment_id
        if length > 1:
            ids[..., 1] = torch.arange(1, length + 1, device=device, dtype=dtype)
        return ids

    def _prepare_condition(self, context, state, context_mask, state_dim_mask=None):
        batch = context.shape[0]
        if state.ndim == 3 and state.shape[1] == 1:
            state = state[:, 0]
        if state.shape != (batch, self.state_dim):
            raise ValueError("Current state must have one vector per observation")
        state = state.to(context)
        if state_dim_mask is None:
            if self.state_dim == 46:
                raise ValueError("A mixed-arm layout requires state_dim_mask at training and inference")
            state_dim_mask = torch.ones_like(state, dtype=torch.bool)
        if state_dim_mask.shape != state.shape:
            raise ValueError("state_dim_mask must describe every state channel")
        tokens = self.proprio_encoder(state, state_dim_mask.to(device=context.device, dtype=torch.bool))
        context, mask, positions = pack_state_tokens(context, context_mask, tokens.to(context.dtype))
        ids = text_position_ids(batch, context.shape[1], context.device)
        return context, ids, mask, positions

    def forward(self, *, context: Tensor,
                current_latents: Tensor, current_ids: Tensor,
                noisy_future_latents: Tensor, future_ids: Tensor,
                state: Tensor, noisy_pred_action: Tensor, gt_action_cond: Tensor,
                noisy_future_state: Tensor,
                action_timestep: Tensor, wm_timestep: Tensor,
                context_mask: Tensor | None = None, guidance: Tensor | None = None,
                image_token_mask: Tensor | None = None,
                state_dim_mask: Tensor | None = None) -> WACOutput:
        batch, device = context.shape[0], context.device
        if context.ndim != 3 or context.shape[-1] != self.params.context_in_dim:
            raise ValueError("context must be [B,L,context_in_dim]")
        for name, ids, tokens in (("current_ids", current_ids, current_latents),
                                  ("future_ids", future_ids, noisy_future_latents)):
            if ids.shape != (*tokens.shape[:2], 4):
                raise ValueError(f"{name} must match its tokens and have four position coordinates")
        for name, value, count, width in (
            ("state", state, 1, self.state_dim),
            ("noisy_future_state", noisy_future_state, 1, self.state_dim),
            ("noisy_pred_action", noisy_pred_action, self.chunk_horizon, self.action_dim),
            ("gt_action_cond", gt_action_cond, self.world_horizon, self.action_dim)):
            if value.shape != (batch, count, width):
                raise ValueError(f"{name} must be [B,{count},{width}]")
        if wm_timestep.shape != (batch,) or action_timestep.shape != (batch,):
            raise ValueError("Expected one world and policy timestep per sample")
        if (current_latents.ndim != 3 or noisy_future_latents.ndim != 3
                or current_latents.shape[0] != batch or noisy_future_latents.shape[0] != batch
                or current_latents.shape[-1] != self.in_channels
                or noisy_future_latents.shape[-1] != self.in_channels):
            raise ValueError("image latent tokens must be [B,N,in_channels]")
        context, context_ids, context_mask, state_positions = self._prepare_condition(
            context, state, context_mask, state_dim_mask)
        seg = SequenceSegments.from_lengths(text=context.shape[1],
            ref_image=current_latents.shape[1], clean_action=self.world_horizon,
            future_state=self.future_state_tokens, future_image=noisy_future_latents.shape[1], world_q=self.world_q_token is not None)
        c_length = seg.condition.stop
        txt = self.txt_in(context)
        action_tokens, action_ids = self.world_action_tokens(gt_action_cond)
        img = torch.cat((self.img_in(current_latents),
            self.reward_query(batch),
            self.cont_token.weight[None].expand(batch, 1, -1),
            action_tokens, self.future_state_in(noisy_future_state),
            self.img_in(noisy_future_latents)), dim=1)
        image_ids = torch.cat((current_ids,
            self._robot_ids(batch_size=batch, length=1, segment_id=5, device=device),
            self._robot_ids(batch_size=batch, length=1, segment_id=6, device=device),
            action_ids,
            self._robot_ids(batch_size=batch, length=self.future_state_tokens, segment_id=7, device=device), future_ids), dim=1)
        pe_img, pe_txt = self.pe_embedder(image_ids), self.pe_embedder(context_ids)
        # Use the computation dtype, which may differ from FP32 master weights
        # inside Accelerate BF16 autocast. Boolean policy masks never cast.
        dtype = txt.dtype
        bias = build_attention_bias(seg, state_positions=state_positions, context_mask=context_mask,
                                    batch_size=batch, dtype=dtype, device=device, image_token_mask=image_token_mask)
        clean = self._condition_vec(torch.zeros_like(wm_timestep), guidance)
        world = self._condition_vec(wm_timestep, guidance)
        lengths = (current_latents.shape[1], 1, 1, action_tokens.shape[1], self.future_state_tokens, noisy_future_latents.shape[1])
        clean_double, world_double = self.double_stream_modulation_img(clean), self.double_stream_modulation_img(world)
        image_modulations = (clean_double,) * 4 + (world_double,) * 2
        double_img = _stitch_double(zip(lengths, image_modulations))
        double_txt = self.double_stream_modulation_txt(clean)
        clean_single, world_single = self.single_stream_modulation(clean)[0], self.single_stream_modulation(world)[0]
        single_mod = _stitch_triple(zip((context.shape[1], *lengths), (clean_single,) * 5 + (world_single,) * 2))

        expert = self.policy_expert
        policy, clean_vec, action_vec = expert.prepare(noisy_pred_action, action_timestep)
        policy_double, policy_single = expert.modulations(clean_vec, action_vec)
        policy_pe = self.pe_embedder(expert.position_ids(self._robot_ids, batch, device))
        valid_image = torch.ones(batch, current_latents.shape[1], dtype=torch.bool, device=device) if image_token_mask is None else image_token_mask.to(device=device,dtype=torch.bool)
        valid_c = torch.cat((context_mask, valid_image), dim=1)
        policy_mask = build_policy_attention_mask(valid_c, self.chunk_horizon)
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        # K/V are consumed in the same joint autograd graph. No no_grad cache
        # or detach here: expert imitation trains FLUX condition parameters.
        for index, block in enumerate(self.double_blocks):
            def joint(img_, txt_, policy_, block_=block, index_=index):
                q, k, v, rope, num_txt, mods = block_._prepare_qkv(
                    img_, txt_, pe_img, pe_txt, double_img, double_txt)
                q, k = apply_rope(q, k, rope)
                next_policy = expert.advance(expert.double_blocks[index_], policy_, policy_pe, policy_double,
                    _flatten_heads(k[:, :, :c_length]), _flatten_heads(v[:, :, :c_length]), policy_mask)
                attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
                attention = attention.transpose(1, 2).flatten(2)
                next_img, next_txt = block_._apply_residuals(img_, txt_, attention[:, num_txt:], attention[:, :num_txt], mods)
                return next_img, next_txt, next_policy
            img, txt, policy = (checkpoint(joint, img, txt, policy, use_reentrant=False)
                                if recompute else joint(img, txt, policy))
        hidden, pe = torch.cat((txt, img), dim=1), torch.cat((pe_txt, pe_img), dim=2)
        for index, block in enumerate(self.single_blocks):
            def joint(hidden_, policy_, block_=block, index_=index):
                q, k, v, mlp, gate = block_._qkv(hidden_, single_mod)
                q, k = apply_rope(q, k, pe)
                next_policy = expert.advance(expert.single_blocks[index_], policy_, policy_pe, policy_single,
                    _flatten_heads(k[:, :, :c_length]), _flatten_heads(v[:, :, :c_length]), policy_mask)
                attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0)
                attention = attention.transpose(1, 2).flatten(2)
                return block_._out(hidden_, attention, mlp, gate), next_policy
            hidden, policy = (checkpoint(joint, hidden, policy, use_reentrant=False)
                              if recompute and (not self.partial_checkpoint or index % 5 != 0) else joint(hidden, policy))
        action, value = expert.predict(policy, clean_vec, action_vec)
        return WACOutput(
            image=self.final_layer(hidden[:, seg.future_image], world), action=action,
            future_state=self.state_out(hidden[:, seg.future_state]),
            reward=self.reward_readout(hidden[:, seg.reward]),
            cont=self.cont_out(hidden[:, seg.cont]).squeeze(1),
            value=value, segments=seg, world_q=self.world_q_readout(hidden, seg))
