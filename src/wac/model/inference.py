"""Run the FLUX observation prefix once, then append actions or denoise future tokens."""

from dataclasses import dataclass, replace

import torch
from flux2.model import apply_rope
from torch.nn import functional as F

from wac.model.expert import _flatten_heads
from wac.model.layout import (
    REF_IMAGE_TIME_ID,
    SequenceSegments,
    build_attention_bias,
    build_policy_attention_mask,
    image_position_ids,
    text_position_ids,
)


@dataclass
class Prefix:
    layers: tuple
    valid_condition: torch.Tensor
    segment: SequenceSegments
    reward: torch.Tensor
    cont: torch.Tensor
    world_q: torch.Tensor | None = None

    def expand(self, count):
        """Share a single observation across proposals without copying its K/V."""
        def tile(x):
            return x.expand(count, *x.shape[1:])

        return replace(self, layers=tuple((tile(k), tile(v)) for k, v in self.layers),
                       valid_condition=tile(self.valid_condition), reward=tile(self.reward),
                       cont=tile(self.cont), world_q=None if self.world_q is None else tile(self.world_q))


def image_geometry(batch, layout):
    height, width, views = layout
    if batch["current_latents"].shape[1] != height * width:
        raise ValueError("Image token count differs from the configured grid")
    return dict(grid_height=height, grid_width=width, view_count=views)


def _blocks(model, image, ids, time, mask, *, text=None, text_ids=None, prefix=None, save_kv=False):
    """New queries attend to the cached prefix and the new tokens, using the training visibility rules."""
    n = len(image)
    if text is None:
        text = image.new_empty(n, 0, model.hidden_size)
        text_ids = text_position_ids(n, 0, image.device)
    pi, pt = model.pe_embedder(ids), model.pe_embedder(text_ids)
    vec = model._condition_vec(time, None)
    di, dt = model.double_stream_modulation_img(vec), model.double_stream_modulation_txt(vec)
    single = model.single_stream_modulation(vec)[0]
    saved = []

    def attend(index, q, k, v, rope):
        q, k = apply_rope(q, k, rope)
        if prefix is not None:
            ck, cv = prefix.layers[index]
            k, v = torch.cat((ck, k), 2), torch.cat((cv, v), 2)
        if save_kv:
            saved.append((k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).flatten(2)

    for i, block in enumerate(model.double_blocks):
        q, k, v, rope, nt, mods = block._prepare_qkv(image, text, pi, pt, di, dt)
        attn = attend(i, q, k, v, rope)
        image, text = block._apply_residuals(image, text, attn[:, nt:], attn[:, :nt], mods)
    hidden = torch.cat((text, image), 1)
    rope = torch.cat((pt, pi), 2)
    for i, block in enumerate(model.single_blocks, len(model.double_blocks)):
        q, k, v, mlp, gate = block._qkv(hidden, single)
        hidden = block._out(hidden, attend(i, q, k, v, rope), mlp, gate)
    return hidden, tuple(saved), vec


def encode_observation(model, batch):
    """Text, both state tokens, current RGB, reward and continuation are independent of the action."""
    state, latents = batch["state"], batch["current_latents"]
    n, device = len(state), state.device
    context, text_ids, valid, positions = model._prepare_condition(
        batch["context"], state, batch["context_mask"], batch.get("state_dim_mask"))
    seg = SequenceSegments.from_lengths(
        text=context.shape[1], ref_image=latents.shape[1], clean_action=model.world_horizon,
        future_state=model.future_state_tokens, future_image=latents.shape[1], world_q=model.world_q_token is not None)
    current = image_position_ids(n, **image_geometry(batch, model.image_layout),
                                 time_coord=torch.full((n,), REF_IMAGE_TIME_ID, device=device), device=device)
    extra = [model._robot_ids(batch_size=n, length=1, segment_id=s, device=device) for s in (5, 6)]
    image = torch.cat((model.img_in(latents), model.reward_query(n), model.cont_token.weight[None].expand(n, 1, -1)), 1)
    image_mask = batch.get("image_token_mask")
    if image_mask is None:
        image_mask = torch.ones(latents.shape[:2], dtype=torch.bool, device=device)
    mask = build_attention_bias(seg, state_positions=positions, context_mask=valid, batch_size=n,
                                dtype=image.dtype, device=device, image_token_mask=image_mask, prefix_only=True)
    hidden, layers, _ = _blocks(model, image, torch.cat([current, *extra], 1), torch.zeros(n, device=device),
                                 mask, text=model.txt_in(context), text_ids=text_ids, save_kv=True)
    return Prefix(layers, torch.cat((valid, image_mask), 1), seg,
                  model.reward_readout(hidden[:, seg.reward]), model.cont_out(hidden[:, seg.cont]).squeeze(1))


def condition_actions(model, prefix, actions):
    """Append the clean-action group and optional Q query. Only Q can read the Q token."""
    n, seg = len(actions), prefix.segment
    image, ids = model.world_action_tokens(actions)
    mask = torch.zeros(n, 1, image.shape[1], seg.future_state.start, device=image.device, dtype=torch.bool)
    mask[..., seg.condition] = prefix.valid_condition[:, None, None, :]
    mask[..., seg.clean_action] = True
    mask[:, :, model.world_horizon:, seg.world_q] = True
    hidden, layers, _ = _blocks(model, image, ids, torch.zeros(n, device=image.device),
                                mask, prefix=prefix, save_kv=True)
    q = model.world_q_out(hidden[:, -1]) if model.world_q_token is not None else None
    return replace(prefix, layers=layers, world_q=q)


def policy_forward(model, *, cache, noisy_action, timestep):
    expert = model.policy_expert
    tokens, cv, av = expert.prepare(noisy_action, timestep)
    double, single = expert.modulations(cv, av)
    pe = model.pe_embedder(expert.position_ids(model._robot_ids, len(tokens), tokens.device))
    mask = build_policy_attention_mask(cache.valid_condition, model.chunk_horizon)
    blocks = [*expert.double_blocks, *expert.single_blocks]
    for i, (block, layer) in enumerate(zip(blocks, cache.layers, strict=True)):
        k, v = (_flatten_heads(x[:, :, cache.segment.condition]) for x in layer)
        mod = double if i < len(expert.double_blocks) else single
        tokens = expert.advance(block, tokens, pe, mod, k, v, mask)
    return expert.predict(tokens, cv, av)


def world_velocity(model, *, cache, noisy_state, noisy_image, future_ids, timestep):
    seg = cache.segment
    n, device = len(noisy_image), noisy_image.device
    ns = model.future_state_tokens
    image = torch.cat((model.future_state_in(noisy_state), model.img_in(noisy_image)), 1)
    state_ids = model._robot_ids(batch_size=n, length=ns, segment_id=7, device=device)
    mask = torch.zeros(n, 1, image.shape[1], seg.total_length, device=device, dtype=torch.bool)
    mask[..., seg.condition] = cache.valid_condition[:, None, None, :]
    mask[..., seg.clean_action] = True
    mask[:, :, :ns, seg.future_state] = True
    mask[:, :, ns:, seg.future_image] = cache.valid_condition[:, None, None, seg.current_image]
    hidden, _, vec = _blocks(model, image, torch.cat((state_ids, future_ids), 1), timestep, mask, prefix=cache)
    return model.state_out(hidden[:, :ns]), model.final_layer(hidden[:, ns:], vec)
