"""Cached-prefix inference: encode an observation once, then run the policy expert or the world heads.

The prefix C/R/U/G and optional world Q does not depend
on the noisy future tokens at any layer, so it is evaluated once per observation. The policy
expert reads the detached condition K/V; the future state/image tokens read C/G and their own
group. No trained parameter is duplicated.
"""
from dataclasses import dataclass, replace
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from flux2.model import apply_rope
from wac.model.attention_mask import SequenceSegments, build_attention_bias, build_policy_attention_mask
from wac.model.expert_blocks import _flatten_heads
from wac.model.padding import mask_value
from wac.model.position_ids import REF_IMAGE_TIME_ID, image_position_ids, text_position_ids


def reward_success(prediction: torch.Tensor, threshold: float) -> torch.Tensor:
    """Classify a linear reward prediction on the success-proximity scale."""
    return prediction.float() >= threshold


@dataclass
class Prefix:
    layers: tuple
    condition_length: int
    valid_condition: torch.Tensor
    segment: SequenceSegments
    reward: torch.Tensor
    cont: torch.Tensor
    world_q: torch.Tensor | None = None
    embodiment_id: torch.Tensor | None = None

    def select(self, start, stop, *, pad_to=None):
        def take(x):
            return batch_slice(x, start, stop, pad_to=pad_to)
        return replace(self, layers=tuple(tuple(take(x) for x in layer) for layer in self.layers),
                       valid_condition=take(self.valid_condition), reward=take(self.reward), cont=take(self.cont),
                       world_q=take(self.world_q), embodiment_id=take(self.embodiment_id))

    @staticmethod
    def concatenate(parts):
        first = parts[0]
        if any(p.segment != first.segment or p.condition_length != first.condition_length
               or len(p.layers) != len(first.layers) for p in parts):
            raise ValueError("Cannot concatenate different prefix layouts")
        return replace(first,
            layers=tuple(tuple(torch.cat([p.layers[i][j] for p in parts]) for j in range(2))
                         for i in range(len(first.layers))),
            valid_condition=torch.cat([p.valid_condition for p in parts]),
            reward=torch.cat([p.reward for p in parts]), cont=torch.cat([p.cont for p in parts]),
            embodiment_id=torch.cat([p.embodiment_id for p in parts]) if first.embodiment_id is not None else None,
            world_q=torch.cat([p.world_q for p in parts]) if first.world_q is not None else None)


def batch_slice(value, start, stop, *, pad_to=None):
    """Repeat the final row only for computation; callers discard padded outputs."""
    if value is None:
        return None
    out = value[start:stop]
    if pad_to is not None and len(out) < pad_to:
        if len(out) == 0:
            raise ValueError("Cannot pad an empty inference batch")
        out = torch.cat((out, out[-1:].expand(pad_to - len(out), *out.shape[1:])))
    return out


def image_geometry(batch, layout=None):
    """Use the loaded model's training geometry; older dimension-only exports use their native grid."""
    tokens = batch["current_latents"].shape[1]
    if layout is not None:
        height, width, bands = layout
        # DexJoCo also serves two stacked 16x16 views with the same per-view positions.
        if (height, width, bands) == (48, 16, 3) and tokens == 512:
            height, bands = 32, 2
        if tokens != height * width:
            raise ValueError(f"Expected {height}x{width} image tokens, got {tokens}")
        return dict(grid_height=height, grid_width=width, view_count=bands)
    if tokens == 480 and batch["state"].shape[-1] == 80:
        raise ValueError("Unified compact inference requires the checkpoint image layout")
    if tokens == 480:
        return dict(grid_height=24, grid_width=20, view_count=1)
    if tokens == 288:
        # RoboTwin uses a single spatial mosaic of its views.
        return dict(grid_height=18, grid_width=16, view_count=1)
    if tokens not in (512, 768):
        raise ValueError("Unadmitted camera layout")
    return dict(grid_height=tokens // 16, grid_width=16, view_count=tokens // 256)


def encode_observation(model, batch, action=None, *, reward_window=None):
    """Prefix of a batch of observations (``context``, ``current_latents``, ``state`` and masks).

    ``action`` is the clean action chunk the world queries are conditioned on (zeros when only
    the policy expert, reward or continuation is read). ``reward_window`` is the interval length
    of a chunk-reward readout; it defaults to the batch's ``reward_window`` entry and is ignored
    by frame-reward models.
    """
    n = len(batch['state'])
    device = batch['state'].device
    if reward_window is None:
        reward_window = batch.get('reward_window')
    if not model.reward.chunked:
        reward_window = None
    ids = image_position_ids(n, **image_geometry(batch, model.image_layout),
                             time_coord=torch.full((n,), REF_IMAGE_TIME_ID, device=device, dtype=torch.long),
                             device=device)
    if action is None:
        action = torch.zeros(n, model.world_horizon, model.action_dim, device=device, dtype=batch['state'].dtype)
    action = mask_value(action, batch, "action")
    return encode_prefix(model, context=batch['context'], context_mask=batch['context_mask'],
                         current_latents=batch['current_latents'], current_ids=ids,
                         state=batch['state'].unsqueeze(1), clean_action=action,
                         image_token_mask=batch.get('image_token_mask'), reward_window=reward_window,
                         embodiment_id=batch.get('embodiment_id'), state_dim_mask=batch.get('state_dim_mask'))


@torch.no_grad()
def encode_prefix(model, *, context, context_mask, current_latents, current_ids, state, clean_action, image_token_mask=None,
                  reward_window=None, embodiment_id=None, state_dim_mask=None):
    size = model.inference.forward_microbatch
    values = dict(context=context, context_mask=context_mask, current_latents=current_latents,
                  current_ids=current_ids, state=state, clean_action=clean_action, image_token_mask=image_token_mask,
                  reward_window=reward_window, embodiment_id=embodiment_id, state_dim_mask=state_dim_mask)
    if size is None:
        return _encode_prefix(model, **values)
    if len(context) == 0:
        raise ValueError("Empty prefix batch")
    parts = []
    for start in range(0, len(context), size):
        stop = min(start + size, len(context))
        part = _encode_prefix(model, **{k: batch_slice(v, start, stop, pad_to=size) for k,v in values.items()})
        parts.append(part.select(0, stop - start))
    return parts[0] if len(parts) == 1 else Prefix.concatenate(parts)


@torch.no_grad()
def _encode_prefix(model, *, context, context_mask, current_latents, current_ids, state, clean_action, image_token_mask=None,
                  reward_window=None, embodiment_id=None, state_dim_mask=None):
    if clean_action.shape != (len(state),model.world_horizon,model.action_dim):
        raise ValueError('World prefix requires exactly the trained clean action horizon')
    n, device = context.shape[0], context.device
    context, ids, valid, spos = model._prepare_condition(context, None, state, context_mask, embodiment_id, state_dim_mask)
    seg = SequenceSegments.from_lengths(text=context.shape[1], ref_image=current_latents.shape[1],
        clean_action=model.world_horizon, future_state=model.future_state_tokens, future_image=current_latents.shape[1],
        world_q=model.world_q_token is not None)
    end = seg.future_state.start
    txt = model.txt_in(context)
    action_tokens, action_ids = model.world_action_tokens(clean_action, embodiment_id)
    img = torch.cat((model.img_in(current_latents), model.reward_query(n, reward_window),
                     model.cont_token.weight[None].expand(n,1,-1), action_tokens), 1)
    rid = lambda length, sid: model._robot_ids(batch_size=n, length=length, segment_id=sid, device=device)
    image_ids = torch.cat((current_ids, rid(1,5), rid(1,6), action_ids),1)
    pe_img, pe_txt = model.pe_embedder(image_ids), model.pe_embedder(ids)
    bias = build_attention_bias(seg, state_positions=spos, context_mask=valid,
        batch_size=n, dtype=txt.dtype, device=device, image_token_mask=image_token_mask)[:, :, :end, :end]
    vec = model._condition_vec(torch.zeros(n, device=device), None)
    di, dt = model.double_stream_modulation_img(vec), model.double_stream_modulation_txt(vec)
    sm = model.single_stream_modulation(vec)[0]
    layers = []
    for block in model.double_blocks:
        q,k,v,rope,nt,mods = block._prepare_qkv(img,txt,pe_img,pe_txt,di,dt)
        q,k = apply_rope(q,k,rope)
        layers.append((k.detach(),v.detach()))
        attn = F.scaled_dot_product_attention(q,k,v,attn_mask=bias).transpose(1,2).flatten(2)
        img,txt = block._apply_residuals(img,txt,attn[:,nt:],attn[:,:nt],mods)
    hidden,pe = torch.cat((txt,img),1), torch.cat((pe_txt,pe_img),2)
    for block in model.single_blocks:
        q,k,v,mlp,gate = block._qkv(hidden,sm)
        q,k = apply_rope(q,k,pe)
        layers.append((k.detach(),v.detach()))
        attn=F.scaled_dot_product_attention(q,k,v,attn_mask=bias).transpose(1,2).flatten(2)
        hidden=block._out(hidden,attn,mlp,gate)
    im=torch.ones(n,current_latents.shape[1],device=device,dtype=torch.bool) if image_token_mask is None else image_token_mask.to(device=device,dtype=torch.bool)
    valid_c=torch.cat((valid,im),1)
    return Prefix(tuple(layers),seg.condition.stop,valid_c,seg,
                  model.reward_readout(hidden[:,seg.reward], reward_window),
                  model.cont_out(hidden[:,seg.cont]).squeeze(1), model.world_q_readout(hidden, seg), embodiment_id)


def policy_forward(model, *, cache, noisy_action, timestep, clean_action=None):
    if not model.policy_expert.with_q:
        clean_action = None
    # DeepSpeed's BF16 engine disables an outer autocast context, while rollouts call this
    # function directly. Owning the autocast context here makes both paths compute identically,
    # including calls made through a cached prefix.
    bf16_cuda = noisy_action.is_cuda and model.policy_expert.action_encoder.weight.dtype == torch.bfloat16
    context = torch.autocast("cuda", dtype=torch.bfloat16) if bf16_cuda else nullcontext()
    with context:
        size = model.inference.forward_microbatch
        if size is None:
            return _policy_forward(model, cache=cache, noisy_action=noisy_action,
                                   clean_action=clean_action, timestep=timestep)
        if len(noisy_action) == 0:
            raise ValueError("Empty policy batch")
        parts = []
        for start in range(0, len(noisy_action), size):
            stop = min(start + size, len(noisy_action))
            out = _policy_forward(model, cache=cache.select(start, stop, pad_to=size),
                noisy_action=batch_slice(noisy_action, start, stop, pad_to=size),
                clean_action=batch_slice(clean_action, start, stop, pad_to=size),
                timestep=batch_slice(timestep, start, stop, pad_to=size))
            parts.append(tuple(x[:stop-start] if x is not None else None for x in out))
        return tuple(torch.cat(group) if group[0] is not None else None for group in zip(*parts))


def _policy_forward(model, *, cache, noisy_action, clean_action, timestep):
    expert=model.policy_expert
    tokens,cv,av=expert.prepare(noisy_action,clean_action,timestep,cache.embodiment_id)
    dm,sm=expert.modulations(cv,av)
    n,device=len(tokens),tokens.device
    pe=model.pe_embedder(expert.position_ids(model._robot_ids, n, device))
    mask=build_policy_attention_mask(cache.valid_condition, model.chunk_horizon, with_q=expert.with_q)
    for i,block in enumerate(list(expert.double_blocks)+list(expert.single_blocks)):
        k,v=cache.layers[i]
        # Explicit detach also protects callers supplying non-frozen caches.
        k,v=(_flatten_heads(x[:,:,:cache.condition_length].detach()) for x in (k,v))
        mod=dm if i<len(expert.double_blocks) else sm
        def step(x, block_=block, k_=k, v_=v, mod_=mod):
            return expert.advance(block_,x,pe,mod_,k_,v_,mask)
        tokens=checkpoint(step,tokens,use_reentrant=False) if model.gradient_checkpointing and torch.is_grad_enabled() else step(tokens)
    return expert.predict(tokens,cv,av)


@torch.no_grad()
def world_velocity(model, *, cache, noisy_state, noisy_image, future_ids, timestep):
    n,device=len(noisy_image),noisy_image.device
    seg=cache.segment
    prefix=seg.future_state.start
    ns=seg.future_state.stop - prefix
    img=torch.cat((model.future_state_in(noisy_state),model.img_in(noisy_image)),1)
    txt=img.new_empty(n,0,model.hidden_size)
    ids=torch.cat((model._robot_ids(batch_size=n,length=ns,segment_id=7,device=device),future_ids),1)
    pi=model.pe_embedder(ids)
    pt=model.pe_embedder(text_position_ids(n,0,device))
    vec=model._condition_vec(timestep,None)
    di,dt=model.double_stream_modulation_img(vec),model.double_stream_modulation_txt(vec)
    sm=model.single_stream_modulation(vec)[0]
    length=img.shape[1]
    mask=torch.zeros(n,1,length,prefix+length,device=device,dtype=torch.bool)
    mask[:,:,:,:cache.condition_length]=cache.valid_condition[:,None,None,:]
    mask[:,:,:,seg.clean_action]=True
    mask[:,:,:ns,seg.future_state]=True
    mask[:,:,ns:,seg.future_image]=cache.valid_condition[:,None,None,-noisy_image.shape[1]:]
    for i,block in enumerate(model.double_blocks):
        q,k,v,rope,nt,mods=block._prepare_qkv(img,txt,pi,pt,di,dt)
        q,k=apply_rope(q,k,rope)
        ck,cv=cache.layers[i]
        attn=F.scaled_dot_product_attention(q,torch.cat((ck,k),2),torch.cat((cv,v),2),attn_mask=mask)
        attn=attn.transpose(1,2).flatten(2)
        img,txt=block._apply_residuals(img,txt,attn,attn[:,:0],mods)
    hidden=img
    for j,block in enumerate(model.single_blocks):
        q,k,v,mlp,gate=block._qkv(hidden,sm)
        q,k=apply_rope(q,k,pi)
        ck,cv=cache.layers[len(model.double_blocks)+j]
        attn=F.scaled_dot_product_attention(q,torch.cat((ck,k),2),torch.cat((cv,v),2),attn_mask=mask)
        hidden=block._out(hidden,attn.transpose(1,2).flatten(2),mlp,gate)
    return model.state_out(hidden[:,:ns]),model.final_layer(hidden[:,ns:],vec)
