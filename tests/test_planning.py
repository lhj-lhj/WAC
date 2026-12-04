"""Exercise both decision rules with small real WAC models and native action/state widths."""
import pytest
import torch
from flux2.model import Flux2Params

from wac.inference.planning import choose, score_endpoints, sample_action
from wac.model.flow import FlowConfig
from wac.model.inference import encode_observation
from wac.model.model import WACModel
from wac.model.runtime import InferenceSettings


@pytest.mark.parametrize("action_dim,state_dim,single_arm", [(14, 14, False), (44, 46, True), (44, 46, False)])
@torch.inference_mode()
def test_direct_and_planning(action_dim, state_dim, single_arm):
    torch.manual_seed(42)
    params = Flux2Params(in_channels=4, context_in_dim=6, hidden_size=32, num_heads=2, depth=1,
                         depth_single_blocks=1, axes_dim=[4] * 4, mlp_ratio=2, use_guidance_embed=False)
    def build():
        model = WACModel(params, action_dim=action_dim, state_dim=state_dim, expert_hidden_dim=16,
                         image_layout=(2, 2, 1), chunk_horizon=16, world_horizon=16,
                         state_tokens=2, future_state_tokens=2)
        model.configure_inference(InferenceSettings(flow=FlowConfig(num_inference_steps=2, infer_shift=1.)))
        return model.eval()
    actor, world = build(), build()
    batch = dict(context=torch.randn(1, 3, 6), context_mask=torch.tensor([[True, True, False]]),
                 current_latents=torch.randn(1, 4, 4), state=torch.randn(1, state_dim))
    if action_dim == 44 and not single_arm:
        batch.update(state_dim_mask=torch.ones(1, 46, dtype=torch.bool),
                     action_dim_mask=torch.ones(1, 44, dtype=torch.bool))
    if single_arm:
        batch.update(action_dim_mask=(torch.arange(44) < 22)[None], state_dim_mask=(torch.arange(46) < 23)[None],
                     image_token_mask=torch.tensor([[True, True, False, False]]))
    def rng(seed):
        return torch.Generator().manual_seed(seed)
    direct, index, scores = choose(actor, world, batch, mode="direct", candidates=4,
                                  actor_rng=rng(20), planning_rng=rng(30))
    assert index == 0 and scores is None
    chosen, index, scores = choose(actor, world, batch, mode="wm-planning", candidates=4,
                                   actor_rng=rng(20), planning_rng=rng(30))
    prefix = encode_observation(actor, batch)
    plan_rng = rng(30)
    proposals = torch.cat([sample_action(actor, batch, prefix, g) for g in [rng(20)] + [plan_rng] * 3])
    reference = score_endpoints(world, batch, proposals, plan_rng)
    torch.testing.assert_close(direct, proposals[0])
    torch.testing.assert_close(scores, reference)
    assert index == reference.argmax().item()
    torch.testing.assert_close(chosen, proposals[index])
    assert torch.isfinite(chosen).all()
    if single_arm:
        assert chosen[:, 22:].count_nonzero() == 0
