"""Exercise both decision rules with small real WAC models and native action/state widths."""
import pytest
import torch
from flux2.model import Flux2Params

from wac.inference.planning import choose, score_endpoints, sample_actions
from wac.model.flow import FlowConfig
from wac.model.inference import encode_observation
from wac.model.model import WACModel, InferenceSettings


@pytest.mark.parametrize("action_dim,state_dim,single_arm", [(14, 14, False), (44, 46, True), (44, 46, False)])
@torch.inference_mode()
def test_direct_and_planning(action_dim, state_dim, single_arm):
    torch.manual_seed(42)
    params = Flux2Params(in_channels=4, context_in_dim=6, hidden_size=32, num_heads=2, depth=1,
                         depth_single_blocks=1, axes_dim=[4] * 4, mlp_ratio=2, use_guidance_embed=False)
    def build():
        model = WACModel(params, action_dim=action_dim, state_dim=state_dim, expert_hidden_dim=16,
                         image_layout=(2, 2, 1), chunk_horizon=30, world_horizon=16,
                         state_tokens=2, future_state_tokens=2, world_q=True)
        model.configure_inference(InferenceSettings(flow=FlowConfig(num_inference_steps=2, infer_shift=1.),
                                                    world_flow=FlowConfig(num_inference_steps=3, infer_shift=2.)))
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
    proposals = torch.cat([sample_actions(actor, batch, prefix, g, None, 1) for g in [rng(20)] + [plan_rng] * 3])
    world_prefix = encode_observation(world, batch)
    reference = torch.cat([score_endpoints(world, batch, world_prefix, proposal[None], plan_rng.clone_state())
                           for proposal in proposals])
    assert proposals.shape == (4, 30, action_dim)
    original = score_endpoints(world, batch, world_prefix, proposals, plan_rng.clone_state())
    changed = proposals.clone()
    changed[:, 16:] += 100
    rescored = score_endpoints(world, batch, world_prefix, changed, plan_rng.clone_state())
    torch.testing.assert_close(rescored, original, rtol=0, atol=0)
    torch.testing.assert_close(direct, proposals[0])
    torch.testing.assert_close(scores, reference)
    assert index == reference.argmax().item()
    torch.testing.assert_close(chosen, proposals[index])
    assert torch.isfinite(chosen).all()
    if single_arm:
        assert chosen[:, 22:].count_nonzero() == 0


def test_planning_ranks_raw_endpoint_values(monkeypatch):
    """Clipping V to training bounds before argmax would tie the first two candidates."""
    from types import SimpleNamespace
    from wac.inference import planning
    monkeypatch.setattr(planning, "encode_observation", lambda *_: None)
    proposals = torch.arange(4.)[:, None, None].expand(4, 30, 14)
    monkeypatch.setattr(planning, "sample_actions", lambda *_: proposals)
    values = torch.tensor([.01, .03, -.1, -.2])
    monkeypatch.setattr(planning, "score_endpoints", lambda *_: values)
    world = SimpleNamespace()
    batch = dict(state=torch.zeros(1, 14), current_latents=torch.zeros(1, 4, 4))
    action, index, scores = planning.choose(None, world, batch, mode="wm-planning", candidates=4,
                                            actor_rng=None, planning_rng=torch.Generator().manual_seed(23))
    assert torch.equal(scores, values)
    assert index == 1 and action.eq(1).all()


@torch.no_grad()
def test_cached_inference_matches_joint_training_forward():
    from tiny_model import paired_fixture
    from test_stage2 import PairedObjectiveTests
    from wac.model.inference import condition_actions, encode_observation, policy_forward, world_velocity

    model, batch = paired_fixture()
    model.disable_gradient_checkpointing()
    model.eval()
    model.image_layout = (2, 2, 1)
    record = {}

    def capture(module, args, kwargs, output):
        record.update(inputs=kwargs, outputs=output)

    with model.register_forward_hook(capture, with_kwargs=True):
        PairedObjectiveTests().step(batch, model)
    x, y = record["inputs"], record["outputs"]
    assert x["noisy_pred_action"].shape == (2, 30, 14)
    torch.testing.assert_close(x["gt_action_cond"], batch["action"][:, :16])
    obs = encode_observation(model, batch)
    actor, value = policy_forward(model, cache=obs, noisy_action=x["noisy_pred_action"], timestep=x["action_timestep"])
    cache = condition_actions(model, obs, x["gt_action_cond"])
    state, image = world_velocity(model, cache=cache, noisy_state=x["noisy_future_state"],
                                  noisy_image=x["noisy_future_latents"], future_ids=x["future_ids"],
                                  timestep=x["wm_timestep"])
    for actual, expected in ((actor, y.action), (value, y.value), (state, y.future_state), (image, y.image),
                             (cache.world_q, y.world_q), (obs.reward, y.reward), (obs.cont, y.cont)):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-5)
