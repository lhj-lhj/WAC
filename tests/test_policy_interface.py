"""Regression coverage for separate actor/world statistics and external policy dispatch."""
import sys
from types import ModuleType

import numpy as np
import pytest
import torch

from wac.dataloader.base import FeatureNormalizer
from wac.inference.interface import build_policy
from wac.inference.planning import choose
from wac.inference.policy import Policy


def test_external_policy_factory(monkeypatch):
    class External:
        def reset(self, seed):
            self.seed = seed

        def predict(self, task, instruction, state, views):
            return state[None], 0, None

    package = ModuleType("example_policy")
    package.make = lambda *, profile, device: External()
    monkeypatch.setitem(sys.modules, package.__name__, package)
    policy = build_policy("robotwin50", mode="example_policy:make", device="cpu")
    policy.reset(3)
    actions, index, scores = policy.predict("hanging_mug", "Hang the mug", np.zeros(14), {})
    assert policy.seed == 3 and actions.shape == (1, 14) and index == 0 and scores is None
    with pytest.raises(ValueError, match="module:factory"):
        build_policy("robotwin50", mode="missing_factory")


def test_camera_layouts_match_benchmark_conventions():
    from wac.dataloader.images import VIEW_KEYS, build_dexjoco_vae_input, build_g3_vae_input

    def frame(rgb):
        return np.full((24, 32, 3), rgb, dtype=np.uint8)

    # Distinct primary colors make swaps detectable even when shapes agree.
    head, left, right = [frame(rgb) for rgb in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
    mosaic = build_g3_vae_input(dict(zip(VIEW_KEYS, (head, left, right))))
    assert mosaic.shape == (1, 3, 288, 256)
    assert [mosaic[0, :, y, x].argmax().item() for y, x in ((96, 128), (240, 64), (240, 192))] == [0, 1, 2]
    views = dict(primary=head, wrist=right, wrist_left=left)
    separate = build_dexjoco_vae_input(views, keys=tuple(views))
    assert separate.shape == (1, 3, 3, 256, 256)
    assert separate[0, :, :, 128, 128].argmax(dim=1).tolist() == [0, 2, 1]


@pytest.mark.parametrize("profile,state_dim,action_dim", [("robotwin50", 14, 14), ("dexjoco_mixed8", 46, 44)])
def test_checkpoint_scaling_preserves_selected_native_action(tmp_path, profile, state_dim, action_dim, monkeypatch):
    from wac.inference import planning
    from wac.inference.policy import checkpoint
    from wac.train.utils.checkpointing import atomic_json

    def save(name, stage, offset):
        directory = tmp_path / name
        base = {"data": {"dataset_profile": profile}}
        atomic_json(directory / "metadata.json", dict(stage=stage, step=42, test_only=False,
                    config=base if stage == "pretrain" else {"base": base}, policy_with_q=False,
                    reward={"mode": "bce"}))
        moments = {}
        for key, size in (("observation.state", state_dim), ("action", action_dim)):
            moments[key] = {"mean": [offset] * size, "std": [2.] * size}
        atomic_json(directory / "normalization_stats.json",
                    {"default": {"method": "zscore", "stats": moments, "epsilon": 1e-8, "clip": 5.}})
        _, stats = checkpoint(directory, profile)
        return FeatureNormalizer.from_payload(stats)

    policy = Policy.__new__(Policy)
    policy.norm = save("actor", "pretrain", 10.)
    policy.world_norm = save("world", "adaptation", 8.)
    raw = np.full(state_dim, 12., dtype=np.float32)
    observation = {"state": torch.from_numpy(policy.norm.normalize_state(raw))[None]}
    world_state = torch.from_numpy(policy.world_norm.normalize_state(raw))[None]
    assert (observation["state"] == 1).all()
    monkeypatch.setattr(planning, "encode_observation", lambda *_: None)
    samples = iter(torch.full((1, 16, action_dim), n) for n in (1., 2.))
    monkeypatch.setattr(planning, "sample_action", lambda *_: next(samples))

    def scores(model, batch, candidates, generator):
        assert (batch["state"] == 2).all()
        assert (candidates[0] == 2).all() and (candidates[1] == 3).all()
        return torch.tensor([0., 1.])

    monkeypatch.setattr(planning, "score_endpoints", scores)
    action, selected, _ = choose(None, None, observation, mode="wm-planning", candidates=2, actor_rng=None,
                                 planning_rng=None, world_state=world_state, world_actions=policy._world_actions)
    assert selected == 1
    assert (policy.norm.denormalize_action(action) == 14).all()
