"""Regression coverage for separate actor/world statistics and external policy dispatch."""
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from wac.dataloader.base import FeatureNormalizer
from wac.inference.interface import build_policy
from wac.inference.policy import Policy
from data_fixtures import DEXJOCO_TASKS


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


def test_dexjoco_flipped_camera_matches_recorded_pixels():
    from wac.dataloader.images import build_dexjoco_vae_input

    image = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    live = dict(primary=image[::-1], wrist=image[:, ::-1])
    recorded = {name: view.copy() for name, view in live.items()}
    assert torch.equal(build_dexjoco_vae_input(live), build_dexjoco_vae_input(recorded))


@pytest.mark.parametrize("task", DEXJOCO_TASKS)
@pytest.mark.parametrize("randomized", [False, True])
def test_dexjoco_native_camera_keys(task, randomized, monkeypatch):
    # The native adapter flattens the image mapping without renaming its cameras.
    dual = task.startswith("bimanual_")
    primary = "random_camera" if randomized else ("ego" if dual else "front")
    views = {primary: 0, "wrist_right": 1, "wrist_left": 2} if dual else {primary: 0, "wrist": 1}
    if not dual and task != "water_plant":
        views.update(ego_left=3, ego_right=4)
    policy = Policy.__new__(Policy)
    policy.vae = None
    policy.profile, policy.language, policy.instruction = "dexjoco_mixed8", {}, "test"

    class CamerasRead(Exception):
        pass

    def check(views, *, keys):
        expected = [0, 1, 2] if dual else [4 if task == "click_mouse" else 0, 1]
        assert [views[k] for k in keys] == expected
        raise CamerasRead

    monkeypatch.setattr("wac.model.encoders.build_dexjoco_vae_input", check)
    with pytest.raises(CamerasRead):
        policy.predict(task, "test", None, views)


@pytest.mark.parametrize("profile,state_dim,action_dim", [("robotwin50", 14, 14), ("dexjoco_mixed8", 46, 44)])
def test_checkpoint_scaling_preserves_selected_native_action(tmp_path, profile, state_dim, action_dim, monkeypatch):
    from wac.inference import planning
    from wac.inference.policy import checkpoint
    from wac.checkpoint import atomic_json

    def save(name, stage, offset):
        directory = tmp_path / name
        from dataclasses import asdict
        from data_fixtures import ROOT
        from wac.config.adaptation import dump_config, load_config
        from wac.model.model import reward_spec
        filename = "robotwin.json" if profile == "robotwin50" else "dexjoco.json"
        config = load_config(ROOT / "configs/stage2" / filename)
        run = dump_config(config)
        atomic_json(directory / "metadata.json", dict(stage=stage, step=42, test_only=False,
                    config=run["base"] if stage == "pretrain" else run,
                    reward=asdict(reward_spec(config.base.objectives))))
        moments = {}
        for key, size in (("observation.state", state_dim), ("action", action_dim)):
            moments[key] = {"mean": [offset] * size, "std": [2.] * size}
        atomic_json(directory / "normalization_stats.json",
                    {"default": {"method": "zscore", "stats": moments, "epsilon": 1e-8, "clip": 5.}})
        record, stats = checkpoint(directory, profile)
        return record.config["data"], FeatureNormalizer.from_payload(stats)

    policy = Policy.__new__(Policy)
    policy.data, policy.norm = save("actor", "pretrain", 10.)
    _, policy.world_norm = save("world", "adaptation", 8.)
    policy.profile, policy.device = profile, torch.device("cpu")
    policy.actor, policy.world = SimpleNamespace(action_dim=action_dim), None
    policy.execute, policy.candidates = policy.data["execution_horizon"], 2
    policy.vae, policy.instruction, policy.language = None, "test", {}
    policy.reset(0)
    task = "hanging_mug" if profile == "robotwin50" else "bimanual_hanoi"
    raw = np.full(state_dim, 12., dtype=np.float32)
    monkeypatch.setattr("wac.inference.policy.encode_views", lambda *_: torch.zeros(1, 4, 4))
    monkeypatch.setattr(planning, "encode_observation", lambda *_: None)
    samples = torch.stack([torch.full((30, action_dim), n) for n in (1., 2.)])

    def sample(model, batch, *_):
        assert (batch["state"] == 1).all()
        return samples

    monkeypatch.setattr(planning, "sample_actions", sample)

    def scores(model, batch, prefix, candidates, generator):
        assert (batch["state"] == 2).all()
        assert (candidates[0, :16] == 2).all() and (candidates[1, :16] == 3).all()
        return torch.tensor([0., 1.])

    monkeypatch.setattr(planning, "score_endpoints", scores)
    samples[:, 16:] = 0
    for mode, expected in (("direct", 0), ("wm-planning", 1)):
        policy.mode = mode
        action, selected, _ = policy.predict(task, "test", raw, {})
        assert selected == expected
        assert action.shape == (16, action_dim)
        assert (action == (12 if expected == 0 else 14)).all()
