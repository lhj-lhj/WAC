"""Run the real worker protocol with small CPU-only scene and policy stand-ins."""
import json

import numpy as np
import pytest

from wac.inference import runner
from wac.inference.interface import parser


class Simulator:
    def __init__(self, args):
        self.args = args

    def run(self, seed, predict):
        if seed == 11:
            return None
        # The result must depend only on the seed, even when two simulators interleave.
        actions = [float(predict("task", np.zeros(1), {})[0, 0]) for _ in range(3)]
        return dict(success=True, actions=actions)


class Policy:
    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def predict(self, *args):
        return self.rng.random((2, 1)), 1, [-0.7, -0.1]


def test_resident_workers_preserve_scene_and_policy_seeds(monkeypatch, tmp_path):
    calls = []

    def build(profile, **options):
        calls.append(profile)
        return Policy()

    monkeypatch.setattr(runner, "build_policy", build)
    args = parser("RoboTwin").parse_args([
        "--actor", ".", "--ae", ".", "--text", ".", "--mode", "wm-planning",
        "--episodes", "4", "--workers", "2", "--task", "hanging_mug",
        "--results", str(tmp_path / "results.json")])
    rows = runner.evaluate(args, "robotwin50", Simulator, 10)
    assert calls == ["robotwin50"]
    assert [row["seed"] for row in rows] == [10, 12, 13, 14]
    for row in rows:
        expected = np.random.default_rng(row["seed"]).random((3, 2))[:, 0]
        np.testing.assert_array_equal(row["actions"], expected)
        assert [d["selected"] for d in row["decisions"]] == [1] * 3
    assert rows == json.loads(args.results.read_text())


def test_robotwin_uses_same_scene_for_expert_and_policy(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from scripts.infer_robotwin import RoboTwin

    setups = []
    closed = []
    env = SimpleNamespace(
        setup_demo=lambda **kwargs: setups.append(kwargs),
        play_once=lambda: {"info": "ready"},
        plan_success=True, check_success=lambda: True,
        set_instruction=lambda instruction: setattr(env, "prompt", instruction),
        get_obs=lambda: dict(joint_action={"vector": np.zeros(14)}, observation={
            name + "_camera": {"rgb": np.zeros((4, 4, 3))} for name in ("head", "left", "right")}),
        take_action=lambda action, action_type: setattr(env, "eval_success", action_type == "qpos"),
    )
    rt = SimpleNamespace(
        load_task_args=lambda args: (args, "robot"),
        class_decorator=lambda task: env,
        safe_close_env=closed.append,
        build_instruction=lambda cfg, info, split, size, seed: f"{split}-{seed}",
        is_episode_end=lambda e: e.eval_success,
    )
    monkeypatch.setitem(sys.modules, "eval_policy_xpolicylab", rt)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    args = SimpleNamespace(simulator=tmp_path, task="hanging_mug", seed=0, environment="demo_clean",
                           instruction_type="unseen", episodes=25, record=None, max_frames=10)
    simulator = RoboTwin(args)
    result = simulator.run(100002, lambda *_: np.zeros((16, 14)))
    assert result == dict(success=True, frames=1, instruction="unseen-100002")
    assert setups[0] == setups[1] and setups[0]["seed"] == 100002
    assert len(closed) == 2
    env.plan_success = False
    assert simulator.run(100003, None) is None
    assert len(setups) == len(closed) == 3

class RecordingSimulator(Simulator):
    def run(self, seed, predict):
        frames = iter(range(3))
        def observe():
            return np.array([next(frames)]), {"head": np.zeros((2, 2, 3), np.uint8)}
        return runner.rollout(self.args, seed, "task", predict, observe, lambda action: (False, False))


@pytest.mark.parametrize("record", [True, False])
def test_resume_preserves_completed_scenes_and_decisions(tmp_path, monkeypatch, record):
    args = parser("RoboTwin").parse_args([
        "--actor", ".", "--ae", ".", "--text", ".", "--mode", "wm-planning", "--max-frames", "2",
        "--task", "hanging_mug", "--episodes", "2", "--results", str(tmp_path / "result.json")])
    args.environment = "demo_clean"
    if record:
        args.record = tmp_path / "recordings"
    evaluated = []

    class Track(Policy):
        def reset(self, seed):
            evaluated.append(seed)
            super().reset(seed)

    monkeypatch.setattr(runner, "build_policy", lambda *a, **kw: Track())
    simulate = RecordingSimulator if record else Simulator
    result = runner.evaluate(args, "robotwin50", simulate, 20)
    args.results.write_text(json.dumps(result[:1]))
    if record:
        folder = args.record / args.task
        (folder / "21.h5").rename(folder / "21.partial")
    evaluated.clear()
    assert runner.evaluate(args, "robotwin50", simulate, 20) == result
    assert evaluated == [21]
    if record:
        args.results.unlink()
    evaluated.clear()
    assert runner.evaluate(args, "robotwin50", simulate, 20) == result
    assert not evaluated
    args.environment = "demo_randomized"
    with pytest.raises(ValueError, match="different evaluation"):
        runner.evaluate(args, "robotwin50", simulate, 20)
