#!/usr/bin/env python3
"""Execute a WAC policy synchronously in seeded native DexJoCo scenes."""
import numpy as np
from scipy.spatial.transform import Rotation

from wac.dataloader.dexjoco import TASKS, cameras, dual
from wac.inference.interface import parser
from wac.inference.runner import evaluate, rollout


def simulator_action(action):
    arms = action.reshape(-1, 22)
    poses = [np.r_[arm[:3], Rotation.from_rotvec(arm[3:6]).as_quat(scalar_first=True)] for arm in arms]
    return np.concatenate([*poses, *(arm[6:] for arm in arms)])


class DexJoCo:
    def __init__(self, args):
        from dexjoco.tasks import CONFIG_MAPPING
        self.config = CONFIG_MAPPING[args.task]()
        self.args = args

    def run(self, seed, predict):
        args = self.args
        env = self.config.get_environment(policy_mode=True, render_mode="rgb_array", randomize=args.randomize,
                                          seed=seed, randomize_dynamics=False)
        try:
            obs, _ = env.reset()
            keys = cameras(args.task, randomized="random_camera" in obs).values()
            width = 46 if dual(args.task) else 23

            def observe():
                return obs["state"][:width], {key: obs[key] for key in keys}

            def step(action):
                nonlocal obs
                obs, _, terminated, truncated, info = env.step(simulator_action(action))
                return terminated or truncated, info.get("succeed", False)

            initial = ()
            if args.task == "click_mouse":
                # Official wrist settling sequence. These controls also count toward the timeout.
                pose = np.array([-.44294, .0000013729, 1.517, -3.14156462, -.0000691584035, -.00140317984]
                                + [0.] * 12 + [.263, 0., 0., 0.])
                initial = [pose] * 30
            return rollout(args, seed, args.instruction, predict, observe, step, initial_actions=initial)
        finally:
            env.close()


def main():
    cli = parser("DexJoCo")
    cli.add_argument("--instruction", required=True, help="Language instruction used for this episode")
    cli.add_argument("--randomize", action="store_true")
    args = cli.parse_args()
    if args.task not in TASKS:
        cli.error(f"Expected one of {TASKS}")
    evaluate(args, "dexjoco_mixed8", DexJoCo, args.seed)


if __name__ == "__main__":
    main()
