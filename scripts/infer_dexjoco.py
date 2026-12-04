#!/usr/bin/env python3
"""Execute a WAC policy synchronously in a seeded native DexJoCo environment."""
import json

from wac.inference.cli import parser, settings


def simulator_action(action):
    import numpy as np
    from scipy.spatial.transform import Rotation
    arms = action.reshape(-1, 22)
    poses = [np.r_[arm[:3], Rotation.from_rotvec(arm[3:6]).as_quat(scalar_first=True)] for arm in arms]
    return np.concatenate([*poses, *(arm[6:] for arm in arms)])


def main():
    cli = parser("DexJoCo")
    cli.add_argument("--instruction", required=True, help="Language instruction used for this episode")
    cli.add_argument("--max-frames", type=int, default=1200)
    cli.add_argument("--randomize", action="store_true")
    args = cli.parse_args()
    from dexjoco.tasks import CONFIG_MAPPING
    import numpy as np
    from wac.dataloader.dexjoco import TASKS
    from wac.inference.interface import build_policy
    if args.task not in TASKS or args.max_frames < 1:
        cli.error(f"Expected a positive frame limit and one of {TASKS}")
    policy = build_policy("dexjoco_mixed8", **settings(args))
    policy.reset(args.seed)
    env = CONFIG_MAPPING[args.task]().get_environment(policy_mode=True, render_mode="rgb_array",
        randomize=args.randomize, seed=args.seed, randomize_dynamics=False)
    try:
        obs, _ = env.reset()
        count = 0
        ended = success = False
        # The official synchronous click_mouse protocol first settles the wrist for 30 controls.
        settle = np.array([-.44294, .0000013729, 1.517, -3.14156462, -.0000691584035, -.00140317984]
                          + [0.] * 12 + [.263, 0., 0., 0.])
        while not ended and count < args.max_frames:
            if args.task == "click_mouse" and count < 30:
                actions = settle[None]
            else:
                actions, _, _ = policy.predict(args.task, args.instruction, obs["state"], obs)
            for action in actions[:args.max_frames - count]:
                obs, _, terminated, truncated, info = env.step(simulator_action(action))
                count += 1
                success = bool(info.get("succeed", False))
                ended = terminated or truncated
                if ended:
                    break
        print(json.dumps(dict(task=args.task, mode=args.mode, seed=args.seed, frames=count, success=success)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
