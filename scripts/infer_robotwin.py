#!/usr/bin/env python3
"""Run seeded evaluations with RoboTwin's XPolicyLab generation of the simulator."""
import os
from pathlib import Path
import sys

from wac.inference.interface import parser
from wac.inference.runner import evaluate, rollout


class RoboTwin:
    def __init__(self, args):
        os.chdir(args.simulator)
        sys.path.insert(0, str(args.simulator / "scripts"))
        import eval_policy_xpolicylab as rt

        self.rt, self.args = rt, args
        self.config, _ = rt.load_task_args(dict(task_name=args.task, task_config=args.environment, policy_name="wac"))
        self.config.update(eval_mode=True, render_freq=0, eval_video_log=False, eval_instruction=args.instruction_type)
        self.env = rt.class_decorator(args.task)

    def run(self, seed, predict):
        rt, env, args = self.rt, self.env, self.args
        case = dict(now_ep_num=seed - 100000 * (args.seed + 1), seed=seed, is_test=True)
        try:
            env.setup_demo(**case, **self.config)
            info = env.play_once()
            eligible = env.plan_success and env.check_success()
        except rt.UnStableError:
            return None
        finally:
            rt.safe_close_env(env)
        if not eligible:
            return None

        def observe():
            obs = env.get_obs()
            views = {key: obs["observation"][key + "_camera"]["rgb"] for key in ("head", "left", "right")}
            return obs["joint_action"]["vector"], views

        def step(action):
            env.take_action(action, action_type="qpos")
            return rt.is_episode_end(env), env.eval_success

        try:
            env.setup_demo(**case, **self.config)
        except rt.UnStableError:
            rt.safe_close_env(env)
            return None
        try:
            prompt = rt.build_instruction(self.config, info, args.instruction_type, args.episodes, seed)
            env.set_instruction(instruction=prompt)
            return rollout(args, seed, prompt, predict, observe, step)
        finally:
            rt.safe_close_env(env)


def main():
    cli = parser("RoboTwin")
    cli.add_argument("--simulator", required=True, type=Path, help="RoboTwin checkout")
    cli.add_argument("--environment", choices=("demo_clean", "demo_randomized"), default="demo_clean")
    cli.add_argument("--instruction-type", default="unseen", choices=("seen", "unseen"))
    args = cli.parse_args()
    args.simulator = args.simulator.resolve()
    if not (args.simulator / "scripts/eval_policy_xpolicylab.py").is_file():
        cli.error("Expected a RoboTwin checkout containing scripts/eval_policy_xpolicylab.py")
    if not (args.simulator / "assets/objects/objaverse/list.json").is_file():
        cli.error("Install the RoboTwin assets under --simulator before running evaluation")
    evaluate(args, "robotwin50", RoboTwin, 100000 * (args.seed + 1))


if __name__ == "__main__":
    main()
