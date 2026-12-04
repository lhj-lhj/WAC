"""Policy hooks for the RoboTwin evaluation harness."""
from dataclasses import dataclass

from wac.inference.interface import SimulatorPolicy, build_policy


@dataclass
class EpisodePolicy:
    policy: SimulatorPolicy
    task: str
    seed: int


def get_model(args):
    return EpisodePolicy(build_policy("robotwin50", **args["wac"]), args["task_name"], int(args["seed"]))


def reset_model(model):
    model.policy.reset(model.seed)
    model.seed += 1


def eval(TASK_ENV, model, observation):
    views = {key: observation["observation"][camera]["rgb"] for key, camera in
             (("head", "head_camera"), ("left", "left_camera"), ("right", "right_camera"))}
    actions, _, _ = model.policy.predict(model.task, TASK_ENV.get_instruction(), observation["joint_action"]["vector"], views)
    for target in actions:
        TASK_ENV.take_action(target, action_type="qpos")
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
