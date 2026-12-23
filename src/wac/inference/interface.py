"""Policy protocol, factories and arguments shared by both simulator drivers."""

import argparse
from importlib import import_module
from pathlib import Path
from typing import Protocol

import numpy as np


class SimulatorPolicy(Protocol):
    def reset(self, seed: int) -> None:
        """Start an episode with a fresh policy RNG."""
        ...

    def predict(self, task: str, instruction: str, state: np.ndarray, views: dict[str, np.ndarray]
                ) -> tuple[np.ndarray, int, list[float] | None]:
        """Return native actions to execute, selected index and optional candidate scores."""
        ...


def policy_mode(mode: str) -> str:
    if mode in ("direct", "wm-planning"):
        return mode
    module, separator, name = mode.partition(":")
    if not separator or not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Expected direct, wm-planning or an importable module:factory")
    return mode


def build_policy(profile: str, *, mode: str, **assets) -> SimulatorPolicy:
    if policy_mode(mode) in ("direct", "wm-planning"):
        from wac.inference.policy import Policy
        return Policy(profile, mode=mode, **assets)

    module, name = mode.split(":")
    factory = getattr(import_module(module), name)
    policy = factory(profile=profile, **assets)
    if not all(callable(getattr(policy, method, None)) for method in ("reset", "predict")):
        raise TypeError(f"{mode} must return a policy with reset() and predict()")
    return policy


def parser(benchmark):
    result = argparse.ArgumentParser(description=f"WAC closed-loop inference on {benchmark}")
    result.add_argument("--actor", required=True, type=Path, help="Stage1 checkpoint directory")
    result.add_argument("--world", type=Path, help="Optional separate adapted world/value checkpoint")
    result.add_argument("--mode", required=True, metavar="MODE", type=policy_mode,
                        help="direct, wm-planning, or a separately installed module:factory")
    result.add_argument("--ae", required=True, type=Path, help="FLUX autoencoder safetensors")
    result.add_argument("--text", required=True, type=Path, help="Directory containing text_encoder/ and tokenizer/")
    result.add_argument("--candidates", type=int, default=4)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--task", required=True)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--episodes", type=int, default=100 if benchmark == "RoboTwin" else 1)
    result.add_argument("--workers", type=int, default=1, help="Resident simulators sharing this policy")
    result.add_argument("--max-frames", type=int, default=1200)
    result.add_argument("--results", type=Path, help="Save scene outcomes and candidate scores as JSON")
    result.add_argument("--record", type=Path, help="Save aligned RGB, states and actions for Stage2")
    return result


def settings(args):
    if min(args.episodes, args.workers, args.max_frames) < 1:
        raise ValueError("Expected positive episode, worker and frame counts")
    if args.workers > 1 and args.mode not in ("direct", "wm-planning"):
        raise ValueError("External policies run with one worker")
    if args.record:
        args.record = args.record.resolve()
    if args.candidates < 1 or (args.mode == "direct" and args.world is not None):
        raise ValueError("Check candidate count and checkpoint arguments for the selected mode")
    return dict(actor=str(args.actor.resolve()), world=str(args.world.resolve()) if args.world else None,
                ae=str(args.ae.resolve()), text=str(args.text.resolve()), mode=args.mode,
                candidates=args.candidates, device=args.device)
