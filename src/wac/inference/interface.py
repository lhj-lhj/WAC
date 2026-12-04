"""Policy boundary shared by the two simulator drivers."""
from importlib import import_module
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
