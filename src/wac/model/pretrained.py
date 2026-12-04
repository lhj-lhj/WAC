"""Initialize a WAC model from the original FLUX.2 backbone weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from wac.model.model import WACModel
from wac.model.runtime import RewardSpec


ROBOT_MODULES = (
    "action_in", "proprio_encoder", "embodiment_embedding", "future_state_in", "reward_token", "cont_token",
    "state_out", "world_q_token", "world_q_out", "reward_out", "cont_out", "reward_window_embed",
    "policy_expert",
)


@dataclass(frozen=True)
class PretrainedLoadReport:
    checkpoint: str
    checkpoint_parameters: int
    initialized_robot_parameters: tuple[str, ...]
    loaded_parameter_names: tuple[str, ...]


def robot_parameter_names(model: WACModel) -> tuple[str, ...]:
    prefixes = tuple(f"{name}." for name in ROBOT_MODULES)
    return tuple(name for name, _ in model.named_parameters() if name.startswith(prefixes))


def configure_trainable_parameters(model: WACModel, mode: str) -> tuple[str, ...]:
    return model.set_training_phase(mode)


def load_backbone_checkpoint(
    checkpoint_path, *, params, action_dim: int, state_dim: int,
    expert_hidden_dim: int, action_expert_mlp_ratio: float, chunk_horizon: int,
    world_horizon: int | None = None, reward: RewardSpec = RewardSpec(), device="cpu", dtype=torch.bfloat16,
    image_layout: tuple[int, int, int] | None = None,
    embodiments: tuple[str, ...] = (), action_embodiment: bool = False, state_tokens: int = 2, world_q: bool = False, future_state_tokens: int = 2,
) -> tuple[WACModel, PretrainedLoadReport]:
    """Load exact official FLUX keys; initialize the native policy body.

    Current-frame scalar R/U heads and unsupervised V/Q queries/readouts are
    new.
    """
    from safetensors.torch import load_file
    from wac.model.expert_blocks import initialize_expert_from_backbone

    if state_tokens != 2 or future_state_tokens != 2:
        raise ValueError("New FLUX initialization requires arm and hand state tokens")
    model = WACModel(
        params, action_dim=action_dim, state_dim=state_dim, image_layout=image_layout,
        expert_hidden_dim=expert_hidden_dim, action_expert_mlp_ratio=action_expert_mlp_ratio,
        chunk_horizon=chunk_horizon, world_horizon=world_horizon, reward=reward, embodiments=embodiments, action_embodiment=action_embodiment,
        state_tokens=state_tokens, world_q=world_q, future_state_tokens=future_state_tokens,
    )
    state = load_file(str(checkpoint_path), device="cpu")
    robot_names = set(robot_parameter_names(model))
    backbone = {key for key in model.state_dict() if key.split(".", 1)[0] not in ROBOT_MODULES}
    if set(state) != backbone:
        raise ValueError(
            f"Original FLUX key mismatch: missing={sorted(backbone-set(state))}, "
            f"unexpected={sorted(set(state)-backbone)}"
        )
    model.load_state_dict(state, strict=False)
    initialize_expert_from_backbone(model.policy_expert, model)
    model.to(device=device, dtype=dtype)
    return model, PretrainedLoadReport(
        checkpoint=str(checkpoint_path),
        checkpoint_parameters=sum(value.numel() for value in state.values()),
        initialized_robot_parameters=tuple(sorted(robot_names)),
        loaded_parameter_names=tuple(sorted(state)),
    )
