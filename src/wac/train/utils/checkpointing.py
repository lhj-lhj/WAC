"""Read, write and restore WAC Stage1 and Stage2 checkpoints."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from flux2.model import Flux2Params
from safetensors.torch import load_file, save_file

from wac.config.pretrain_modes import flow_config
from wac.config.pretrain import TrainConfig, dump_config
from wac.dataloader.profiles import PROFILES
from wac.dataloader.rewards import stage1_reward_spec
from wac.model.flow import FlowConfig
from wac.model.model import WACModel
from wac.model.runtime import FRAME, InferenceSettings, RewardSpec

WEIGHTS_FILE = "model.safetensors"
METADATA_FILE = "metadata.json"
STATS_FILE = "normalization_stats.json"
COMPLETE_FILE = "COMPLETE.json"
STAGES = ("pretrain", "adaptation")
PHASES = ("world_policy", "stage2_real_critic")
STAGE1_WEIGHTS, STAGE1_CONTRACT = "diffusion_pytorch_model.bin", "dexrsiv2_contract.json"
POSTTRAIN_CONTRACT = "posttrain_contract.json"


# ------------------------------------------------------------------------------------ writing
def atomic_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def plain(value):
    """``value`` as JSON types: arrays and tensors become lists, tuples lists, paths strings."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic, torch.Tensor)):
        return value.tolist()
    return str(value) if isinstance(value, Path) else value


def describe_model(model: WACModel) -> dict:
    """The metadata entries that describe one model."""
    info = dict(reward=asdict(model.reward), policy_with_q=model.policy_expert.with_q)
    if model.image_layout is not None:
        info["image_layout"] = list(model.image_layout)
    return info


def write_checkpoint(directory: str | Path, state: dict, metadata: dict, normalization_stats: dict | None) -> None:
    """Write weights, metadata and normalization statistics of a checkpoint (not its completion marker)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file({key: value.detach().cpu().contiguous() for key, value in state.items()}, str(directory / WEIGHTS_FILE))
    atomic_json(directory / METADATA_FILE, plain(metadata))
    if normalization_stats is not None:
        atomic_json(directory / STATS_FILE, plain(normalization_stats))


def read_metadata(directory: str | Path) -> dict:
    return json.loads((Path(directory) / METADATA_FILE).read_text())


def read_normalization_stats(directory: str | Path) -> dict | None:
    """Statistics saved with a checkpoint, or ``None`` when it has none (e.g. an earlier format)."""
    path = Path(directory) / STATS_FILE
    return json.loads(path.read_text()) if path.is_file() else None


# ------------------------------------------------------------------------------------ reading
@dataclass(frozen=True)
class Checkpoint:
    """Where the weights of a checkpoint are and what its own files say about the model."""
    weights: Path
    stage: str                     # one of STAGES
    step: int
    reward: RewardSpec | None      # of the model, or of the actor when the file holds several models
    policy_with_q: bool | None
    test_only: bool
    config: dict | None            # pretraining config payload of the model; None if nothing supplies it
    record: dict                   # the checkpoint's own metadata / contract / manifest

    @property
    def directory(self) -> Path:
        return self.weights.parent


def _payload(config: TrainConfig | dict | None) -> dict | None:
    return dump_config(config) if isinstance(config, TrainConfig) else config


def _stage1_export(weights: Path, config: dict | None) -> Checkpoint:
    contract = json.loads((weights.parent / STAGE1_CONTRACT).read_text())
    recorded = contract.get("reward_prediction", dict(mode="bce", smoothing=None))
    recorded = stage1_reward_spec(dict(reward_prediction_mode=recorded["mode"], reward_smoothing=recorded["smoothing"],
                                       reward_aggregation=recorded.get("aggregation", FRAME)))
    reward = RewardSpec(mode=recorded["mode"], aggregation=recorded.get("aggregation", FRAME),
                        smoothing=recorded["smoothing"],
                        terminal_value=contract.get("value_training", {}).get("terminal_value"))
    if config is not None and "horizon" in contract:
        # The export records the horizons the model was trained with.
        horizons = {key: contract[name] for key, name in (("chunk_horizon", "horizon"),
                    ("world_horizon", "world_horizon"), ("execution_horizon", "execution_horizon")) if name in contract}
        config = dict(config, data=dict(config["data"], **horizons))
    # Exports written before the flag existed always ran the Q token group.
    return Checkpoint(weights, "pretrain", contract["step"], reward, contract.get("policy_with_q", True),
                      bool(contract.get("test_only")), config, contract)


def _posttrain(weights: Path, config: dict | None) -> Checkpoint:
    contract = json.loads((weights.parent / POSTTRAIN_CONTRACT).read_text())
    run = contract["config"]
    reward = RewardSpec(mode=run.get("reward_prediction_mode", "bce"), aggregation=run.get("reward_aggregation", FRAME),
                        smoothing=run.get("reward_smoothing"), terminal_value=contract.get("terminal_value"))
    if contract["stage"] != 2:
        raise ValueError("Expected a Stage2 checkpoint")
    return Checkpoint(weights, "adaptation", contract["step"], reward,
                      contract.get("policy_with_q", True), bool(run.get("test_only")), config, contract)


def open_checkpoint(path: str | Path, config: TrainConfig | dict | None = None) -> Checkpoint:
    """Describe a checkpoint of any format without loading its weights.

    ``path`` is the checkpoint directory or its weights file. ``config`` is the pretraining
    config of the model; it is used only for the earlier formats, which do not embed one.
    """
    path = Path(path).expanduser().resolve()
    directory = path if path.is_dir() else path.parent
    config = _payload(config)

    def weights(name: str) -> Path:
        return path if path.is_file() else directory / name

    if (directory / METADATA_FILE).is_file():
        record = read_metadata(directory)
        if record["stage"] not in STAGES:
            raise ValueError(f"Unsupported checkpoint stage: {record['stage']}")
        run = record["config"]
        return Checkpoint(weights(WEIGHTS_FILE), record["stage"], record["step"], RewardSpec(**record["reward"]),
                          record["policy_with_q"], bool(record["test_only"]),
                          run if record["stage"] == "pretrain" else run["base"], record)
    if (directory / POSTTRAIN_CONTRACT).is_file():
        return _posttrain(weights(WEIGHTS_FILE), config)
    for folder in (directory, directory / "transformer"):
        if (folder / STAGE1_CONTRACT).is_file():
            return _stage1_export(path if path.is_file() else folder / STAGE1_WEIGHTS, config)
    raise FileNotFoundError(f"No checkpoint metadata in {directory}")


def _read_state(weights: Path) -> dict:
    if weights.suffix == ".safetensors":
        return load_file(str(weights), device="cpu")
    return torch.load(weights, map_location="cpu", weights_only=True, mmap=True)


def _model(config: dict | None, reward: RewardSpec, *, state_tokens: int, world_q: bool, future_state_tokens: int = 1, image_layout=None) -> WACModel:
    if config is None:
        raise ValueError("This checkpoint format does not record model sizes: pass the pretraining config")
    data, model = config["data"], config["model"]
    if image_layout is not None:
        if len(image_layout) != 3 or any(type(n) is not int or n < 1 for n in image_layout) or image_layout[0] % image_layout[2]:
            raise ValueError("Invalid recorded image layout")
        image_layout = tuple(image_layout)
    profile = PROFILES.get(data.get("dataset_profile"))
    if profile is not None:
        if image_layout is not None and image_layout != profile.image_layout:
            raise ValueError("Recorded image layout disagrees with the training profile")
        image_layout = profile.image_layout
    if (image_layout is not None and "latent_grid_height" in data
            and image_layout[:2] != (data["latent_grid_height"], data["latent_grid_width"])):
        raise ValueError("Checkpoint image layout disagrees with its latent grid")
    result = WACModel(Flux2Params(**model["flux_params"]), action_dim=data["action_dim"], state_dim=data["state_dim"], image_layout=image_layout,
                      chunk_horizon=data.get("chunk_horizon", 16), world_horizon=data.get("world_horizon"),
                      expert_hidden_dim=model["expert_hidden_dim"], embodiments=tuple(model.get("embodiments", ())),
                      action_embodiment=model.get("action_embodiment", False),
                      state_tokens=state_tokens, world_q=world_q, future_state_tokens=future_state_tokens,
                      action_expert_mlp_ratio=model["action_expert_mlp_ratio"], reward=reward)
    if "schema_version" in config:
        if type(config["schema_version"]) is not int or config["schema_version"] != 2:
            raise ValueError("Unsupported checkpoint configuration version")
        action = flow_config(config.get("action_flow"), "action_flow")
        world = flow_config(config.get("video_flow"), "video_flow")
    else:
        # Weight exports may carry just model dimensions or a recorded Euler grid.
        grid = config.get("action_flow", {})
        action = FlowConfig(**{key: grid[key] for key in
                               ("infer_shift", "num_inference_steps", "refine_last_steps", "num_train_timesteps")
                               if key in grid})
        world = None
    result.configure_inference(InferenceSettings(flow=action, world_flow=world,
                                                 success_threshold=model.get("success_threshold")))
    return result


def load_checkpoint(path: str | Path, *, config: TrainConfig | dict | None = None, phase: str = "world_policy",
                    device="cpu", dtype=torch.float32, for_training: bool = False) -> WACModel:
    """Strictly load weights and reproduce the recorded token layout and inference schedule."""
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase}")
    checkpoint = open_checkpoint(path, config)
    state = _read_state(checkpoint.weights)
    reward, with_q = checkpoint.reward, checkpoint.policy_with_q
    model_record = checkpoint.record
    model = _model(checkpoint.config, reward, image_layout=model_record.get("image_layout"),
                   state_tokens=1 if "proprio_encoder.weight" in state else 2,
                   world_q="world_q_token.weight" in state,
                   future_state_tokens=2 if "future_state_in.arm.weight" in state else 1)
    if model.chunk_horizon != 16 and phase != "world_policy":
        raise ValueError("Rollout adaptation needs 16-step action chunks")
    model.load_state_dict(state, strict=True)
    if for_training:
        model.split_legacy_proprio()
        model.split_legacy_future_state()
    model.set_training_phase(phase, with_q=with_q)
    model.enable_gradient_checkpointing()
    model.to(device=device, dtype=dtype)
    return model
