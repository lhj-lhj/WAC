"""Read, write and restore WAC Stage1 and Stage2 checkpoints."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from flux2.model import Flux2Params
from safetensors.torch import load_file, save_file

from wac.config.adaptation import parse_config as parse_adaptation
from wac.config.pretrain import flow_config, parse_config as parse_pretrain
from wac.dataloader import PROFILES
from wac.model.model import InferenceSettings, RewardSpec, WACModel, reward_spec

WEIGHTS_FILE = "model.safetensors"
METADATA_FILE = "metadata.json"
STATS_FILE = "normalization_stats.json"
COMPLETE_FILE = "COMPLETE.json"
STAGES = ("pretrain", "adaptation")
PHASES = ("world_policy", "stage2_real_critic")


# ------------------------------------------------------------------------------------ writing
def atomic_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def resume_files(directory: Path, ranks: int, *, deepspeed: bool, sampler: bool) -> dict[str, int]:
    """Check the full training state independently of the smaller inference export."""
    files = {p.relative_to(directory).as_posix(): p.stat().st_size
             for p in directory.rglob("*") if p.is_file() and p.name != COMPLETE_FILE}
    required = {WEIGHTS_FILE, METADATA_FILE, STATS_FILE, "custom_checkpoint_0.pkl", "scheduler.bin"}
    required.update(f"random_states_{rank}.pkl" for rank in range(ranks))
    if sampler:
        required.update(f"rank_{rank}.pt" for rank in range(ranks))
    if deepspeed:
        # Our LambdaLR is saved by Accelerate. ZeRO-2 owns the model and optimizer shards.
        required.update({"latest", "pytorch_model/mp_rank_00_model_states.pt"})
        shards = {int(m[1]) for name in files
                  if (m := re.fullmatch(r"pytorch_model/.*zero_pp_rank_(\d+)_mp_rank_00_optim_states.pt", name))}
        if shards != set(range(ranks)):
            raise ValueError(f"Incomplete optimizer shards in {directory}")
    else:
        required.add("optimizer.bin")
    missing = required.difference(files) | {name for name, size in files.items() if not size}
    if missing:
        raise ValueError(f"Missing or empty checkpoint files: {sorted(missing)}")
    return files


def commit_checkpoint(directory: Path, step: int, files: dict[str, int]) -> None:
    for name in files:
        with (directory / name).open("rb") as stream:
            os.fsync(stream.fileno())
    atomic_json(directory / COMPLETE_FILE, {"step": step, "files": files})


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
    info = dict(reward=asdict(model.reward))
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
    """Read the normalization statistics stored next to the model weights."""
    path = Path(directory) / STATS_FILE
    return json.loads(path.read_text()) if path.is_file() else None


# ------------------------------------------------------------------------------------ reading
@dataclass(frozen=True)
class Checkpoint:
    """Where the weights of a checkpoint are and what its own files say about the model."""
    weights: Path
    stage: str                     # one of STAGES
    step: int
    reward: RewardSpec
    test_only: bool
    config: dict                   # resolved Stage1 config, embedded in either stage
    record: dict                   # complete metadata

    @property
    def directory(self) -> Path:
        return self.weights.parent


def open_checkpoint(path: str | Path) -> Checkpoint:
    """Validate the embedded recipe before loading any tensors."""
    path = Path(path).expanduser().resolve()
    directory = path.parent if path.name == WEIGHTS_FILE else path
    record = read_metadata(directory)
    stage, run = record["stage"], record["config"]
    if stage not in STAGES:
        raise ValueError(f"Unsupported checkpoint stage: {stage}")
    if stage == "adaptation":
        if "base" not in run:
            raise ValueError("Stage2 checkpoint needs the embedded Stage1 recipe")
        config = parse_adaptation(run).base
        base = run["base"]
    else:
        config = parse_pretrain(run)
        base = run
    if any(base["model"].get(key) != 2 for key in ("state_tokens", "future_state_tokens")):
        raise ValueError("Checkpoint must specify dual input and future state tokens")
    reward = reward_spec(config.objectives)
    if record["reward"] != asdict(reward):
        raise ValueError("Checkpoint reward metadata differs from the embedded recipe")
    return Checkpoint(directory / WEIGHTS_FILE, stage, record["step"], reward,
                      bool(record["test_only"]), base, record)


def _read_state(weights: Path) -> dict:
    return load_file(str(weights), device="cpu")


def _model(config: dict, reward: RewardSpec, *, image_layout=None) -> WACModel:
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
                      chunk_horizon=data["chunk_horizon"], world_horizon=data.get("world_horizon"),
                      expert_hidden_dim=model["expert_hidden_dim"],
                      state_tokens=model["state_tokens"], future_state_tokens=model["future_state_tokens"],
                      world_q=config["objectives"]["loss_weights"]["q_loss"] > 0,
                      action_expert_mlp_ratio=model["action_expert_mlp_ratio"], reward=reward)
    action = flow_config(config["action_flow"], "action_flow")
    world = flow_config(config["video_flow"], "video_flow")
    result.configure_inference(InferenceSettings(flow=action, world_flow=world))
    return result


def load_checkpoint(path: str | Path | Checkpoint, *, phase: str = "world_policy",
                    device="cpu", dtype=torch.float32) -> WACModel:
    """Strictly load weights and reproduce the recorded token layout and inference schedule."""
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase}")
    checkpoint = path if isinstance(path, Checkpoint) else open_checkpoint(path)
    state = _read_state(checkpoint.weights)
    model = _model(checkpoint.config, checkpoint.reward, image_layout=checkpoint.record.get("image_layout"))
    model.load_state_dict(state, strict=True)
    model.set_training_phase(phase)
    model.gradient_checkpointing = checkpoint.config["model"]["gradient_checkpointing"]
    model.to(device=device, dtype=dtype)
    return model
