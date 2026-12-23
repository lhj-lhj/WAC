"""Synthetic datasets and row / stream fingerprints for the data-layer regression tests.

The builders write small datasets of the two Stage1 profiles (DexJoCo mixed8 and RoboTwin50) and of their policy rollouts: manifests, labels, statistics, and latent /
language caches for a few *probe* episodes whose rows the tests read.

All numbers come from integer arithmetic on dyadic fractions, never from a random generator, so
the files -- and therefore the golden digests in ``data_goldens.py`` -- are the same on every
platform and library version. Nothing here imports the dataset modules under test; the on-disk
layout is written out literally.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
GAUSSIAN = dict(kind="pre_success_gaussian", sigma_frames=16.0, window_frames=48, normalization="peak_one")


# ---------------------------------------------------------------------------------------- values
def pattern(shape, seed: int, *, scale: float = 32.0) -> np.ndarray:
    """Deterministic float32 values ``k / scale`` with ``|k| <= 125`` (exact in bfloat16 too)."""
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.int64) * 37 + int(seed) * 101) % 251 - 125
    return (values / scale).astype(np.float32).reshape(shape)


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def edit_json(path, change) -> None:
    """Apply ``change(payload)`` to a JSON file in place."""
    payload = json.loads(Path(path).read_text())
    change(payload)
    Path(path).write_text(json.dumps(payload))


# ---------------------------------------------------------------------------------------- caches
def write_latents(cache: Path, episode_id: int, value: torch.Tensor) -> None:
    """One episode of AE latents ``[length, tokens, 128]``."""
    path = cache / "images" / f"episode_{episode_id:06d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value, path)


def latents(length: int, tokens: int, seed: int, *, present_tokens: int | None = None) -> torch.Tensor:
    value = torch.from_numpy(pattern((length, tokens, 128), seed)).to(torch.bfloat16)
    if present_tokens is not None:
        value[:, present_tokens:] = 0          # an absent camera is stored as zero latents
    return value


def write_language(path: Path, seed: int, valid_tokens: int) -> None:
    """Qwen context cache ``[512, 7680]`` with ``valid_tokens`` unpadded tokens."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = torch.arange(512) < valid_tokens
    torch.save({"text_hidden_states": torch.from_numpy(pattern((512, 7680), seed)).to(torch.bfloat16),
                "text_attention_mask": mask}, path)


def moments(dim: int, seed: int, *, zero_std_at: int | None = None) -> dict:
    """Mean / std vectors; one zero-variance dimension exercises the epsilon / clip path."""
    index = np.arange(dim)
    mean = ((index * 5 + seed) % 7 - 3) / 8
    std = (1 + (index + seed) % 4) / 4
    if zero_std_at is not None:
        std[zero_std_at] = 0.0
    return {"mean": mean.tolist(), "std": std.tolist()}


# ---------------------------------------------------------------------------------------- DexJoCo
DEXJOCO_TASKS = ("click_mouse", "fold_glasses", "hammer_nail", "pick_bucket", "water_plant",
                 "bimanual_hanoi", "bimanual_microwave_cook", "bimanual_photograph")
DEXJOCO_NINE_TASKS = DEXJOCO_TASKS + ("bimanual_unlock_ipad",)
# Probe episodes (episode_id -> length). 0/1/2: single arm, long / shorter than the Gaussian window /
# minimal; 500: bimanual; 799: the last episode of the dataset.
DEXJOCO_PROBES = {0: 70, 1: 20, 2: 2, 500: 40, 799: 17}


def _dexjoco_cameras(task: str) -> tuple[str, ...]:
    return ("primary", "wrist", "wrist_left") if task.startswith("bimanual_") else ("primary", "wrist")


def dexjoco_stats() -> dict:
    """Statistics of the mixed layout, with the fields the preparation script writes."""
    return {"schema": "dexrsiv2-dexjoco-nine900-v1", "tasks": list(DEXJOCO_NINE_TASKS),
            "normalization": {"epsilon": 1e-8, "clip": 5.0},
            "observation.state": moments(46, 1, zero_std_at=5), "action": moments(44, 2, zero_std_at=9)}


def build_dexjoco(root: Path, *, tasks=DEXJOCO_TASKS, probes=None) -> SimpleNamespace:
    """A DexJoCo expert dataset: 100 tiny episodes per task, caches for the probe episodes.

    Within a task, manifest order differs from the row order of the source parquet, so row
    intervals are exercised.
    """
    import pandas as pd

    probes = DEXJOCO_PROBES if probes is None else probes
    dataset, cache = root / "dataset", root / "cache"
    lengths = [probes.get(episode, 2 + episode % 3) for episode in range(100 * len(tasks))]
    rows = []
    for task_index, task in enumerate(tasks):
        bimanual = task.startswith("bimanual_")
        state_dim, action_dim = (46, 44) if bimanual else (23, 22)
        parquet = dataset / "source" / task / "data.parquet"
        parquet.parent.mkdir(parents=True, exist_ok=True)
        source_of = {k: (7 * k + 3) % 100 for k in range(100)}           # manifest position -> source episode
        position_of = {source: k for k, source in source_of.items()}
        columns = {"observation.state": [], "action": [], "frame_index": [], "episode_index": []}
        row_start = {}
        for source in range(100):                                        # parquet rows in source order
            episode = task_index * 100 + position_of[source]
            length = lengths[episode]
            row_start[episode] = len(columns["frame_index"])
            columns["observation.state"] += list(pattern((length, state_dim), episode))
            columns["action"] += list(pattern((length, action_dim), episode + 1000))
            columns["frame_index"] += list(range(length))
            columns["episode_index"] += [source] * length
        pd.DataFrame(columns).to_parquet(parquet)
        for k in range(100):
            episode = task_index * 100 + k
            length = lengths[episode]
            label = dataset / "labels" / f"episode_{episode:06d}.npz"
            label.parent.mkdir(parents=True, exist_ok=True)
            reward = np.zeros(length, np.float32)
            reward[-1] = 1
            np.savez(label, reward=reward, cont=1 - reward)
            rows.append(dict(
                episode_id=episode, task=task, length=length, instruction=f"Perform the {task} task. ",
                source_episode_index=source_of[k], source_parquet=f"source/{task}/data.parquet",
                source_row_start=row_start[episode], source_row_stop=row_start[episode] + length,
                source_videos={camera: {"path": f"source/{task}/{camera}.mp4"} for camera in _dexjoco_cameras(task)},
                reward_path=f"labels/episode_{episode:06d}.npz"))
    write_json(dataset / "meta/manifest.json", dict(fps=30, action_dim=44, state_dim=46, total_frames=sum(lengths),
                                                    episodes=rows))
    write_json(dataset / "meta/stats.json", dexjoco_stats())
    for episode in probes:
        write_dexjoco_caches(cache, rows[episode])
    return SimpleNamespace(dataset=dataset, cache=cache, episodes=len(rows), frames=sum(lengths), lengths=lengths,
                           starts=np.cumsum([0] + lengths[:-1]).tolist(), rows=rows)


def write_dexjoco_caches(cache: Path, row: dict) -> None:
    episode, bimanual = row["episode_id"], row["task"].startswith("bimanual_")
    write_latents(cache, episode, latents(row["length"], 768, episode, present_tokens=None if bimanual else 512))
    write_language(cache / "text" / f"episode_{episode:06d}.pt", episode, 20 + episode % 7)


# ---------------------------------------------------------------------------------------- RoboTwin
ROBOTWIN_EPISODES, ROBOTWIN_FRAMES, ROBOTWIN_TASKS = 27500, 6102603, 50      # inventory of the released dataset
# Probe episodes: two of task 0 and the last episode of the dataset.
ROBOTWIN_PROBES = {0: 40, 1: 17, 27499: 5}


def robotwin_stats() -> dict:
    return {"normalization": {"epsilon": 1e-8, "clip": 5.0},
            "observation.state": moments(14, 3, zero_std_at=6), "action": moments(14, 4)}


def build_robotwin(root: Path) -> SimpleNamespace:
    """A RoboTwin index with the inventory of the released dataset (27500 episodes / 6102603 frames / 50 tasks).

    Only the probe episodes have joint files and caches; all other episodes exist in the manifest
    alone, which is all the index and the sampler read.
    """
    dataset, cache = root / "dataset", root / "cache"
    lengths = [ROBOTWIN_PROBES.get(episode, 222) for episode in range(ROBOTWIN_EPISODES)]
    surplus, episode = sum(lengths) - ROBOTWIN_FRAMES, 100
    while surplus:                              # trim non-probe episodes down to the sealed frame count
        lengths[episode] -= 1
        surplus -= 1
        episode += 1
    tasks = [f"task_{index:02d}" for index in range(ROBOTWIN_TASKS)]
    rows = [dict(episode_id=episode, task=tasks[episode // 550], length=lengths[episode],
                 instruction=f"Complete {tasks[episode // 550]}.",
                 qpos_path=str(dataset / "vectors" / f"episode_{episode:06d}.npy"))
            for episode in range(ROBOTWIN_EPISODES)]
    # The manifest lists tasks in an order that differs from their sorted order.
    write_json(dataset / "meta/manifest.json", dict(tasks=tasks[::-1], episodes=rows, action_dim=14, state_dim=14,
                                                    total_frames=ROBOTWIN_FRAMES))
    write_json(dataset / "meta/stats.json", robotwin_stats())
    for episode, length in ROBOTWIN_PROBES.items():
        path = Path(rows[episode]["qpos_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, pattern((length, 14), episode + 7))
        write_latents(cache, episode, latents(length, 288, episode + 7))
        write_language(cache / "text" / f"episode_{episode:06d}.pt", episode + 7, 30 + episode % 5)
    return SimpleNamespace(dataset=dataset, cache=cache, episodes=ROBOTWIN_EPISODES, frames=ROBOTWIN_FRAMES,
                           lengths=lengths, starts=np.cumsum([0] + lengths[:-1]).tolist(), rows=rows)


# DexJoCo rollout probes: episode_id -> (length, success). 0 / 1: single arm, success / failure;
# 250 / 251: bimanual; 399: the last episode of the collection (a failure).
DEXJOCO_ROLLOUT_PROBES = {0: (30, True), 1: (20, False), 250: (25, True), 251: (17, False), 399: (5, False)}


def build_dexjoco_rollouts(root: Path) -> SimpleNamespace:
    """A DexJoCo evaluation collection: 50 recorded cases per task, each a trajectory with its outcome."""
    cache = root / "cache"
    rows = []
    for episode in range(50 * len(DEXJOCO_TASKS)):
        task, ordinal = DEXJOCO_TASKS[episode // 50], episode % 50
        length, success = DEXJOCO_ROLLOUT_PROBES.get(episode, (2 + episode % 3, episode % 3 != 0))
        bimanual = task.startswith("bimanual_")
        folder = root / "runs" / task / f"episode_{ordinal:02d}"
        folder.mkdir(parents=True)
        reward = np.zeros(length, np.float32)
        reward[-1] = float(success)                       # the simulator rewards the terminating success step
        cont = np.ones(length, np.float32)
        cont[-1] = float(not success)                     # a failed rollout never terminates
        np.savez(folder / "trajectory.npz", reward=reward, cont=cont,
                 state=pattern((length, 46 if bimanual else 23), episode + 2000).astype(np.float64),
                 action=pattern((length - 1, 44 if bimanual else 22), episode + 3000).astype(np.float64))
        rows.append(dict(episode_id=episode, task=task, ordinal=ordinal, success=success, length=length,
                         final=str((folder / "FINAL.json").relative_to(root)),
                         instruction=f"Perform the {task} task. ", task_id=episode // 50))
        if episode in DEXJOCO_ROLLOUT_PROBES:
            write_latents(cache, episode, latents(length, 768, episode + 2000, present_tokens=None if bimanual else 512))
            write_language(cache / "text" / f"episode_{episode:06d}.pt", episode + 2000, 25 + episode % 5)
    write_json(root / "DATASET_COMPLETE.json", dict(episodes=rows))
    return SimpleNamespace(root=root, cache=cache, rows=rows)


# RoboTwin rollout episodes: (task, length, success); they use two of the fifty tasks.
ROBOTWIN_ROLLOUTS = (("task_00", 30, True), ("task_00", 20, False), ("task_03", 18, True), ("task_03", 5, False))


def build_robotwin_rollouts(root: Path) -> SimpleNamespace:
    """RoboTwin policy rollouts: states and commanded joint targets per episode, indexed by a manifest."""
    dataset, cache, metadata = root / "dataset", root / "cache", root / "metadata"
    rows = []
    for episode, (task, length, success) in enumerate(ROBOTWIN_ROLLOUTS):
        npz = dataset / "episodes" / f"episode_{episode:06d}.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz, states=pattern((length, 14), episode + 400), action_targets=pattern((length - 1, 14), episode + 500))
        text = cache / "text" / f"episode_{episode:06d}.pt"
        write_language(text, episode + 400, 33 + episode)
        write_latents(cache, episode, latents(length, 288, episode + 400))
        rows.append(dict(episode_id=episode, task=task, length=length, success=success,
                         instruction=f"Complete {task}.", npz_path=str(npz), text_path=str(text)))
    tasks = [f"task_{index:02d}" for index in range(ROBOTWIN_TASKS)][::-1]        # the expert manifest's order
    write_json(metadata / "manifest.json", dict(episodes=rows, tasks=tasks))
    return SimpleNamespace(dataset=dataset, cache=cache, metadata=metadata, rows=rows)


# ---------------------------------------------------------------------------------------- configs
def train_config(base: str, fixture: SimpleNamespace, **sections):
    """The shipped config ``configs/stage1/<base>`` pointed at a fixture.

    ``sections`` replace entries of the resolved config (``objectives=dict(...)`` replaces the named
    objectives, including a whole ``loss_weights`` table). The tests state everything that determines
    a data stream, so the goldens do not move when a shipped config changes its seed or batch.
    """
    from wac.config.io import read_config
    from wac.config.pretrain import parse_config

    payload = read_config(ROOT / "configs/stage1" / base)
    payload["paths"].update(dataset=str(fixture.dataset), cache=str(fixture.cache))
    for name, values in sections.items():
        payload[name].update(values)
    return parse_config(payload)


def reader(config, variant):
    from wac.dataloader import build_dataset
    from wac.dataloader.dexjoco import MixedDexJoCoDataset, PairedMixedDexJoCoDataset
    from wac.dataloader.robotwin import PairedRoboTwinDataset
    robotwin = config.data.dataset_profile == "robotwin50"
    paired = robotwin or variant.startswith("paired_")
    gaussian = variant.endswith("gaussian")
    if paired and gaussian:
        return build_dataset(config)
    cls = PairedRoboTwinDataset if robotwin else PairedMixedDexJoCoDataset if paired else MixedDexJoCoDataset
    p = config.paths
    dataset = cls(str(p.dataset), cache_dir=str(p.cache), stats_path=str(p.dataset / "meta/stats.json"),
                  context_tokens=config.data.context_tokens, reward_smoothing=GAUSSIAN if gaussian else None)
    dataset.open()
    return dataset


class Bench:
    """Exercise the paired training loader and compare it to the underlying frame reader."""

    def __init__(self, fixture, base, settings):
        self.fixture, self.base, self.settings = fixture, base, settings
        self._datasets = {}

    def dataset(self, variant: str):
        if variant not in self._datasets:
            config = train_config(self.base, self.fixture, **self.settings)
            self._datasets[variant] = reader(config, variant)
        return self._datasets[variant]

    def sampler(self, variant: str, *, seed: int, gpus: int, microbatch: int, global_batch: int, **data):
        from wac.dataloader import build_sampler
        from wac.dataloader.sampling import TerminalFrameSampler
        config = train_config(self.base, self.fixture, data={**self.settings["data"], **data},
                              optimization=dict(seed=seed, gpus=list(range(gpus)), microbatch=microbatch,
                                                global_batch=global_batch))
        if self.base == "dexjoco.json" and not variant.startswith("paired_"):
            return TerminalFrameSampler(self.dataset(variant), seed=seed, global_batch=global_batch, **data)
        return build_sampler(config, self.dataset(variant), ranks=gpus)

    def index(self, episode: int, frame: int) -> int:
        """Flat dataset index of a frame of an episode."""
        return self.fixture.starts[episode] + frame


# ---------------------------------------------------------------------------------------- fingerprints
ROW_FACTS = ("reward_target", "cont", "reward_raw", "steps_to_endpoint", "steps_to_completion", "td_anchor", "pair_id",
             "pair_endpoint_frame")


def tensor_bytes(value: torch.Tensor) -> bytes:
    value = value.detach().cpu().contiguous().reshape(-1)
    return value.view(torch.uint8).numpy().tobytes()              # exact bits (little-endian hosts)


def describe(value: torch.Tensor) -> str:
    return f"{str(value.dtype).removeprefix('torch.')}{list(value.shape)}"


def row_schema(row: dict) -> list[str]:
    """Keys in row order with dtype and shape."""
    return [f"{key}: {describe(value)}" for key, value in row.items()]


def row_digest(row: dict) -> str:
    """Digest of every key, dtype, shape and bit of a row (independent of key order)."""
    digest = hashlib.sha256()
    for key in sorted(row):
        digest.update(f"{key}:{describe(row[key])}:".encode())
        digest.update(tensor_bytes(row[key]))
    return digest.hexdigest()[:20]


def key_digests(row: dict) -> dict[str, str]:
    """Per-key digests, printed when a row digest changes to show which tensor moved."""
    return {key: hashlib.sha256(tensor_bytes(value)).hexdigest()[:12] for key, value in row.items()}


def row_summary(row: dict) -> dict:
    """The golden record of a row: exact digest plus its readable facts (labels, pair role, valid actions)."""
    summary = {"digest": row_digest(row), "valid_actions": int(row["action_valid_mask"].sum())}
    summary.update({key: row[key].tolist() for key in ROW_FACTS if key in row})
    return summary


def plain_index(index):
    """Sampler entries as JSON values: a frame id, or ``[anchor, successor]`` for a paired row."""
    return index if isinstance(index, int) else [index.anchor, int(index.successor)]


def block_digest(block) -> str:
    return hashlib.sha256(json.dumps([plain_index(index) for index in block]).encode()).hexdigest()[:20]


def stream_summary(sampler, steps) -> dict:
    """Golden record of a sampler: sizes, the head of its first block and a digest per pinned step."""
    first = sampler.block(steps[0])
    return {"block_size": sampler.block_size, "blocks_per_epoch": getattr(sampler, "blocks_per_epoch", None),
            "head": [plain_index(index) for index in first[:6]],
            "blocks": {step: block_digest(sampler.block(step)) for step in steps}}


# ---------------------------------------------------------------------------------------- independent oracles
def assert_same(row: dict, expected: dict) -> None:
    """Every expected tensor is in the row with the same dtype and values."""
    for key, value in expected.items():
        assert row[key].dtype == value.dtype and torch.equal(row[key], value), key


def zscore(value: np.ndarray, block: dict) -> np.ndarray:
    """The simulation normalization: ``clip((x - mean) / (std + 1e-8), -5, 5)`` in float32."""
    mean, std = (np.asarray(block[name], np.float32) for name in ("mean", "std"))
    return np.clip((value - mean) / (std + 1e-8), -5.0, 5.0)


def gaussian_reward(frame: int, length: int) -> float:
    """Independent frame label for a successful trajectory, including the window boundary."""
    remaining = length - 1 - frame
    return math.exp(-remaining ** 2 / 512.) if remaining <= 48 else 0.0


def check_pair_observations(anchor: dict, successor: dict) -> None:
    """Check that the successor row is exactly the future observation of the anchor row."""
    if (int(anchor["episode_id"]) != int(successor["episode_id"])
            or not torch.equal(anchor["future_state"], successor["state"])
            or not torch.equal(anchor["future_latents"], successor["current_latents"])):
        raise ValueError("Pair crosses an episode or mismatches the certified endpoint")
