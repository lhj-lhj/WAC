"""DexJoCo mixed dataset: single-arm and bimanual tasks in one bimanual layout (profile ``dexjoco_mixed8``).

The expert dataset is a view over the official LeRobot v3 release; raw files are never changed.
``meta/manifest.json`` binds each episode to a row interval of a source parquet file, ``labels/``
holds the per-episode reward / continuation labels and ``meta/stats.json`` the z-score statistics.

Layout of a row (44-D action, 46-D state, three camera views):

* **action** = right arm 22, then left arm 22 (the official order); per arm TCP xyz 3, rotation
  vector 3 and 16 hand joints, all absolute targets.
* **state** = right arm 23, then left arm 23; per arm TCP pose 7 (xyz + quaternion wxyz) and 16
  hand joints. Official bimanual files store ``[right pose, left pose, right hand, left hand]``;
  :func:`canonical_state` reorders them.
* **images** = three separately encoded 256x256 views of 256 tokens each: primary, right wrist,
  left wrist (image profile ``dexjoco_mixed_rgb3``).

A single-arm task fills the right-arm half and the first two views. Its left-arm coordinates and
left-wrist tokens are zero *after* normalization / encoding and are flagged by ``state_dim_mask``,
``action_dim_mask`` and ``image_token_mask``.

**Task ids.** Episode task IDs follow the eight-task manifest order in TASKS.
The prepared statistics file can describe a larger source dataset. Use its stored
normalization unchanged and validate episode names separately.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from wac.dataloader import DEFAULT_CHUNK_HORIZON, WORLD_HORIZON
from wac.dataloader.base import FeatureNormalizer, SimulationDataset, lru_get, read_json
from wac.dataloader.cache import read_language_context
from wac.dataloader.images import load_image_cache
from wac.dataloader.paired import PairedRows
from wac.dataloader.rewards import label_reward

TASKS = ("click_mouse", "fold_glasses", "hammer_nail", "pick_bucket", "water_plant",
         "bimanual_hanoi", "bimanual_microwave_cook", "bimanual_photograph")
IMAGE_PROFILE = "dexjoco_mixed_rgb3"
STATE_DIM, ACTION_DIM, IMAGE_TOKENS = 46, 44, 768          # bimanual layout; a single arm / two views use half / 512
SOURCE_COLUMNS = ["observation.state", "action", "frame_index", "episode_index"]


# ---------------------------------------------------------------------------------------------- layout
def dual(task: str) -> bool:
    """Whether ``task`` is bimanual. Tasks outside the eight-task list are rejected."""
    if task not in TASKS:
        raise ValueError(f"Unadmitted task: {task}")
    return task.startswith("bimanual_")


def feature_masks(task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks ``(state [46], action [44], image tokens [768])`` of what the task's robot has."""
    bimanual = dual(task)
    return (np.arange(STATE_DIM) < (STATE_DIM if bimanual else STATE_DIM // 2),
            np.arange(ACTION_DIM) < (ACTION_DIM if bimanual else ACTION_DIM // 2),
            np.arange(IMAGE_TOKENS) < (IMAGE_TOKENS if bimanual else 512))


def canonical_state(state, task: str) -> np.ndarray:
    """Official proprioception ``[..., 23 | 46]`` as ``[..., 46]``: right (pose 7, hand 16), left (pose 7, hand 16)."""
    state = np.asarray(state, dtype=np.float32)
    width = STATE_DIM if dual(task) else STATE_DIM // 2
    if state.shape[-1] != width or not np.isfinite(state).all():
        raise ValueError("Invalid native proprioception")
    if dual(task):
        return np.concatenate((state[..., :7], state[..., 14:30], state[..., 7:14], state[..., 30:46]), -1)
    return np.concatenate((state, np.zeros_like(state)), -1)


def canonical_action(action, task: str) -> np.ndarray:
    """Official actions ``[..., 22 | 44]`` as ``[..., 44]``: right arm 22, left arm 22 (zeros if absent)."""
    action = np.asarray(action, dtype=np.float32)
    width = ACTION_DIM if dual(task) else ACTION_DIM // 2
    if action.shape[-1] != width or not np.isfinite(action).all():
        raise ValueError("Invalid official rotvec actions")
    return action if dual(task) else np.concatenate((action, np.zeros_like(action)), -1)


def cameras(task: str, *, randomized: bool = False) -> dict[str, str]:
    """View role -> official camera of the task, in the order the views are encoded."""
    if dual(task):
        return {"primary": "random_camera" if randomized else "ego", "wrist": "wrist_right", "wrist_left": "wrist_left"}
    # Randomization replaces front/ego only. Click mouse always uses the right eye.
    front = "random_camera" if randomized else "front"
    return {"primary": "ego_right" if task == "click_mouse" else front, "wrist": "wrist"}


# ---------------------------------------------------------------------------------------------- manifest
@dataclass(frozen=True)
class Episode:
    """One manifest entry: an expert episode and where its source rows, videos and labels live."""
    episode_id: int
    task: str
    source_parquet: Path
    source_row_start: int
    source_row_stop: int
    source_episode_index: int
    source_videos: dict
    length: int
    reward_path: Path
    instruction: str


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def episode_from_row(root: Path, row: dict) -> Episode:
    return Episode(row["episode_id"], row["task"], _resolve(root, row["source_parquet"]),
                   row["source_row_start"], row["source_row_stop"], row["source_episode_index"],
                   row["source_videos"], row["length"], _resolve(root, row["reward_path"]), row["instruction"])


def discover_episodes(root: str | Path) -> list[Episode]:
    """The episodes of ``meta/manifest.json`` in manifest order.

    Each must be of a known task, have at least two observations (one transition) and a source
    row interval of exactly its length.
    """
    root = Path(root)
    path = root / "meta/manifest.json"
    try:
        records = [episode_from_row(root, row) for row in read_json(path)["episodes"]]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Malformed episode entry in {path}: {error!r}") from error
    for record in records:
        dual(record.task)
        if record.length < 2 or record.source_row_stop - record.source_row_start != record.length:
            raise ValueError(f"Episode {record.episode_id} of {path}: source rows "
                             f"[{record.source_row_start}, {record.source_row_stop}) do not hold its "
                             f"{record.length} frames (at least 2)")
    return records


def load_episode_labels(record: Episode) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame ``(reward, cont)`` of an expert episode.

    Expert demonstrations are labelled as successes at their last frame -- reward 1 and
    continuation 0 there, 0 and 1 before -- and every consumer relies on that.
    """
    path = record.reward_path
    try:
        with np.load(path, allow_pickle=False) as payload:
            reward = np.asarray(payload["reward"], dtype=np.float32)
            cont = np.asarray(payload["cont"], dtype=np.float32)
    except FileNotFoundError:
        raise
    except Exception as error:
        raise ValueError(f"Unreadable reward / continuation labels: {path}") from error
    terminal = np.zeros(record.length, dtype=np.float32)
    terminal[-1] = 1
    if (reward.shape != (record.length,) or cont.shape != (record.length,)
            or not np.array_equal(reward, terminal) or not np.array_equal(cont, 1 - terminal)):
        raise ValueError(f"Labels of a {record.length}-frame expert episode must be reward 1 / cont 0 "
                         f"on the last frame only: {path}")
    return reward, cont


def vectors(record: Episode, cache: OrderedDict) -> tuple[np.ndarray, np.ndarray]:
    """Canonical ``(state [length, 46], action [length, 44])`` of an episode from its source rows.

    Only the non-privileged ``observation.state`` and ``action`` columns are read. ``cache`` keeps
    the most recently used source tables, which hold many episodes each.
    """
    import pandas as pd

    table = lru_get(cache, record.source_parquet, 8,
                    lambda: pd.read_parquet(record.source_parquet, columns=SOURCE_COLUMNS))
    rows = table.iloc[record.source_row_start:record.source_row_stop]
    if (len(rows) != record.length or not np.array_equal(rows.frame_index, np.arange(record.length))
            or not np.all(rows.episode_index == record.source_episode_index)):
        raise ValueError("Source alignment changed")
    return (canonical_state(np.stack(rows["observation.state"]), record.task),
            canonical_action(np.stack(rows.action), record.task))


class MixedNormalizer(FeatureNormalizer):
    """Z-score statistics of the mixed layout, read from ``meta/stats.json``."""

    @classmethod
    def from_stats(cls, path: str | Path) -> "MixedNormalizer":
        return cls.from_moments(read_json(path), state_dim=STATE_DIM, action_dim=ACTION_DIM)


# ---------------------------------------------------------------------------------------------- datasets
class MixedDexJoCoDataset(SimulationDataset):
    """One row per expert frame, indexed by a flat frame id.

    For frame ``t`` of an episode with ``N`` observations (``last = N - 1``):

    * ``state`` / ``current_latents`` are observation ``t``; ``future_state`` / ``future_latents``
      are observation ``min(t + 16, last)``.
    * ``action[k]`` is the command recorded at frame ``min(t + k, last - 1)`` and is valid iff
      ``t + k < last``. The command of the last frame is never used, because the observation it
      leads to was not recorded; the last frame itself is a row without any valid action.
    * ``reward_target`` / ``cont`` are the labels of frame ``t`` (1 / 0 on the last frame), or the
      derived reward target when ``reward_smoothing`` is set.
    """

    image_profile = IMAGE_PROFILE
    state_dim, action_dim = STATE_DIM, ACTION_DIM

    def __init__(self, data_path: str | Path, **options) -> None:
        super().__init__(data_path, **options)
        self._labels: list[tuple[np.ndarray, np.ndarray]] = []     # per episode: (reward, cont) per frame
        self._source_cache: OrderedDict = OrderedDict()            # source parquet tables

    def _build_index(self) -> None:
        records = discover_episodes(self.data_path)
        self._labels = [load_episode_labels(record) for record in records]
        self._load_statistics()
        self._task_ids = {task: index for index, task in enumerate(TASKS)}
        self._index_episodes(records)

    def close(self) -> None:
        super().close()
        self._source_cache.clear()

    def _get_data(self, index: int) -> dict[str, Tensor]:
        self.open()
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode, frame = self._locate(index)
        record = self.records[episode]
        last = record.length - 1
        endpoint = min(frame + WORLD_HORIZON, last)
        steps = frame + np.arange(self.chunk_horizon)
        state, action = lru_get(self._vectors_cache, episode, 8, lambda: vectors(record, self._source_cache))
        state_mask, action_mask, image_mask = feature_masks(record.task)
        normalizer = self._normalizer
        latents = self._latents(record)
        context, context_mask = self._context(record)
        reward, cont = self._labels[episode]
        row = dict(
            context=context, context_mask=context_mask,
            current_latents=latents[frame], future_latents=latents[endpoint],
            state=torch.from_numpy((normalizer.normalize_state(state[frame]) * state_mask).copy()),
            future_state=torch.from_numpy((normalizer.normalize_state(state[endpoint]) * state_mask).copy()),
            action=torch.from_numpy(
                (normalizer.normalize_action(action[np.minimum(steps, last - 1)]) * action_mask).copy()),
            action_valid_mask=torch.from_numpy(steps < last),
            state_dim_mask=torch.from_numpy(state_mask), action_dim_mask=torch.from_numpy(action_mask),
            image_token_mask=torch.from_numpy(image_mask),
            action_loss_mask=torch.tensor(1.), cont_loss_mask=torch.tensor(1.), is_play=torch.tensor(False),
            reward_target=torch.tensor([reward[frame]]), cont=torch.tensor([cont[frame]]),
            chunk_horizon=torch.tensor(self.chunk_horizon), world_horizon=torch.tensor(WORLD_HORIZON),
            task_id=torch.tensor(self._task_ids[record.task]), episode_id=torch.tensor(episode),
            frame_index=torch.tensor(frame))
        if self.reward_smoothing is not None:
            label_reward(row, frame, int(record.length), True, smoothing=self.reward_smoothing)
        return row


class PairedMixedDexJoCoDataset(PairedRows, MixedDexJoCoDataset):
    """The same frames as ``[anchor, successor]`` pair members, indexed by :class:`~wac.dataloader.paired.PairIndex`."""


class DexJoCoRolloutDataset(torch.utils.data.Dataset):
    """Read recorded frames and outcomes from DATASET_COMPLETE.json and each trajectory.npz.

    A rollout has N observations and N - 1 actions. Failed final states remain valid
    TD endpoints. Recorded controls condition the world model without imitation.
    """

    image_profile = IMAGE_PROFILE

    def __init__(self, root: str | Path, *, stats_path: str | Path, chunk_horizon: int = DEFAULT_CHUNK_HORIZON,
                 context_tokens: int | None = None) -> None:
        self.chunk_horizon = chunk_horizon
        self.root = Path(root)
        self.stats_path = str(stats_path)
        self.cache_dir = self.root / "cache"
        self.context_tokens = context_tokens
        self.records: list = []
        self.stage2_verified_outcomes: list[bool] = []
        self._cache: OrderedDict = OrderedDict()

    def open(self) -> None:
        if self.records:
            return
        path = self.root / "DATASET_COMPLETE.json"
        try:
            records = [SimpleNamespace(**row, attempt=(self.root / row["final"]).parent)
                       for row in read_json(path)["episodes"]]
            malformed = [record.episode_id for position, record in enumerate(records)
                         if record.episode_id != position or type(record.success) is not bool or record.length < 2]
            for record in records:
                dual(record.task)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Malformed rollout entry in {path}: {error!r}") from error
        if malformed or not records:
            raise ValueError(f"Rollouts of {path} need episode_id = position, a boolean success and at least two "
                             f"frames; first offending ids: {malformed[:5]}")
        self.normalizer = MixedNormalizer.from_stats(self.stats_path)
        lengths = np.array([record.length for record in records])
        self.episode_stops = np.cumsum(lengths)
        self.episode_starts = self.episode_stops - lengths
        self.stage2_verified_outcomes = [record.success for record in records]
        self.records = records

    @property
    def normalization_stats(self) -> dict[str, dict]:
        self.open()
        return {"default": self.normalizer.payload}

    def __len__(self) -> int:
        self.open()
        return int(self.episode_stops[-1])

    def _episode(self, record) -> tuple:
        """Canonical state / action, labels, latents and language context of one rollout."""
        path = record.attempt / "trajectory.npz"
        try:
            with np.load(path, allow_pickle=False) as payload:
                state, action, reward, cont = [payload[key] for key in ("state", "action", "reward", "cont")]
        except FileNotFoundError:
            raise
        except Exception as error:
            raise ValueError(f"Unreadable trajectory: {path}") from error
        length, bimanual = record.length, dual(record.task)
        if (state.shape != (length, STATE_DIM if bimanual else STATE_DIM // 2)
                or action.shape != (length - 1, ACTION_DIM if bimanual else ACTION_DIM // 2)
                or reward.shape != (length,) or cont.shape != (length,)):
            raise ValueError(f"Trajectory {path}: {length} frames of {record.task} cannot have state "
                             f"{list(state.shape)}, action {list(action.shape)}, reward {list(reward.shape)}")
        continues = np.ones(length)
        continues[-1] = 0 if record.success else 1
        if not np.array_equal(cont, continues) or reward[0] != 0 or not np.isin(reward, [0, 1]).all():
            raise ValueError(f"Trajectory {path}: reward / continuation contradict the recorded outcome")
        latents = load_image_cache(self.cache_dir / "images" / f"episode_{record.episode_id:06d}.pt", length,
                                   profile=self.image_profile)
        context = read_language_context(self.cache_dir / "text" / f"episode_{record.episode_id:06d}.pt",
                                        self.context_tokens)
        return canonical_state(state, record.task), canonical_action(action, record.task), reward, cont, latents, context

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        self.open()
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.episode_stops, index)
        record = self.records[episode]
        frame = int(index - self.episode_starts[episode])
        last = record.length - 1
        endpoint = min(frame + WORLD_HORIZON, last)
        steps = frame + np.arange(self.chunk_horizon)
        state, action, reward, cont, latents, (context, context_mask) = lru_get(
            self._cache, episode, 4, lambda: self._episode(record))
        state_mask, action_mask, image_mask = feature_masks(record.task)
        normalizer = self.normalizer
        return dict(
            context=context, context_mask=context_mask,
            current_latents=latents[frame], future_latents=latents[endpoint],
            state=torch.from_numpy((normalizer.normalize_state(state[frame]) * state_mask).copy()),
            future_state=torch.from_numpy((normalizer.normalize_state(state[endpoint]) * state_mask).copy()),
            action=torch.from_numpy(
                (normalizer.normalize_action(action[np.minimum(steps, last - 1)]) * action_mask).copy()),
            action_dim_mask=torch.from_numpy(action_mask), state_dim_mask=torch.from_numpy(state_mask),
            image_token_mask=torch.from_numpy(image_mask), action_valid_mask=torch.from_numpy(steps < last),
            action_loss_mask=torch.tensor(0.), cont_loss_mask=torch.tensor(1.), is_play=torch.tensor(False),
            reward_target=torch.tensor([reward[frame]]), cont=torch.tensor([cont[frame]]),
            chunk_horizon=torch.tensor(self.chunk_horizon), world_horizon=torch.tensor(WORLD_HORIZON),
            task_id=torch.tensor(TASKS.index(record.task)), episode_id=torch.tensor(episode),
            frame_index=torch.tensor(frame))
