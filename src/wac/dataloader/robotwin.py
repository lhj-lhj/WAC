"""RoboTwin 2.0 dataset: 50 tasks of native 14-D joint positions (profile ``robotwin50``).

The index ``meta/manifest.json`` lists tasks and demonstrations, each with one NumPy array of
observed joint positions ``qpos [length, 14]``. Raw downloads are never changed.

For frame ``t`` of a demonstration with ``N`` observations (``last = N - 1``):

* ``state`` / ``current_latents`` are observation ``t``; ``future_state`` / ``future_latents``
  are observation ``min(t + 16, last)``.
* ``action[k] = qpos[min(t + k + 1, last)]``: the absolute joint position observed one step later,
  valid iff ``t + k < last``. RoboTwin records measured joints, not separately commanded ones, so
  the next observed waypoint is the action; state and action use their own statistics.
* every demonstration succeeds at its last observation: ``reward = 1, cont = 0`` there.

Images are the three RoboTwin cameras composed into one 288x256 canvas (image profile ``g3``,
18x16 = 288 tokens). The robot has every dimension and view, so all dimension and image masks are True.
Training reads the demonstrations as pairs (:class:`PairedRoboTwinDataset`).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from wac.dataloader import DEFAULT_CHUNK_HORIZON, WORLD_HORIZON
from wac.dataloader.base import FeatureNormalizer, SimulationDataset, lru_get, read_json
from wac.dataloader.cache import episode_cache_path, episode_language_context_path, read_language_context
from wac.dataloader.images import load_image_cache
from wac.dataloader.paired import PairedRows
from wac.dataloader.rewards import label_reward
from wac.dataloader.sampling import PairedTerminalFrameSampler

JOINTS, IMAGE_TOKENS = 14, 288
IMAGE_PROFILE = "g3"


def _expert_mask(steps, last):
    """Imitate every recorded waypoint. Teach a terminal hold only within the executed prefix."""
    return torch.from_numpy((steps < last) | (steps < steps[0] + WORLD_HORIZON))


class RoboTwinDataset(SimulationDataset):
    """One row per demonstration frame, indexed by a flat frame id."""

    image_profile = IMAGE_PROFILE
    state_dim = action_dim = JOINTS

    def _build_index(self) -> None:
        path = Path(self.data_path) / "meta/manifest.json"
        manifest = read_json(path)
        try:
            tasks = list(manifest["tasks"])
            records = [SimpleNamespace(**row) for row in manifest["episodes"]]
            episodes_of: dict[str, list[int]] = {task: [] for task in tasks}
            for episode, record in enumerate(records):
                episodes_of[record.task].append(episode)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Malformed RoboTwin manifest {path}: {error!r}") from error
        self._load_statistics()
        # task_id is the position in the manifest's task list; the sampler draws from task_episodes.
        self._task_ids = {task: index for index, task in enumerate(tasks)}
        self.task_episodes = {task: np.array(episodes) for task, episodes in episodes_of.items()}
        self._index_episodes(records)

    def _joints(self, record) -> np.ndarray:
        """Memory-mapped joint positions ``[length, 14]`` of a demonstration."""
        try:
            qpos = np.load(Path(self.data_path) / record.qpos_path, mmap_mode="r")
        except FileNotFoundError:
            raise
        except Exception as error:
            raise ValueError(f"Unreadable joint positions: {record.qpos_path}") from error
        if qpos.shape != (record.length, JOINTS):
            raise ValueError(f"Joint positions {record.qpos_path}: expected [{record.length}, {JOINTS}], "
                             f"got {list(qpos.shape)}")
        return qpos

    def _get_data(self, index: int) -> dict[str, Tensor]:
        self.open()
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode, frame = self._locate(index)
        record = self.records[episode]
        last = record.length - 1
        endpoint = min(frame + WORLD_HORIZON, last)
        steps = frame + np.arange(self.chunk_horizon)
        qpos = lru_get(self._vectors_cache, episode, 8, lambda: self._joints(record))
        latents = self._latents(record)
        context, context_mask = self._context(record)
        normalizer = self._normalizer
        row = dict(
            context=context, context_mask=context_mask,
            current_latents=latents[frame], future_latents=latents[endpoint],
            state=torch.from_numpy(normalizer.normalize_state(qpos[frame]).copy()),
            future_state=torch.from_numpy(normalizer.normalize_state(qpos[endpoint]).copy()),
            action=torch.from_numpy(normalizer.normalize_action(qpos[np.minimum(steps + 1, last)]).copy()),
            action_valid_mask=torch.from_numpy(steps < last),
            action_imitation_mask=_expert_mask(steps, last),
            state_dim_mask=torch.ones(JOINTS, dtype=torch.bool), action_dim_mask=torch.ones(JOINTS, dtype=torch.bool),
            image_token_mask=torch.ones(IMAGE_TOKENS, dtype=torch.bool),
            action_loss_mask=torch.tensor(1.), cont_loss_mask=torch.tensor(1.), is_play=torch.tensor(False),
            reward_target=torch.tensor([float(frame == last)]), cont=torch.tensor([float(frame != last)]),
            chunk_horizon=torch.tensor(self.chunk_horizon), world_horizon=torch.tensor(WORLD_HORIZON),
            task_id=torch.tensor(self._task_ids[record.task]), episode_id=torch.tensor(episode),
            frame_index=torch.tensor(frame))
        label_reward(row, frame, record.length, True, smoothing=self.reward_smoothing)
        return row


class PairedRoboTwinDataset(PairedRows, RoboTwinDataset):
    """The same frames as ``[anchor, successor]`` pair members, indexed by :class:`~wac.dataloader.paired.PairIndex`."""


class RoboTwinPairSampler(PairedTerminalFrameSampler):
    """Anchors drawn task-uniformly: a uniform task, a uniform demonstration of it, a uniform frame.

    Demonstration lengths and counts differ a lot between tasks, so frames are not drawn uniformly
    over the dataset. The first ``quota`` anchors of each block are the last frame of their
    demonstration instead of a uniform frame.
    """

    def anchors(self, generator: torch.Generator) -> list[int]:
        tasks = tuple(sorted(self.dataset.task_episodes))

        def draw(count: int) -> int:
            return int(torch.randint(count, (1,), generator=generator))
        anchors = []
        for pair in range(self.block_size // 2):
            episodes = self.dataset.task_episodes[tasks[draw(len(tasks))]]
            episode = int(episodes[draw(len(episodes))])
            length = self.dataset.records[episode].length
            frame = length - 1 if pair < self.quota else draw(length)
            anchors.append(int(self.dataset.episode_starts[episode]) + frame)
        return anchors


class RoboTwinFrames:
    """One row per frame of the expert demonstrations (``expert=True``) or of policy rollouts.

    ``tasks`` / ``task_ids`` come from the manifest's task list; rollouts also expose
    ``stage2_verified_outcomes``, the recorded success of every episode.
    """

    image_profile = IMAGE_PROFILE

    def __init__(self, root: str | Path, cache: str | Path, stats: str | Path, *, expert: bool,
                 chunk_horizon: int = DEFAULT_CHUNK_HORIZON, context_tokens: int | None = 128,
                 text_cache: str | Path | None = None, metadata: str | Path | None = None) -> None:
        self.chunk_horizon = chunk_horizon
        self.context_tokens = context_tokens
        self.root, self.cache_dir, self.stats_path, self.expert = Path(root), Path(cache), Path(stats), expert
        self.text_cache = Path(text_cache) if text_cache else None        # expert language cache root
        self.metadata = Path(metadata) if metadata else None              # rollout index directory
        self.records: list = []
        self._vectors: OrderedDict = OrderedDict()
        self._images: OrderedDict = OrderedDict()
        self._texts: OrderedDict = OrderedDict()

    def open(self) -> None:
        if self.records:
            return
        path = (self.root / "meta" if self.expert else self.metadata) / "manifest.json"
        manifest = read_json(path)
        try:
            tasks = list(manifest["tasks"])
            records = [SimpleNamespace(**row) for row in manifest["episodes"]]
            task_ids = {task: index for index, task in enumerate(tasks)}
            malformed = [record.episode_id for record in records
                         if record.task not in task_ids or record.length < (1 if self.expert else 2)
                         or not (self.expert or type(record.success) is bool)]
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Malformed RoboTwin manifest {path}: {error!r}") from error
        if malformed or not records:
            raise ValueError(f"RoboTwin manifest {path}: episodes need a listed task, a valid length"
                             f"{'' if self.expert else ' and a boolean success'}; first offending ids: {malformed[:5]}")
        self.normalizer = FeatureNormalizer.from_moments(read_json(self.stats_path), state_dim=JOINTS,
                                                         action_dim=JOINTS)
        if not self.expert:
            self.stage2_verified_outcomes = [record.success for record in records]
        self.tasks, self.task_ids = tasks, task_ids
        lengths = np.array([record.length for record in records])
        self.episode_stops = lengths.cumsum()
        self.episode_starts = self.episode_stops - lengths
        self.records = records

    @property
    def normalization_stats(self) -> dict[str, dict]:
        self.open()
        return {"default": self.normalizer.payload}

    def __len__(self) -> int:
        self.open()
        return int(self.episode_stops[-1])

    def _states_and_actions(self, record) -> tuple[np.ndarray, np.ndarray]:
        """``states [N, 14]`` and one action per transition ``[N - 1, 14]``."""
        path = self.root / (record.qpos_path if self.expert else record.npz_path)
        try:
            if self.expert:
                states = np.load(path, mmap_mode="r")
                actions = states[1:]                          # the next observed joint position
            else:
                with np.load(path, allow_pickle=False) as payload:
                    states, actions = payload["states"].copy(), payload["action_targets"].copy()
        except FileNotFoundError:
            raise
        except Exception as error:
            raise ValueError(f"Unreadable joint trajectory: {path}") from error
        if states.shape != (record.length, JOINTS) or actions.shape != (record.length - 1, JOINTS):
            raise ValueError(f"Joint trajectory {path}: expected states [{record.length}, {JOINTS}] and "
                             f"{record.length - 1} actions, got {list(states.shape)} and {list(actions.shape)}")
        return states, actions

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        self.open()
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.episode_stops, index, side="right"))
        record = self.records[episode]
        frame = int(index - self.episode_starts[episode])
        last = record.length - 1
        endpoint = min(frame + WORLD_HORIZON, last)
        steps = frame + np.arange(self.chunk_horizon)
        states, actions = lru_get(self._vectors, episode, 8, lambda: self._states_and_actions(record))
        image_path = episode_cache_path(self.cache_dir, record.episode_id)
        latents = lru_get(self._images, image_path, 4,
                          lambda: load_image_cache(image_path, record.length, profile=self.image_profile))
        text_path = (episode_language_context_path(self.text_cache, record.episode_id) if self.expert
                     else self.cache_dir / record.text_path)
        context, context_mask = lru_get(self._texts, text_path, 8,
                                        lambda: read_language_context(text_path, self.context_tokens))
        # The terminal-only expert episode has no outgoing command; its hold is still defined.
        targets = states[np.minimum(steps + 1, last)] if self.expert else actions[np.minimum(steps, last - 1)]
        success = self.expert or record.success
        normalizer = self.normalizer
        return dict(
            context=context, context_mask=context_mask,
            current_latents=latents[frame], future_latents=latents[endpoint],
            state=torch.from_numpy(normalizer.normalize_state(states[frame]).copy()),
            future_state=torch.from_numpy(normalizer.normalize_state(states[endpoint]).copy()),
            action=torch.from_numpy(normalizer.normalize_action(targets).copy()),
            action_valid_mask=torch.from_numpy(steps < last),
            action_imitation_mask=_expert_mask(steps, last) & self.expert,
            state_dim_mask=torch.ones(JOINTS, dtype=torch.bool), action_dim_mask=torch.ones(JOINTS, dtype=torch.bool),
            image_token_mask=torch.ones(IMAGE_TOKENS, dtype=torch.bool),
            action_loss_mask=torch.tensor(float(self.expert)), cont_loss_mask=torch.tensor(1.),
            is_play=torch.tensor(not self.expert),
            reward_target=torch.tensor([float(success and frame == last)]),
            cont=torch.tensor([float(not (success and frame == last))]),
            chunk_horizon=torch.tensor(self.chunk_horizon), world_horizon=torch.tensor(WORLD_HORIZON),
            task_id=torch.tensor(self.task_ids[record.task]), episode_id=torch.tensor(episode),
            frame_index=torch.tensor(frame))
