"""RoboTwin 2.0 dataset: 50 tasks of native 14-D joint positions (profile ``robotwin50``).

The index ``meta/manifest.json`` lists the tasks and the demonstrations (27500 in the released
dataset: 550 per task, 500 with randomized scenes and 50 clean ones), each with one ``.npy`` of
observed joint positions ``qpos [length, 14]``. Raw downloads are never changed.

For frame ``t`` of a demonstration with ``N`` observations (``last = N - 1``):

* ``state`` / ``current_latents`` are observation ``t``; ``future_state`` / ``future_latents``
  are observation ``min(t + 16, last)``.
* ``action[k] = qpos[min(t + k + 1, last)]``: the absolute joint position observed one step later,
  valid iff ``t + k < last``. RoboTwin records measured joints, not separately commanded ones, so
  the next observed waypoint is the action; state and action use their own statistics.
* every demonstration succeeds at its last observation: ``reward = 1, cont = 0`` there.

Images are the three RoboTwin cameras composed into one 288x256 canvas (image profile ``g3``,
18x16 = 288 tokens). The robot has every dimension and view, so all padding masks are True.
Training reads the demonstrations as pairs (:class:`PairedRoboTwinDataset`).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from wac.dataloader.base import SimulationDataset, lru_get, read_json
from wac.dataloader.paired import PairedRows
from wac.dataloader.rewards import HORIZON, label_reward
from wac.dataloader.samplers import PairedTerminalFrameSampler

JOINTS, IMAGE_TOKENS = 14, 288


class RoboTwinDataset(SimulationDataset):
    """One row per demonstration frame, indexed by a flat frame id."""

    image_profile = "g3"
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
        endpoint = min(frame + HORIZON, last)
        steps = frame + np.arange(HORIZON)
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
            action_imitation_mask=torch.ones(len(steps), dtype=torch.bool),
            state_dim_mask=torch.ones(JOINTS, dtype=torch.bool), action_dim_mask=torch.ones(JOINTS, dtype=torch.bool),
            image_token_mask=torch.ones(IMAGE_TOKENS, dtype=torch.bool),
            action_loss_mask=torch.tensor(1.), cont_loss_mask=torch.tensor(1.), is_play=torch.tensor(False),
            reward_target=torch.tensor([float(frame == last)]), cont=torch.tensor([float(frame != last)]),
            chunk_horizon=torch.tensor(HORIZON), world_horizon=torch.tensor(HORIZON),
            task_id=torch.tensor(self._task_ids[record.task]), episode_id=torch.tensor(episode),
            frame_index=torch.tensor(frame))
        label_reward(row, frame, record.length, True, smoothing=self.reward_smoothing,
                     aggregation=self.reward_aggregation)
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
