"""RoboTwin frames for adaptation and RL: expert demonstrations and policy rollouts.

Both sources serve frame rows of native 14-D joints with the layout of :mod:`wac.dataloader.robotwin`
(image profile ``g3``, 16-step chunks, language context cropped to 128 tokens):

* **expert** reads the pretraining dataset: ``meta/manifest.json`` and one ``qpos`` file per
  demonstration; the action of a frame is the next observed joint position. Every demonstration
  is a success and is imitated (``action_loss_mask = 1``).
* **rollouts** read ``<metadata>/manifest.json``, whose episodes name an ``.npz`` with the recorded
  ``states [N, 14]`` and commanded ``action_targets [N - 1, 14]`` and a language cache file, and
  carry the outcome ``success``. Rollouts are not imitated; a failed rollout never terminates.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from wac.dataloader.base import FeatureNormalizer, lru_get, read_json
from wac.dataloader.cache import episode_cache_path, episode_language_context_path, read_language_context
from wac.dataloader.images import load_image_cache
from wac.dataloader.rewards import HORIZON

JOINTS, IMAGE_TOKENS, CONTEXT_TOKENS = 14, 288, 128
IMAGE_PROFILE = "g3"


class RoboTwinFrames:
    """One row per frame of the expert demonstrations (``expert=True``) or of policy rollouts.

    ``tasks`` / ``task_ids`` come from the manifest's task list; rollouts also expose
    ``stage2_verified_outcomes``, the recorded success of every episode.
    """

    image_profile = IMAGE_PROFILE

    def __init__(self, root: str | Path, cache: str | Path, stats: str | Path, *, expert: bool,
                 text_cache: str | Path | None = None, metadata: str | Path | None = None) -> None:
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
        endpoint = min(frame + HORIZON, last)
        steps = frame + np.arange(HORIZON)
        states, actions = lru_get(self._vectors, episode, 8, lambda: self._states_and_actions(record))
        image_path = episode_cache_path(self.cache_dir, record.episode_id)
        latents = lru_get(self._images, image_path, 4,
                          lambda: load_image_cache(image_path, record.length, profile=self.image_profile))
        text_path = (episode_language_context_path(self.text_cache, record.episode_id) if self.expert
                     else self.cache_dir / record.text_path)
        context, context_mask = lru_get(self._texts, text_path, 8,
                                        lambda: read_language_context(text_path, CONTEXT_TOKENS))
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
            action_imitation_mask=torch.full((len(steps),), self.expert, dtype=torch.bool),
            state_dim_mask=torch.ones(JOINTS, dtype=torch.bool), action_dim_mask=torch.ones(JOINTS, dtype=torch.bool),
            image_token_mask=torch.ones(IMAGE_TOKENS, dtype=torch.bool),
            action_loss_mask=torch.tensor(float(self.expert)), cont_loss_mask=torch.tensor(1.),
            is_play=torch.tensor(not self.expert),
            reward_target=torch.tensor([float(success and frame == last)]),
            cont=torch.tensor([float(not (success and frame == last))]),
            chunk_horizon=torch.tensor(HORIZON), world_horizon=torch.tensor(HORIZON),
            task_id=torch.tensor(self.task_ids[record.task]), episode_id=torch.tensor(episode),
            frame_index=torch.tensor(frame))


def robotwin_sources(base, *, eval_dataset, eval_cache, dataset_meta, expert_text_cache, include_tasks=None):
    """Expert demonstrations and policy rollouts as frame sources, optionally restricted to some tasks.

    ``base`` is the pretraining config (its dataset and cache are the expert's); ``eval_dataset`` /
    ``eval_cache`` / ``dataset_meta`` locate the rollouts, their caches and their index.
    """
    paths = base.paths
    stats = str(paths.dataset / "meta/stats.json")
    expert = RoboTwinFrames(str(paths.dataset), str(paths.cache), stats, expert=True, text_cache=str(expert_text_cache))
    evaluation = RoboTwinFrames(str(eval_dataset), str(eval_cache), stats, expert=False, metadata=str(dataset_meta))
    if include_tasks:
        from wac.dataloader.task_selection import TaskSelection
        expert, evaluation = TaskSelection(expert, include_tasks), TaskSelection(evaluation, include_tasks)
    return expert, evaluation
