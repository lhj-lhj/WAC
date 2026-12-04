"""DexJoCo policy rollouts recorded by the official evaluator, as frame rows.

A collection directory holds ``DATASET_COMPLETE.json`` -- the recorded cases with their outcome
(``success``), length and the location of their ``FINAL.json`` -- one ``trajectory.npz`` next to
each ``FINAL.json``, and ``cache/`` with the latent and language caches by episode id. A
collection that merges several evaluation runs has the same layout: its episode list already
carries the merged ids and paths.

Rows have the layout of the expert rows of :mod:`wac.dataloader.dexjoco` (same canonical state and
action order, statistics, masks and episode-end alignment), with these differences:

* a trajectory of ``N`` observations stores ``N - 1`` actions, one per transition;
* ``reward_target`` / ``cont`` are the simulator's labels: a successful rollout ends with
  ``cont = 0`` at its last frame, a failed one keeps ``cont = 1`` everywhere;
* rollouts are never imitated: ``action_loss_mask = 0``.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from wac.dataloader.base import lru_get, read_json
from wac.dataloader.cache import read_language_context
from wac.dataloader.dexjoco import (
    ACTION_DIM, IMAGE_PROFILE, LEGACY_TASKS, STATE_DIM, MixedNormalizer, canonical_action, canonical_state, dual,
    feature_masks,
)
from wac.dataloader.images import load_image_cache
from wac.dataloader.rewards import HORIZON


class DexJoCoRolloutDataset(torch.utils.data.Dataset):
    """One row per recorded frame, indexed by a flat frame id; ``stage2_verified_outcomes`` per episode."""

    image_profile = IMAGE_PROFILE

    def __init__(self, root: str | Path, *, stats_path: str | Path, context_tokens: int | None = None) -> None:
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
        endpoint = min(frame + HORIZON, last)
        steps = frame + np.arange(HORIZON)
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
            chunk_horizon=torch.tensor(HORIZON), world_horizon=torch.tensor(HORIZON),
            task_id=torch.tensor(LEGACY_TASKS.index(record.task)), episode_id=torch.tensor(episode),
            frame_index=torch.tensor(frame))
