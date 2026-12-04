"""Shared foundations of the Stage1 datasets: the row protocol and cached-episode reading.

Every dataset is map-style and serves one **row** per *current observation* of a recorded episode.
All tensors are already normalized / encoded, and all datasets use the same keys, so the trainer
and the losses are profile independent:

==========================  =========================================================================
``context``, ``context_mask``  language hidden states ``[tokens, 7680]`` (bfloat16) of the instruction and
                               their validity mask, cropped to ``context_tokens``
``current_latents``         AE latents ``[image tokens, 128]`` (bfloat16) of the current observation
``future_latents``          latents of the observation at the end of the world-model chunk
``state``, ``future_state`` normalized proprioception of those two observations
``action``                  normalized action chunk ``[horizon, action_dim]`` starting at the current frame
``action_valid_mask``       ``[horizon]``: False for steps past the end of the episode
``state_dim_mask``, ``action_dim_mask``, ``image_token_mask``
                            False for dimensions / camera tokens the embodiment does not have; the
                            masked values are exactly zero (see :mod:`wac.model.padding`)
``reward_target``, ``cont`` ``[1]`` labels of the *current* observation (never of the future one)
``action_loss_mask``, ``cont_loss_mask``, ``is_play``
                            which losses the row takes part in
``chunk_horizon``, ``world_horizon``, ``task_id``, ``episode_id``, ``frame_index``
                            scalars; ``episode_id`` is the position of the episode in the dataset
==========================  =========================================================================

Reward transforms add ``reward_raw`` / ``reward_window`` / ``reward_frame_target``
(:mod:`wac.dataloader.rewards`) and paired datasets add the pair keys (:mod:`wac.dataloader.paired`).

**Episode ends.** An episode of ``N`` observations has ``N - 1`` transitions. A chunk that starts
near the end is clamped: the future observation is ``min(frame + horizon, N - 1)`` and the action
steps without an observed successor are filled with a real neighbouring action and marked invalid.
The last observation is a legal current frame with no valid action at all.

**Errors.** A dataset reads its files as they are. A missing file raises ``FileNotFoundError``; a
file that cannot be parsed, or whose arrays have the wrong shape, dtype or non-finite values,
raises ``ValueError`` naming the file. Nothing else about the files is verified.

**Normalization.** ``dataset.normalization_stats`` maps a source name (``"default"`` for a single
dataset) to the statistics and parameters that reproduce its normalization; the normalizer can be
rebuilt from that entry alone (``FeatureNormalizer.from_payload`` / ``RecipeNormalizer.from_payload``).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import torch
from torch import Tensor

from wac.dataloader.cache import episode_cache_path, episode_language_context_path, read_language_context
from wac.dataloader.rewards import FRAME, validate_aggregation, validate_smoothing

logger = logging.getLogger(__name__)
Value = TypeVar("Value")

EPSILON, CLIP = 1e-8, 5.0     # z-score: clip((x - mean) / (std + EPSILON), -CLIP, CLIP)


def lru_get(cache: OrderedDict, key: Any, capacity: int, load: Callable[[], Value]) -> Value:
    """``cache[key]``, loading it on a miss and evicting the least recently used entry beyond ``capacity``."""
    if key not in cache:
        cache[key] = load()
        if len(cache) > capacity:
            cache.popitem(last=False)
    cache.move_to_end(key)
    return cache[key]


@dataclass(frozen=True)
class FeatureNormalizer:
    """Per-dimension z-score of states and actions: ``clip((x - mean) / (std + epsilon), -clip, clip)``."""
    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    epsilon: float = EPSILON
    clip: float = CLIP
    stats: dict | None = field(default=None, compare=False, repr=False)    # the statistics it was read from

    @classmethod
    def from_moments(cls, stats: dict, *, state_dim: int | None = None, action_dim: int | None = None,
                     epsilon: float = EPSILON, clip: float = CLIP) -> "FeatureNormalizer":
        """From statistics ``{"observation.state": {"mean", "std"}, "action": {"mean", "std"}}``.

        The vectors must be finite, of the given dimensions and with non-negative deviations. If the
        statistics name the normalization they were computed for, it must be this one.
        """
        declared = stats.get("normalization")
        if declared is not None and declared != {"epsilon": epsilon, "clip": clip}:
            raise ValueError(f"Statistics were computed for normalization {declared}, not epsilon={epsilon} clip={clip}")
        arrays = []
        for key, dimension in (("observation.state", state_dim), ("action", action_dim)):
            for field in ("mean", "std"):
                try:
                    value = np.asarray(stats[key][field], np.float32)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Statistics lack a numeric {key}.{field}") from error
                if (value.ndim != 1 or (dimension is not None and len(value) != dimension)
                        or not np.isfinite(value).all() or (field == "std" and (value < 0).any())):
                    raise ValueError(f"Invalid statistics {key}.{field}: need {dimension or 'a vector of'} finite "
                                     f"values (std >= 0), got shape {list(value.shape)}")
                arrays.append(value)
        if len(arrays[0]) != len(arrays[1]) or len(arrays[2]) != len(arrays[3]):
            raise ValueError("Statistics mean and std differ in length")
        return cls(*arrays, epsilon=epsilon, clip=clip, stats=stats)

    @classmethod
    def from_payload(cls, payload: dict) -> "FeatureNormalizer":
        """Rebuild a dataset's normalizer from its ``normalization_stats`` entry."""
        if payload.get("method") != "zscore":
            raise ValueError(f"Not a z-score normalization payload: method={payload.get('method')!r}")
        return cls.from_moments(payload["stats"], epsilon=payload["epsilon"], clip=payload["clip"])

    @property
    def payload(self) -> dict:
        """The ``normalization_stats`` entry: method, its parameters and the statistics it was built from."""
        stats = self.stats
        if stats is None:
            stats = {"observation.state": {"mean": self.state_mean.tolist(), "std": self.state_std.tolist()},
                     "action": {"mean": self.action_mean.tolist(), "std": self.action_std.tolist()}}
        return {"method": "zscore", "epsilon": self.epsilon, "clip": self.clip, "stats": stats}

    def _normalize(self, value, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        value = np.asarray(value, dtype=np.float32)
        if value.shape[-1] != len(mean) or not np.isfinite(value).all():
            raise ValueError("Model feature dimension/nonfinite mismatch")
        return np.clip((value - mean) / (std + self.epsilon), -self.clip, self.clip)

    def normalize_state(self, value) -> np.ndarray:
        return self._normalize(value, self.state_mean, self.state_std)

    def normalize_action(self, value):
        if isinstance(value, Tensor):
            if value.shape[-1] != len(self.action_mean) or not torch.isfinite(value).all():
                raise ValueError("Model action dimension/nonfinite mismatch")
            mean = torch.as_tensor(self.action_mean, device=value.device)
            scale = torch.as_tensor(self.action_std, device=value.device) + self.epsilon
            return ((value.float() - mean) / scale).clamp(-self.clip, self.clip)
        return self._normalize(value, self.action_mean, self.action_std)

    def matches(self, other: "FeatureNormalizer") -> bool:
        return (self.epsilon == other.epsilon and self.clip == other.clip
                and all(np.array_equal(getattr(self, field), getattr(other, field))
                        for field in ("state_mean", "state_std", "action_mean", "action_std")))

    def denormalize_action(self, value):
        """Invert :meth:`normalize_action` (without undoing the clip); tensors stay on their device."""
        if value.shape[-1] != len(self.action_mean):
            raise ValueError("Action dimension mismatch")
        if isinstance(value, Tensor):
            mean = torch.as_tensor(self.action_mean.copy(), device=value.device, dtype=torch.float32)
            scale = torch.as_tensor(self.action_std.copy(), device=value.device, dtype=torch.float32) + self.epsilon
            return value.float() * scale + mean
        return np.asarray(value, dtype=np.float32) * (self.action_std + self.epsilon) + self.action_mean


def read_json(path: str | Path) -> dict:
    """A JSON object from disk; anything else is a ``ValueError`` naming the file."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except ValueError as error:
        raise ValueError(f"Unreadable JSON file: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


class EpisodeDataset(torch.utils.data.Dataset):
    """Rows over cached episodes, indexed by a flat frame id (or what the dataset's sampler emits).

    The episode index is built lazily by :meth:`open` -- once per process -- by the subclass hook
    :meth:`_build_index`, which reads the dataset's index files and calls :meth:`_index_episodes`.
    Per-episode payloads (latents, language, vectors) are read on demand through small LRU caches,
    memory-mapped where the format allows.

    Episode records need ``episode_id`` (their position; it names the cache files), ``length`` and
    ``instruction``, and ``task`` or ``task_id``.
    """

    image_profile: str                    # layout of the latent cache, see wac.dataloader.images.PROFILES

    def __init__(self, data_path: str | Path, *, cache_dir: str | Path, context_tokens: int | None = None) -> None:
        self.data_path = str(data_path)
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.context_tokens = context_tokens
        self.records: list = []
        self._vectors_cache: OrderedDict = OrderedDict()
        self._latent_cache: OrderedDict = OrderedDict()
        self._context_cache: OrderedDict = OrderedDict()

    # ------------------------------------------------------------------ index
    def open(self) -> None:
        """Read the dataset's index and log its inventory; a no-op once opened."""
        if self.records:
            return
        self._build_index()
        tasks = {getattr(record, "task", None) or getattr(record, "task_id", None) for record in self.records}
        logger.info("%s %s: %d episodes, %d frames, %d tasks", type(self).__name__, self.data_path,
                    len(self.records), int(self.episode_stops[-1]), len(tasks))

    def _build_index(self) -> None:
        raise NotImplementedError

    def _index_episodes(self, records: list) -> None:
        """Publish the episode records and their flat frame intervals ``[start, stop)``.

        Called last by :meth:`_build_index`, so a failed open leaves the dataset closed.
        """
        try:
            ids = [record.episode_id for record in records]
            lengths = np.asarray([record.length for record in records], dtype=np.int64)
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(f"Episodes of {self.data_path} need an integer episode_id and length: {error!r}") from error
        if not records:
            raise ValueError(f"Dataset without episodes: {self.data_path}")
        if ids != list(range(len(records))):
            raise ValueError("Episode records must be ordered by episode_id 0..N-1 (caches are addressed by it)")
        if lengths.min() < 1:
            raise ValueError("Every episode needs at least one observation")
        self.episode_stops = np.cumsum(lengths)
        self.episode_starts = self.episode_stops - lengths
        self.records = records

    @property
    def normalization_stats(self) -> dict[str, dict]:
        """``{"default": entry}``: statistics and parameters that reproduce this dataset's normalization."""
        raise NotImplementedError

    def close(self) -> None:
        for cache in (self._vectors_cache, self._latent_cache, self._context_cache):
            cache.clear()

    def __len__(self) -> int:
        self.open()
        return int(self.episode_stops[-1])

    def _locate(self, index: int) -> tuple[int, int]:
        """Episode position and frame within the episode of a flat frame id."""
        episode = int(np.searchsorted(self.episode_stops, index, side="right"))
        return episode, int(index - self.episode_starts[episode])

    # ------------------------------------------------------------------ cached payloads
    def _latents(self, record) -> Tensor:
        """Memory-mapped AE latents ``[length, image tokens, 128]`` of one episode."""
        path = episode_cache_path(self.cache_dir, record.episode_id)

        def load():
            from wac.dataloader.images import load_image_cache
            return load_image_cache(path, record.length, profile=self.image_profile)
        return lru_get(self._latent_cache, path, 4, load)

    def _context(self, record) -> tuple[Tensor, Tensor]:
        """Language hidden states and mask of the episode's instruction, cropped to ``context_tokens``.

        Read from the per-episode language cache; datasets with another layout override this.
        """
        path = episode_language_context_path(self.cache_dir, record.episode_id)
        return lru_get(self._context_cache, path, 8, lambda: read_language_context(path, self.context_tokens))

    # ------------------------------------------------------------------ rows
    def _get_data(self, index: Any) -> dict[str, Tensor]:
        raise NotImplementedError

    def __getitem__(self, index: Any) -> dict[str, Tensor]:
        return self._get_data(index)


class SimulationDataset(EpisodeDataset):
    """Expert demonstrations of a simulation benchmark (DexJoCo, RoboTwin).

    Conventions shared by these datasets:

    * chunks are :data:`wac.dataloader.rewards.HORIZON` = 16 frames for the actor and the world model;
    * every demonstration succeeds at its last observation, so the labels are
      ``reward = 1, cont = 0`` there and ``reward = 0, cont = 1`` before;
    * ``reward_smoothing`` / ``reward_aggregation`` optionally turn the binary reward into a
      regression target (:mod:`wac.dataloader.rewards`);
    * states and actions are z-scored with the statistics file at ``stats_path``
      (``state_dim`` / ``action_dim`` wide).
    """

    state_dim: int
    action_dim: int

    def __init__(self, data_path: str | Path, *, cache_dir: str | Path, stats_path: str | Path,
                 context_tokens: int | None = None, reward_smoothing: dict | None = None,
                 reward_aggregation: str = FRAME) -> None:
        self.reward_smoothing = validate_smoothing(reward_smoothing)
        self.reward_aggregation = validate_aggregation(reward_aggregation, smoothing=self.reward_smoothing)
        super().__init__(data_path, cache_dir=cache_dir, context_tokens=context_tokens)
        self.stats_path = str(Path(stats_path).expanduser().resolve())
        self._normalizer: FeatureNormalizer | None = None

    def _load_statistics(self) -> None:
        self._normalizer = FeatureNormalizer.from_moments(read_json(self.stats_path), state_dim=self.state_dim,
                                                          action_dim=self.action_dim)

    @property
    def normalization_stats(self) -> dict[str, dict]:
        self.open()
        return {"default": self._normalizer.payload}
