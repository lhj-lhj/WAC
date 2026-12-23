"""Real transitions: expert demonstrations and policy rollouts as current-frame records.

A successful T-action episode supplies T+1 starts; a failed episode supplies T (its final
observation is a chunk endpoint only). Partial chunks keep their final-observation targets
and continuation labels.
"""

from __future__ import annotations

import bisect
import math

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from wac.dataloader import WORLD_HORIZON
from wac.dataloader.paired import annotate_pair, validate_pairs
from wac.dataloader.rewards import label_reward, validate_smoothing


class TaskSelection:
    """Restrict a frame source to selected tasks, preserving its original IDs."""
    def __init__(self, source, tasks):
        tasks = tuple(tasks)
        source.open()
        known = getattr(source, 'tasks', None)
        if known is None:
            from wac.dataloader.dexjoco import TASKS as known
        if not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(known):
            raise ValueError('Invalid explicit training task selection')
        self.source = source
        self.tasks = tasks
        selected = [i for i, r in enumerate(source.records) if r.task in tasks]
        self.records = [source.records[i] for i in selected]
        if {r.task for r in self.records} != set(tasks):
            raise ValueError('Training pool lacks a selected task')
        lengths = np.asarray([r.length for r in self.records], dtype=np.int64)
        self.episode_stops = np.cumsum(lengths)
        self.episode_starts = self.episode_stops - lengths
        self.original_starts = np.asarray([source.episode_starts[i] for i in selected])
        self.cache_dir = source.cache_dir
        if hasattr(source, 'task_ids'):
            self.task_ids = source.task_ids
        outcomes = getattr(source, 'stage2_verified_outcomes', None)
        if outcomes is not None:
            self.stage2_verified_outcomes = [outcomes[i] for i in selected]

    def open(self):
        return self

    @property
    def normalization_stats(self):
        return self.source.normalization_stats

    def __len__(self):
        return int(self.episode_stops[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.episode_stops, index)
        original = int(self.original_starts[episode] + index - self.episode_starts[episode])
        return self.source[original]


def real_sources(base, *, eval_dataset, include_tasks=None, robotwin=None):
    """Expert demonstrations and policy rollouts of the pretraining dataset profile, as frame sources.

    ``base`` is the pretraining config and ``eval_dataset`` the rollout collection; ``include_tasks``
    restricts both sources to some tasks. ``robotwin`` holds the further RoboTwin locations
    (``eval_cache``, ``dataset_meta``, ``expert_text_cache``).
    """
    paths = base.paths
    stats = paths.dataset / "meta/stats.json"
    options = dict(context_tokens=base.data.context_tokens, chunk_horizon=base.data.chunk_horizon)
    if base.data.dataset_profile == "robotwin50":
        from wac.dataloader.robotwin import RoboTwinFrames
        expert = RoboTwinFrames(paths.dataset, paths.cache, stats, expert=True,
                                text_cache=robotwin["expert_text_cache"], **options)
        evaluation = RoboTwinFrames(eval_dataset, robotwin["eval_cache"], stats, expert=False,
                                    metadata=robotwin["dataset_meta"], **options)
    else:
        from wac.dataloader.dexjoco import DexJoCoRolloutDataset, MixedDexJoCoDataset
        expert = MixedDexJoCoDataset(str(paths.dataset), cache_dir=str(paths.cache),
                                     stats_path=str(stats), **options)
        evaluation = DexJoCoRolloutDataset(str(eval_dataset), stats_path=str(stats), **options)
    if include_tasks is not None:
        expert, evaluation = TaskSelection(expert, include_tasks), TaskSelection(evaluation, include_tasks)
    return expert, evaluation


class RealTransitions(Dataset):
    """Expert demos (source 0) and policy rollouts (source 1) as current-frame records.

    Rewards are per-frame labels (optionally Gaussian-smoothed); action imitation is
    disabled for policy rollouts. The rollout
    source must expose ``stage2_verified_outcomes``, the recorded success of every episode.
    """

    def __init__(self, expert, evaluation, *, horizon=WORLD_HORIZON, reward_smoothing=None):
        self.reward_smoothing = validate_smoothing(reward_smoothing)
        if horizon != WORLD_HORIZON:
            raise ValueError('Both benchmarks use 16-step transitions')
        self.sources = (expert, evaluation)
        self.horizon = horizon
        for source in self.sources:
            source.open()
        outcomes = getattr(evaluation, 'stage2_verified_outcomes', None)
        if outcomes is None or len(outcomes) != len(evaluation.records) or any(type(x) is not bool for x in outcomes):
            raise ValueError('Evaluation requires a recorded boolean outcome per episode')
        # Compact sampling coordinates, without removing observations from the
        # source: a failed final frame must still be available as a TD endpoint.
        self.current_stops = []
        self.terminal_indices = []
        for source_id, source in enumerate(self.sources):
            stops, terminals, count = [], [], 0
            for episode, record in enumerate(source.records):
                length = int(record.length)
                if length < 1:
                    raise ValueError('Episode must contain an observation')
                successful = source_id == 0 or outcomes[episode]
                count += length - int(not successful)
                stops.append(count)
                if successful:
                    terminals.append(count - 1)
            self.current_stops.append(tuple(stops))
            self.terminal_indices.append(torch.tensor(terminals, dtype=torch.long))
        self.source_lengths = tuple(stops[-1] if stops else 0 for stops in self.current_stops)
        if min(self.source_lengths) <= 0:
            raise ValueError('Both sources must be nonempty')

    def __len__(self):
        return sum(self.source_lengths)

    @property
    def normalization_stats(self):
        """Both sources are normalized with the expert dataset's statistics."""
        return self.sources[0].normalization_stats

    def _locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        source_id = int(index >= self.source_lengths[0])
        local = index - (self.source_lengths[0] if source_id else 0)
        stops = self.current_stops[source_id]
        episode = bisect.bisect_right(stops, local)
        start = stops[episode - 1] if episode else 0
        source = self.sources[source_id]
        current = int(source.episode_starts[episode]) + local - start
        endpoint = min(current + self.horizon, int(source.episode_stops[episode]) - 1)
        return source_id, episode, current, endpoint

    def _observation(self, source_id, episode, index):
        """Read any observed frame, including failed terminal target-only rows."""
        source = self.sources[source_id]
        sample = dict(source[index])
        successful = source_id == 0 or source.stage2_verified_outcomes[episode]
        length = int(source.records[episode].length)
        final = int(sample['frame_index']) == length - 1
        reward, cont = float(sample['reward_target']), float(sample['cont'])
        if reward not in (0., 1.) or cont != float(not (final and successful)):
            raise ValueError('Real reward/continuation differs from the recorded outcome')
        if source_id and float(sample['action_loss_mask']) != 0:
            raise ValueError('Evaluation action imitation is forbidden')
        if self.reward_smoothing is not None:
            if reward != float(successful and final):
                raise ValueError('Smoothing requires terminal-only raw reward')
            label_reward(sample, int(sample['frame_index']), length, successful, smoothing=self.reward_smoothing)
        sample['source_id'] = torch.tensor(source_id)
        sample['episode_success'] = torch.tensor(successful, dtype=torch.bool)
        return sample

    def __getitem__(self, index):
        source, episode, current, endpoint = self._locate(index)
        sample = self._observation(source, episode, current)
        following = self._observation(source, episode, endpoint)
        sample['endpoint_reward'] = following['reward_target'].reshape(())
        sample['endpoint_cont'] = following['cont'].reshape(())
        if 'reward_raw' in following:
            sample['endpoint_reward_raw'] = following['reward_raw'].reshape(())
        return sample

    def pair(self, index):
        """The ``[anchor, successor]`` rows of a current frame and its chunk endpoint (:mod:`wac.dataloader.paired`)."""
        source, episode, current, endpoint = self._locate(index)
        anchor = self._observation(source, episode, current)
        following = self._observation(source, episode, endpoint)
        successful = bool(anchor['episode_success'])
        length = int(self.sources[source].records[episode].length)
        final = int(following['frame_index']) == length - 1
        return [annotate_pair(row, anchor=index, successor=role,
                    endpoint_frame=int(following['frame_index']), episode_length=length, source=source,
                    successful=successful, current_valid=not (role and final and not successful))
                for role, row in ((False, anchor), (True, following))]


class WorldValueTransitions(RealTransitions):
    """No Stage2 action imitation, including on expert demonstrations."""

    def _observation(self, source_id, episode, index):
        sample = super()._observation(source_id, episode, index)
        sample["action_loss_mask"] = torch.zeros_like(sample["action_loss_mask"])
        return sample


class WorldValuePairedFrames:
    """3/16 expert pairs globally, rotating indivisible per-rank quotas across updates."""

    def __init__(self, dataset, *, seed=42, rank=0, world_size=8, terminal_fraction=.02):
        self.dataset = dataset
        self.generator = torch.Generator().manual_seed(seed + 100003 * rank)
        self.rank, self.world_size = rank, world_size
        self.terminal_fraction = terminal_fraction
        self.draws = 0
        if not 0 <= terminal_fraction <= .5 or not 0 <= rank < world_size:
            raise ValueError('Invalid terminal quota/shard')

    def sample_indices(self, count):
        if count not in (16, 24) or self.world_size != 8:
            raise ValueError('Expected 8 ranks with 16 or 24 pairs per rank')
        expert_length, eval_length = self.dataset.source_lengths
        total_pairs = self.world_size * count
        expert_pairs = total_pairs * 3 // 16
        terminal_pairs = math.ceil(2 * total_pairs * self.terminal_fraction)
        expert_terminals = (terminal_pairs * 3 + 8) // 16
        # Rotate rollout remainders onto the complementary ranks.
        eval_offset = expert_pairs % self.world_size or 1
        pieces = []
        sources = (
            (expert_length, 0, expert_pairs, expert_terminals, 0),
            (eval_length, expert_length, total_pairs - expert_pairs, terminal_pairs - expert_terminals, eval_offset),
        )
        for source, (length, offset, global_count, terminals_needed, first_rank) in enumerate(sources):
            owner = (self.rank - self.draws - first_rank) % self.world_size
            local_count = global_count // self.world_size + int(owner < global_count % self.world_size)
            forced = terminals_needed // self.world_size + int(owner < terminals_needed % self.world_size)
            ids = torch.randint(length, (local_count - forced,), generator=self.generator)
            if forced:
                terminals = self.dataset.terminal_indices[source]
                if not len(terminals):
                    raise ValueError('Missing successful terminal anchors')
                chosen = terminals[torch.randint(len(terminals), (forced,), generator=self.generator)]
                ids = torch.cat((chosen, ids))
            pieces.append(offset + ids)
        ids = torch.cat(pieces)
        ids = ids[torch.randperm(count, generator=self.generator)]
        self.draws += 1
        return ids

    def sample(self, count):
        if count % 2:
            raise ValueError("Expected complete pairs")
        anchors = self.sample_indices(count // 2)
        batch = default_collate([row for index in anchors.tolist() for row in self.dataset.pair(index)])
        validate_pairs(batch)
        return batch

    def state_dict(self):
        return {'generator': self.generator.get_state(), 'draws': self.draws}

    def load_state_dict(self, state):
        self.generator.set_state(state['generator'])
        self.draws = state['draws']
