"""Real transitions: expert demonstrations and policy rollouts as current-frame records.

A successful T-action episode supplies T+1 starts; a failed episode supplies T (its final
observation is a chunk endpoint only). Partial chunks keep their final-observation targets
and continuation labels. Adaptation batches and the real roots of imagination share these
sampling rules.
"""

from __future__ import annotations

import bisect
import math

import torch
from torch.utils.data import Dataset, default_collate

from wac.dataloader.paired import annotate_pair, check_pair_observations, validate_pairs
from wac.dataloader.rewards import label_reward, validate_smoothing


def real_sources(base, *, eval_dataset, include_tasks=None, robotwin=None):
    """Expert demonstrations and policy rollouts of the pretraining dataset profile, as frame sources.

    ``base`` is the pretraining config and ``eval_dataset`` the rollout collection; ``include_tasks``
    restricts both sources to some tasks. ``robotwin`` holds the further RoboTwin locations
    (``eval_cache``, ``dataset_meta``, ``expert_text_cache``).
    """
    if base.data.dataset_profile == "robotwin50":
        from wac.dataloader.rollout_robotwin import robotwin_sources
        return robotwin_sources(base, eval_dataset=eval_dataset, include_tasks=include_tasks, **robotwin)
    from wac.dataloader.dexjoco import MixedDexJoCoDataset
    from wac.dataloader.rollout_dexjoco import DexJoCoRolloutDataset
    from wac.dataloader.task_selection import TaskSelection
    paths = base.paths
    options = dict(stats_path=str(paths.dataset / "meta/stats.json"), context_tokens=base.data.context_tokens)
    expert = MixedDexJoCoDataset(str(paths.dataset), cache_dir=str(paths.cache), **options)
    evaluation = DexJoCoRolloutDataset(str(eval_dataset), **options)
    if include_tasks is not None:
        expert, evaluation = TaskSelection(expert, include_tasks), TaskSelection(evaluation, include_tasks)
    return expert, evaluation


class RealTransitions(Dataset):
    """Expert demos (source 0) and policy rollouts (source 1) as current-frame records.

    Rewards are per-frame labels (optionally Gaussian-smoothed); action imitation is
    expert-only. ``world_value_only`` adaptation relabels rewards in a subclass. The rollout
    source must expose ``stage2_verified_outcomes``, the recorded success of every episode.
    """

    def __init__(self, expert, evaluation, *, horizon=16, reward_smoothing=None):
        self.reward_smoothing = validate_smoothing(reward_smoothing)
        if horizon != 16:
            raise ValueError('DexJoCo requires horizon16')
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

    def _observation(self, source_id, episode, index, *, reward_window=None):
        """Read any observed frame, including failed terminal target-only rows.

        ``reward_window`` is the reward interval length of a paired successor; frame rewards ignore it.
        """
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
        following = self._observation(source, episode, endpoint, reward_window=endpoint-current)
        check_pair_observations(sample, following)
        sample['endpoint_reward'] = following['reward_target'].reshape(())
        sample['endpoint_cont'] = following['cont'].reshape(())
        if 'reward_raw' in following:
            sample['endpoint_reward_raw'] = following['reward_raw'].reshape(())
        return sample

    def pair(self, index):
        """The ``[anchor, successor]`` rows of a current frame and its chunk endpoint (:mod:`wac.dataloader.paired`)."""
        source, episode, current, endpoint = self._locate(index)
        anchor = self._observation(source, episode, current)
        following = self._observation(source, episode, endpoint, reward_window=endpoint-current)
        check_pair_observations(anchor, following)
        successful = bool(anchor['episode_success'])
        final = int(following['frame_index']) == int(self.sources[source].records[episode].length) - 1
        return [annotate_pair(row, anchor=index, successor=role,
                    endpoint_frame=int(following['frame_index']), source=source,
                    successful=successful, current_valid=not (role and final and not successful))
                for role, row in ((False, anchor), (True, following))]


class BalancedFrames:
    """Exact source quotas; rank-specific, checkpointable frame-uniform RNG.

    The caller owns sampling (no prefetched DataLoader RNG to lose on resume).
    """
    def __init__(self, dataset, *, seed=42, rank=0, world_size=1, terminal_fraction=0.):
        self.dataset = dataset
        self.generator = torch.Generator().manual_seed(seed + 100003 * rank)
        self.rank, self.world_size = rank, world_size
        self.terminal_fraction = terminal_fraction
        self.draws = 0
        if not 0 <= terminal_fraction < 1 or not 0 <= rank < world_size:
            raise ValueError('Invalid terminal quota/shard')

    def sample_indices(self, count):
        if count < 2 or count % 2:
            raise ValueError('Balanced batch requires an even sample count')
        n, m = self.dataset.source_lengths
        quota = math.ceil(count * self.world_size * self.terminal_fraction)
        # Split the GLOBAL quota across sources, rotating an odd remainder;
        # then rotate shard ownership. Global256 => 3 expert + 3 eval starts.
        source_quotas = [quota // 2, quota // 2]
        source_quotas[self.draws % 2] += quota % 2
        pieces = []
        for source, (length, offset) in enumerate(((n, 0), (m, n))):
            q = source_quotas[source]
            rotated_rank = (self.rank - self.draws - source) % self.world_size
            local_quota = q // self.world_size + int(rotated_rank < q % self.world_size)
            if local_quota > count // 2:
                raise ValueError('Terminal quota exceeds source minibatch')
            uniform = torch.randint(length, (count//2-local_quota,), generator=self.generator)
            if local_quota:
                terminals = self.dataset.terminal_indices[source]
                if not len(terminals):
                    raise ValueError('Terminal quota requires successful episodes in each source')
                forced = terminals[torch.randint(len(terminals), (local_quota,), generator=self.generator)]
                uniform = torch.cat((forced, uniform))
            pieces.append(offset + uniform)
        ids = torch.cat(pieces)
        ids = ids[torch.randperm(count, generator=self.generator)]
        self.draws += 1
        return ids

    def sample(self, count):
        ids = self.sample_indices(count)
        return default_collate([self.dataset[int(i)] for i in ids])

    def state_dict(self):
        return {'generator': self.generator.get_state(), 'draws': self.draws}

    def load_state_dict(self, state):
        self.generator.set_state(state['generator'])
        self.draws = state.get('draws', 0)


class TaskBalancedFrames(BalancedFrames):
    """Equal expert/eval and task quotas; frame-uniform within each stratum."""
    def __init__(self, dataset, *, tasks, seed=42, rank=0, world_size=1):
        super().__init__(dataset, seed=seed, rank=rank, world_size=world_size, terminal_fraction=0.)
        self.tasks = tuple(tasks)
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError('Need distinct explicit tasks')
        self.pools = []
        offset = 0
        for source_id, source in enumerate(dataset.sources):
            intervals = {task: [] for task in self.tasks}
            previous = 0
            for record, stop in zip(source.records, dataset.current_stops[source_id]):
                if record.task not in intervals:
                    raise ValueError('Unexpected task in root pool')
                if stop > previous:
                    intervals[record.task].append((offset + previous, stop - previous))
                previous = stop
            for task in self.tasks:
                spans = intervals[task]
                if not spans:
                    raise ValueError('Missing eligible source/task roots: '+task)
                lengths = torch.tensor([n for _, n in spans], dtype=torch.long)
                ends = lengths.cumsum(0)
                starts = ends - lengths
                origins = torch.tensor([i for i, _ in spans], dtype=torch.long)
                self.pools.append((source_id, task, origins, starts, ends))
            offset += dataset.source_lengths[source_id]

    def sample_indices(self, count):
        strata = 2 * len(self.tasks)
        if count < strata or count % strata:
            raise ValueError('Root count must divide equally over sources and tasks')
        quota = count // strata
        pieces = []
        for _, _, origins, starts, ends in self.pools:
            ids = torch.randint(int(ends[-1]), (quota,), generator=self.generator)
            episodes = torch.searchsorted(ends, ids, right=True)
            pieces.append(origins[episodes] + ids - starts[episodes])
        ids = torch.cat(pieces)
        ids = ids[torch.randperm(count, generator=self.generator)]
        self.draws += 1
        return ids


class PairedFrames(BalancedFrames):
    """128 source-balanced anchors become256 adjacent physical rows.

    Keep the configured physical-batch terminal quota on anchors (six per256).
    Source balancing gives64 expert pairs +64 eval pairs per global256. Failed
    terminal successors remain target-only; they are never sampled as anchors.
    """
    def __init__(self, dataset, *, terminal_fraction=.02, **kwargs):
        super().__init__(dataset, terminal_fraction=2*terminal_fraction, **kwargs)

    def sample(self, count):
        if count < 4 or count % 4:
            raise ValueError('Source-balanced paired local windows require a multiple of four rows')
        anchors = self.sample_indices(count // 2)
        batch = default_collate([row for index in anchors.tolist() for row in self.dataset.pair(index)])
        validate_pairs(batch)
        return batch
