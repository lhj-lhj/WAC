"""Frame-index view of a frame source restricted to some tasks; rows, cache and task ids are the source's."""
import bisect
import numpy as np


class TaskSelection:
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
