"""Datasets and samplers. ``build_dataset`` / ``build_sampler`` map a pretraining config to its data stream."""

from __future__ import annotations

def build_dataset(config):
    p, d, obj = config.paths, config.data, config.objectives
    if d.dataset_profile == "robotwin50":
        from wac.dataloader.robotwin import PairedRoboTwinDataset as dataset_class
    else:
        from wac.dataloader.dexjoco import MixedDexJoCoDataset, PairedMixedDexJoCoDataset
        dataset_class = PairedMixedDexJoCoDataset if obj.paired_value_td else MixedDexJoCoDataset
    dataset = dataset_class(
        str(p.dataset), cache_dir=str(p.cache), stats_path=str(p.dataset / "meta/stats.json"),
        context_tokens=d.context_tokens, reward_smoothing=obj.reward_smoothing,
        reward_aggregation=obj.reward_aggregation)
    dataset.open()
    return dataset


def build_sampler(config, dataset, *, ranks: int):
    d, o, obj = config.data, config.optimization, config.objectives
    if d.dataset_profile == "robotwin50":
        from wac.dataloader.robotwin import RoboTwinPairSampler as sampler_class
    else:
        from wac.dataloader.samplers import PairedTerminalFrameSampler, TerminalFrameSampler
        sampler_class = PairedTerminalFrameSampler if obj.paired_value_td else TerminalFrameSampler
    return sampler_class(dataset, seed=o.seed, global_batch=o.global_batch, terminal_fraction=d.terminal_fraction)
