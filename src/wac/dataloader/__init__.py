"""Datasets and samplers. ``build_dataset`` / ``build_sampler`` map a pretraining config to its data stream."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_CHUNK_HORIZON = 30
WORLD_HORIZON = 16  # Both simulators replan and form TD pairs at this interval.


@dataclass(frozen=True)
class Profile:
    """Fixed input contract of a dataset family."""
    action_dim: int
    state_dim: int
    image_profile: str
    latent_grid: tuple[int, int]      # (height, width) in FLUX tokens
    views: int = 1                    # number of vertical position-ID bands in the latent grid

    @property
    def image_layout(self) -> tuple[int, int, int]:
        return (*self.latent_grid, self.views)


PROFILES = {
    "dexjoco_mixed8": Profile(44, 46, "dexjoco_mixed_rgb3", (48, 16), views=3),
    "robotwin50": Profile(14, 14, "g3", (18, 16)),
}


def build_dataset(config):
    p, d, obj = config.paths, config.data, config.objectives
    if d.dataset_profile == "robotwin50":
        from wac.dataloader.robotwin import PairedRoboTwinDataset as dataset_class
    else:
        from wac.dataloader.dexjoco import PairedMixedDexJoCoDataset as dataset_class
    dataset = dataset_class(
        str(p.dataset), cache_dir=str(p.cache), stats_path=str(p.dataset / "meta/stats.json"),
        chunk_horizon=d.chunk_horizon, context_tokens=d.context_tokens, reward_smoothing=obj.reward_smoothing)
    dataset.open()
    return dataset


def build_sampler(config, dataset, *, ranks: int):
    d, o = config.data, config.optimization
    if d.dataset_profile == "robotwin50":
        from wac.dataloader.robotwin import RoboTwinPairSampler as sampler_class
    else:
        from wac.dataloader.sampling import PairedTerminalFrameSampler as sampler_class
    return sampler_class(dataset, seed=o.seed, global_batch=o.global_batch, terminal_fraction=d.terminal_fraction)
