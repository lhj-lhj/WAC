from __future__ import annotations

import math

import torch

from wac.dataloader.paired import PairIndex
from wac.dataloader.sampling import EpochStreamSampler


class TerminalFrameSampler(EpochStreamSampler):
    """Flat frame ids: ``quota`` episode ends plus uniform frames, shuffled within the global batch."""

    def __init__(self, dataset, *, seed: int = 42, global_batch: int = 256, terminal_fraction: float = .02) -> None:
        dataset.open()
        self.dataset, self.seed, self.block_size = dataset, int(seed), int(global_batch)
        self.blocks_per_epoch = math.ceil(len(dataset) / self.block_size)
        self.quota = math.ceil(self.block_size * terminal_fraction)
        self.ends = torch.as_tensor(dataset.episode_stops - 1)
        if not 0 <= self.quota < self.block_size:
            raise ValueError("Invalid terminal quota")

    def epoch(self, epoch: int):
        generator = torch.Generator().manual_seed(self.seed + epoch)
        for _ in range(self.blocks_per_epoch):
            terminal = self.ends[torch.randint(len(self.ends), (self.quota,), generator=generator)]
            uniform = torch.randint(len(self.dataset), (self.block_size - self.quota,), generator=generator)
            order = torch.randperm(self.block_size, generator=generator)
            yield torch.cat((terminal, uniform))[order].tolist()


class PairedTerminalFrameSampler(TerminalFrameSampler):
    """``global_batch / 2`` adjacent ``[anchor, successor]`` :class:`PairIndex` rows per block.

    Pairs are shuffled, never rows, and microbatches are even, so every rank and accumulation
    pass holds complete pairs. The terminal quota is the same number of entries as in the
    unpaired sampler, ``ceil(global_batch * terminal_fraction)``, and all of them are anchors.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.block_size % 2 or self.quota > self.block_size // 2:
            raise ValueError("Invalid paired global batch/terminal anchor quota")

    def anchors(self, generator: torch.Generator) -> list[int]:
        """Anchor frame ids of one block, before the pairs are shuffled."""
        pairs = self.block_size // 2
        terminal = self.ends[torch.randint(len(self.ends), (self.quota,), generator=generator)]
        uniform = torch.randint(len(self.dataset), (pairs - self.quota,), generator=generator)
        return torch.cat((terminal, uniform)).tolist()

    def epoch(self, epoch: int):
        pairs = self.block_size // 2
        generator = torch.Generator().manual_seed(self.seed + epoch)
        for _ in range(self.blocks_per_epoch):
            anchors = self.anchors(generator)
            order = torch.randperm(pairs, generator=generator).tolist()
            yield [PairIndex(anchors[pair], successor) for pair in order for successor in (False, True)]
