"""Deterministic, resumable index streams.

A sampler emits *blocks*: the dataset indices of one optimizer step for every
rank and accumulation pass, laid out as ``[pass][rank][microbatch]``. The stream
is a pure function of ``(seed, step)``, so resuming at step ``s`` simply starts
the stream at block ``s`` -- no batch skipping and no dataloader state in the
checkpoint.
"""

from __future__ import annotations

import math
from typing import Any, Iterator, Sequence

import torch

from wac.dataloader.paired import PairIndex


class StepSampler:
    """Random-access stream: ``block(step)`` depends only on ``step``."""

    block_size: int

    def block(self, step: int) -> Sequence[Any]:
        raise NotImplementedError

    def stream(self, start: int = 0) -> Iterator[Sequence[Any]]:
        step = start
        while True:
            yield self.block(step)
            step += 1


class EpochStreamSampler(StepSampler):
    """Sequential stream reseeded every ``blocks_per_epoch`` blocks.

    Subclasses draw the blocks of one epoch in order from a generator seeded by
    the epoch number; starting mid-epoch replays (and discards) the index draws
    of the earlier blocks, which costs no data loading.
    """

    blocks_per_epoch: int

    def epoch(self, epoch: int) -> Iterator[Sequence[Any]]:
        raise NotImplementedError

    def stream(self, start: int = 0) -> Iterator[Sequence[Any]]:
        epoch, offset = divmod(start, self.blocks_per_epoch)
        while True:
            for index, block in enumerate(self.epoch(epoch)):
                if index >= offset:
                    yield block
            epoch, offset = epoch + 1, 0

    def block(self, step: int) -> Sequence[Any]:
        return next(self.stream(step))


class RankBatches:
    """One rank's microbatches of a sampler stream (a ``DataLoader`` batch sampler)."""

    def __init__(self, sampler: StepSampler, *, rank: int, ranks: int, microbatch: int,
                 accumulation: int = 1, start: int = 0) -> None:
        if sampler.block_size != microbatch * ranks * accumulation:
            raise ValueError(f"Sampler block {sampler.block_size} != microbatch {microbatch} x ranks {ranks} "
                             f"x accumulation {accumulation}")
        if not 0 <= rank < ranks:
            raise ValueError("Invalid rank")
        self.sampler, self.rank, self.ranks = sampler, rank, ranks
        self.microbatch, self.accumulation, self.start = microbatch, accumulation, start

    def __iter__(self) -> Iterator[list]:
        size = self.microbatch
        for block in self.sampler.stream(self.start):
            if len(block) != self.sampler.block_size:
                raise RuntimeError("Sampler emitted a block of the wrong size")
            for step in range(self.accumulation):
                offset = (step * self.ranks + self.rank) * size
                yield list(block[offset:offset + size])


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
