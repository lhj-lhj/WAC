"""Deterministic, resumable index streams.

A sampler emits *blocks*: the dataset indices of one optimizer step for every
rank and accumulation pass, laid out as ``[pass][rank][microbatch]``. The stream
is a pure function of ``(seed, step)``, so resuming at step ``s`` simply starts
the stream at block ``s`` -- no batch skipping and no dataloader state in the
checkpoint.
"""

from __future__ import annotations

from typing import Any, Iterator, Sequence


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
