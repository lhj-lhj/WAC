"""Paired rows for value TD learning: an anchor observation and the endpoint of its chunk.

A pair is two adjacent rows ``[anchor, successor]`` of the same episode: the anchor frame ``t`` and
the *recorded* observation at ``min(t + horizon, last)``. The critic's TD target of the anchor is
built from the successor's value in the same forward pass, so a pair never crosses a microbatch
or a rank. Both rows are real observations; at the end of an episode the successor may be the
anchor frame itself, and the two rows still keep their distinct roles.

Pair keys added to a row:

``steps_to_endpoint``    actual length of this row’s next chunk, excluding padding
``steps_to_completion``  controls remaining to success, or -1 for failures and timeouts
``td_anchor``            True for the anchor, False for the successor
``pair_id``              flat frame id of the anchor (equal within a pair)
``pair_endpoint_frame``  frame of the successor within the episode (equal within a pair)
``source_id``            0 expert demonstrations, 1 policy rollouts
``episode_success``      recorded outcome of the episode
``current_loss_mask``    False for a row that is only a TD target (the last frame of a failed rollout)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from wac.dataloader import WORLD_HORIZON


@dataclass(frozen=True)
class PairIndex:
    """Dataset index of one pair member: the anchor's flat frame id and the member's role."""
    anchor: int
    successor: bool


def annotate_pair(sample: dict, *, anchor: int, successor: bool, endpoint_frame: int, episode_length: int,
                  source: int = 0, successful: bool = True, current_valid: bool = True) -> dict:
    """Return ``sample`` with the pair keys of one pair member."""
    remaining = episode_length - 1 - int(sample["frame_index"])
    if remaining < 0:
        raise ValueError("Pair member outside the recorded episode")
    return dict(sample, steps_to_endpoint=torch.tensor(min(remaining, WORLD_HORIZON)),
                steps_to_completion=torch.tensor(remaining if successful else -1),
                td_anchor=torch.tensor(not successor),
                pair_id=torch.tensor(anchor), pair_endpoint_frame=torch.tensor(endpoint_frame),
                source_id=torch.tensor(source), episode_success=torch.tensor(successful),
                current_loss_mask=torch.tensor(current_valid, dtype=torch.bool))


def validate_pairs(batch: dict) -> None:
    """Check that a collated batch is ``[anchor, successor, anchor, successor, ...]`` of intact pairs.

    Called once on the CPU before sending the batch to the training device.
    """
    role = batch["td_anchor"].reshape(-1).bool()
    if not len(role) or len(role) % 2 or not bool(role[::2].all()) or bool(role[1::2].any()):
        raise ValueError("Paired TD requires adjacent [anchor, successor] rows in each microbatch")
    reward = batch["reward_target"]
    if not bool(((reward >= 0) & (reward <= 1)).all()) or not bool(((batch["cont"] == 0) | (batch["cont"] == 1)).all()):
        raise ValueError("Expected frame rewards in [0, 1] and binary continuation labels")
    keys = ("pair_id", "source_id", "episode_id", "task_id", "pair_endpoint_frame", "episode_success")
    for key in keys:
        value = batch[key].reshape(-1)
        if len(value) != len(role) or not torch.equal(value[::2], value[1::2]):
            raise ValueError("Broken TD pair: " + key)
    if not torch.equal(batch["frame_index"][1::2], batch["pair_endpoint_frame"][::2]):
        raise ValueError("Successor is not the recorded chunk endpoint")
    steps = batch["steps_to_endpoint"].reshape(-1)
    remaining = batch["steps_to_completion"].reshape(-1)
    frames = batch["frame_index"].reshape(-1)
    success = batch["episode_success"].reshape(-1).bool()
    if (steps.shape != role.shape or remaining.shape != role.shape
            or not torch.equal(steps[::2], frames[1::2] - frames[::2])
            or not bool(((steps >= 0) & (steps <= WORLD_HORIZON)).all())):
        raise ValueError("TD interval differs from the recorded chunk")
    if (not torch.equal(remaining >= 0, success) or bool((remaining < -1).any())
            or not torch.equal(remaining[::2] - remaining[1::2], steps[::2] * success[::2])
            or not torch.equal(remaining == 0, batch["cont"].reshape(-1) == 0)
            or bool((success & (steps != remaining.clamp_max(WORLD_HORIZON))).any())):
        raise ValueError("TD completion distance differs from the recorded outcome")
    if not bool(batch["current_loss_mask"][::2].all()):
        raise ValueError("A failed terminal observation cannot be a TD anchor")


class PairedRows:
    """Mixin that serves a :class:`~wac.dataloader.base.SimulationDataset` of frame rows as pair members.

    ``dataset[PairIndex(anchor, False)]`` is the frame row of the anchor; ``PairIndex(anchor, True)``
    is the recorded endpoint. Both observations keep their own frame rewards.
    Expert demonstrations always succeed, so every row is a valid current frame.
    """

    def _get_data(self, index: PairIndex) -> dict[str, Tensor]:
        if not isinstance(index, PairIndex):
            raise ValueError("Paired dataset requires PairIndex rows from a paired sampler")
        self.open()
        if not 0 <= index.anchor < len(self):
            raise IndexError(index.anchor)
        episode, _ = self._locate(index.anchor)
        last = int(self.episode_stops[episode]) - 1
        endpoint = min(index.anchor + WORLD_HORIZON, last)
        row = super()._get_data(endpoint if index.successor else index.anchor)
        return annotate_pair(row, anchor=index.anchor, successor=index.successor,
                             episode_length=int(self.records[episode].length),
                             endpoint_frame=endpoint - int(self.episode_starts[episode]))
