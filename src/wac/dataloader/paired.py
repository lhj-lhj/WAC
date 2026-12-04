"""Paired rows for value TD learning: an anchor observation and the endpoint of its chunk.

A pair is two adjacent rows ``[anchor, successor]`` of the same episode: the anchor frame ``t`` and
the *recorded* observation at ``min(t + horizon, last)``. The critic's TD target of the anchor is
built from the successor's value in the same forward pass, so a pair never crosses a microbatch
or a rank. Both rows are real observations; at the end of an episode the successor may be the
anchor frame itself, and the two rows still keep their distinct roles.

Pair keys added to a row:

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

from wac.dataloader.rewards import CHUNK, HORIZON, label_reward


@dataclass(frozen=True)
class PairIndex:
    """Dataset index of one pair member: the anchor's flat frame id and the member's role."""
    anchor: int
    successor: bool


def annotate_pair(sample: dict, *, anchor: int, successor: bool, endpoint_frame: int, source: int = 0,
                  successful: bool = True, current_valid: bool = True) -> dict:
    """Return ``sample`` with the pair keys of one pair member."""
    return dict(sample, td_anchor=torch.tensor(not successor),
                pair_id=torch.tensor(anchor), pair_endpoint_frame=torch.tensor(endpoint_frame),
                source_id=torch.tensor(source), episode_success=torch.tensor(successful),
                current_loss_mask=torch.tensor(current_valid, dtype=torch.bool))


def validate_pairs(batch: dict) -> None:
    """Check that a collated batch is ``[anchor, successor, anchor, successor, ...]`` of intact pairs.

    Called before successor values (odd rows) are used as targets of the anchors (even rows).
    """
    role = batch["td_anchor"].reshape(-1).bool()
    if not len(role) or len(role) % 2 or not bool(role[::2].all()) or bool(role[1::2].any()):
        raise ValueError("Paired TD requires adjacent [anchor, successor] rows in each microbatch")
    keys = ("pair_id", "source_id", "episode_id", "task_id", "pair_endpoint_frame")
    if "mixture_source_id" in batch:
        keys += ("mixture_source_id",)
    if "embodiment_id" in batch:
        keys += ("embodiment_id",)
    for key in keys:
        value = batch[key].reshape(-1)
        if len(value) != len(role) or not torch.equal(value[::2], value[1::2]):
            raise ValueError("Broken TD pair: " + key)
    if not torch.equal(batch["frame_index"][1::2], batch["pair_endpoint_frame"][::2]):
        raise ValueError("Successor is not the recorded chunk endpoint")
    if not bool(batch["current_loss_mask"][::2].all()):
        raise ValueError("A failed terminal observation cannot be a TD anchor")


def check_pair_observations(anchor: dict, successor: dict) -> None:
    """Check that the successor row is exactly the future observation of the anchor row."""
    if (int(anchor["episode_id"]) != int(successor["episode_id"])
            or not torch.equal(anchor["future_state"], successor["state"])
            or not torch.equal(anchor["future_latents"], successor["current_latents"])):
        raise ValueError("Pair crosses an episode or mismatches the certified endpoint")


class PairedRows:
    """Mixin that serves a :class:`~wac.dataloader.base.SimulationDataset` of frame rows as pair members.

    ``dataset[PairIndex(anchor, False)]`` is the frame row of the anchor; ``PairIndex(anchor, True)``
    is the frame row of its endpoint ``min(anchor + pair_horizon, last frame of the episode)``.
    ``pair_horizon`` defaults to 16; online sources set it to their world horizon. Both get
    the pair keys. With chunk rewards the successor's reward is the sum over the transition
    ``(anchor, endpoint]`` -- shorter than a chunk at the end of an episode -- instead of its own
    preceding chunk. Expert demonstrations always succeed, so every row is a valid current frame.
    """

    pair_horizon = HORIZON

    def _get_data(self, index: PairIndex) -> dict[str, Tensor]:
        if not isinstance(index, PairIndex):
            raise ValueError("Paired dataset requires PairIndex rows from a paired sampler")
        self.open()
        if not 0 <= index.anchor < len(self):
            raise IndexError(index.anchor)
        episode, _ = self._locate(index.anchor)
        last = int(self.episode_stops[episode]) - 1
        endpoint = min(index.anchor + self.pair_horizon, last)
        row = super()._get_data(endpoint if index.successor else index.anchor)
        if index.successor and self.reward_aggregation == CHUNK:
            label_reward(row, int(row["frame_index"]), int(self.records[episode].length), True,
                         smoothing=self.reward_smoothing, aggregation=self.reward_aggregation,
                         window=endpoint - index.anchor)
        return annotate_pair(row, anchor=index.anchor, successor=index.successor,
                             endpoint_frame=endpoint - int(self.episode_starts[episode]))
