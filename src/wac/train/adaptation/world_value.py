"""Stage2 world/value-only adaptation (``world_value_only: true``).

The actor is not imitated: only the world model (image/state, reward, continuation)
and V are adapted. Gaussian rewards are accumulated at the chunk endpoint with the
per-control-step discount ``gamma_step`` (``reward_aggregation: endpoint_discounted_chunk``).
There is no Q learning and no target network.
"""
import math

import torch

from wac.dataloader.rollouts import PairedFrames, RealTransitions

from wac.dataloader.rewards import smooth_terminal_reward

AGGREGATION = 'endpoint_discounted_chunk'


def discounted_reward(endpoint, length, successful, *, gamma_step, smoothing, window=16):
    """Reward read at observation ``endpoint``: discounted Gaussian arrivals in (endpoint - window, endpoint]."""
    if not 0 < gamma_step <= 1 or not math.isfinite(gamma_step):
        raise ValueError('gamma_step must be in (0,1]')
    if not 0 <= endpoint < length or not 0 <= window <= 16:
        raise ValueError('Invalid endpoint reward interval')
    start = max(0, endpoint - window)
    smooth_terminal_reward(endpoint, length, successful, **smoothing)  # validates the episode/outcome
    return math.fsum(gamma_step ** i * smooth_terminal_reward(start + i + 1, length, successful, **smoothing)
                     for i in range(endpoint - start))


class WorldValueTransitions(RealTransitions):
    """Real transitions relabelled with endpoint-discounted chunk rewards; no action imitation."""

    def __init__(self, expert, evaluation, *, gamma_step, reward_smoothing, **kwargs):
        super().__init__(expert, evaluation, reward_smoothing=reward_smoothing, **kwargs)
        if not 0 < gamma_step <= 1:
            raise ValueError('Invalid per-control-step discount')
        self.gamma_step = float(gamma_step)

    def _observation(self, source_id, episode, index, *, reward_window=None):
        sample = super()._observation(source_id, episode, index)
        frame = int(sample['frame_index'])
        length = int(self.sources[source_id].records[episode].length)
        successful = bool(sample['episode_success'])
        # The anchor reward at o_t covers its preceding 16 arrivals. A paired successor's reward
        # covers exactly (anchor, successor], including partial tails and zero-length self-pairs.
        # The reward-window embedding tells the model which interval it predicts.
        window = min(frame, self.horizon if reward_window is None else int(reward_window))
        sample['reward_frame_target'] = sample['reward_target'].clone()
        value = discounted_reward(frame, length, successful, gamma_step=self.gamma_step,
                                  smoothing=self.reward_smoothing, window=window)
        sample['reward_target'] = torch.full_like(sample['reward_target'], value, dtype=torch.float32)
        sample['reward_window'] = torch.tensor(window, dtype=torch.long)
        next_endpoint = min(frame + self.horizon, length - 1)
        sample['td_discount'] = torch.tensor(self.gamma_step ** (next_endpoint - frame), dtype=torch.float32)
        sample['td_endpoint_cont'] = torch.tensor(float(not (successful and next_endpoint == length - 1)))
        sample['action_loss_mask'] = torch.tensor(0., dtype=torch.float32)
        return sample


class WorldValuePairedFrames(PairedFrames):
    """Fixed 3 expert + 13 eval pairs per rank: 48 / 208 physical rows of a global 256.

    The six forced successful-terminal anchors per global batch are kept and allocated
    1 expert / 5 eval. Only terminal ownership rotates across ranks, as in
    :class:`PairedFrames`; the source counts never rotate. RNG and draw count are
    checkpointed.
    """

    def sample_indices(self, count):
        if count != 16 or self.world_size != 8:
            raise ValueError('This admitted profile requires 8 ranks x 16 pairs')
        expert_length, eval_length = self.dataset.source_lengths
        pieces = []
        for source, length, offset, local_count, forced_global in ((0, expert_length, 0, 3, 1),
                                                                   (1, eval_length, expert_length, 13, 5)):
            owner = (self.rank - self.draws - source) % self.world_size
            forced = int(owner < forced_global) if self.terminal_fraction else 0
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


def configure_world_value_only(model):
    """Train the shared policy-expert body and V; freeze actor-only and Q parameters (no AdamW drift)."""
    expert = model.policy_expert
    expert.with_q = False
    for module in (expert.action_encoder, expert.action_head, expert.q_token, expert.q_head):
        module.requires_grad_(False)
    expert.value_token.requires_grad_(True)
    expert.value_head.requires_grad_(True)


def value_target(value, batch, *, gamma_step):
    """TD target of every paired anchor from the successor V of the same forward, detached.

    ``target = R(anchor, successor] + gamma_step**interval * V(successor)``; the bootstrap is
    dropped when the successor is a successful terminal, and the whole target is zero for a
    terminal anchor. The labels are cross-checked against the pair metadata.
    """
    from wac.dataloader.paired import validate_pairs
    validate_pairs(batch)
    device = value.device

    def rows(key, role):
        return batch[key].to(device).reshape(-1)[role::2]

    anchor, successor = 0, 1
    reward = rows('reward_target', successor).float()
    window = rows('reward_window', successor).long()
    interval = rows('pair_endpoint_frame', anchor) - rows('frame_index', anchor)
    if not torch.equal(window, interval):
        raise ValueError('Reward interval differs from TD transition')
    discount = rows('td_discount', anchor).float()
    expected = torch.pow(torch.full_like(discount, float(gamma_step)), window)
    if not torch.allclose(discount, expected, atol=1e-7, rtol=1e-6):
        raise ValueError('Reward and V gamma mismatch')
    endpoint_cont = rows('cont', successor).float()
    if not torch.equal(endpoint_cont, rows('td_endpoint_cont', anchor).float()):
        raise ValueError('Endpoint continuation mismatch')
    bootstrap = torch.where(endpoint_cont.bool(), value.reshape(-1)[successor::2].float().detach(), 0.)
    target = torch.where(rows('cont', anchor).bool(), reward + discount * bootstrap, 0.)
    if not torch.isfinite(target).all():
        raise FloatingPointError('Nonfinite value target')
    return target.detach()
