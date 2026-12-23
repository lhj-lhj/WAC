"""Flow losses, balanced reward and continuation, and paired V/Q targets.

Counts cover the full optimizer step. DDP averages across ranks and gradient
accumulation divides by the number of microbatches.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from wac.model.layout import element_mask


def masked_mse(prediction: Tensor, target: Tensor, sample_mask: Tensor | None = None,
               sample_weight: Tensor | None = None, element_mask: Tensor | None = None,
               reduction: str = 'mean') -> Tensor:
    error = (prediction.float() - target.float()).square()
    if element_mask is None:
        per_sample = error.flatten(1).mean(dim=1)
    else:
        valid = element_mask.to(error).expand_as(error)
        per_sample = (error*valid).flatten(1).sum(1)/valid.flatten(1).sum(1).clamp_min(1)
    if sample_weight is not None:
        weight = sample_weight.to(device=per_sample.device, dtype=per_sample.dtype).reshape(-1)
        if weight.shape != per_sample.shape:
            raise ValueError("sample_weight must have shape [batch]")
        per_sample = per_sample * weight
    if reduction == 'none':
        if sample_mask is not None: raise ValueError('Apply row masks in the window reducer')
        return per_sample
    if reduction != 'mean': raise ValueError('Unknown MSE reduction')
    if sample_mask is None:
        return per_sample.mean()
    mask = sample_mask.to(device=per_sample.device, dtype=per_sample.dtype).reshape(-1)
    return (per_sample * mask).sum() / mask.sum().clamp_min(1e-8)


def action_mse_per_root(
    prediction: Tensor, target: Tensor, step_mask: Tensor,
    sample_weight: Tensor | None = None, dimension_mask: Tensor | None = None,
) -> Tensor:
    """SFT's weighted FP32 action error, without sample/DDP reduction."""
    error = (prediction.float() - target.float()).square()
    if dimension_mask is None:
        per_step = error.mean(dim=-1)
    else:
        mask=dimension_mask.to(error)[:,None,:]
        per_step=(error*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    if per_step.shape != step_mask.shape:
        raise ValueError("action_valid_mask must match [batch, action_horizon]")
    valid = step_mask.to(per_step)
    per_sample = (per_step * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    if sample_weight is not None:
        weight = sample_weight.to(device=per_sample.device, dtype=per_sample.dtype).reshape(-1)
        if weight.shape != per_sample.shape:
            raise ValueError("sample_weight must have shape [batch]")
        per_sample = per_sample * weight
    return per_sample


class _BalancedWindow:
    """Compute class means over all ranks and microbatches in one optimizer step.

    A positive target belongs to the positive class, including the Gaussian tail.
    Compensate for DDP gradient averaging and the accelerator's accumulation divisor.
    """
    name: str
    binary: bool

    def __init__(self, targets: Tensor, *, alpha: float | None, accumulation: int = 1,
                 sample_mask: Tensor | None = None):
        if alpha is not None and not 0 <= alpha <= 1:
            raise ValueError(f'{self.name} balance alpha must be null or in [0,1]')
        if accumulation < 1:
            raise ValueError('accumulation must be positive')
        targets = targets.detach().float().reshape(-1)
        self.alpha = alpha
        self.world = (torch.distributed.get_world_size()
                      if torch.distributed.is_initialized() else 1)
        self.accumulation = accumulation
        self.masked = sample_mask is not None
        valid = torch.ones_like(targets, dtype=torch.bool) if sample_mask is None else sample_mask.to(targets.device).reshape(-1).bool()
        if valid.shape != targets.shape: raise ValueError('Window mask shape mismatch')
        self.counts = torch.stack(((valid & (targets > 0)).sum(), (valid & (targets == 0)).sum())).double()
        if self.world > 1:
            torch.distributed.all_reduce(self.counts)
        self.empty = int(self.counts.sum()) == 0
        self.missing = int(not self.empty and bool((self.counts == 0).any()))
        if self.empty and not self.binary:
            raise ValueError('Empty reward window')
        # Loss, prediction, threshold count, zero baseline, and out-of-range
        # sums by class. Threshold statistics are reported only for BCE.
        self.stats = torch.zeros(5, 2, device=targets.device, dtype=torch.float64)

    def loss(self, logits: Tensor, targets: Tensor, sample_mask: Tensor | None = None) -> Tensor:
        if logits.shape != targets.shape or logits.numel() != logits.shape[0]:
            raise ValueError('Expected one scalar prediction and target per record')
        values = self.per_row_loss(logits.float(), targets.float()).reshape(-1)
        positive = targets.reshape(-1) > 0
        masks = torch.stack((positive, ~positive))
        if self.masked != (sample_mask is not None): raise ValueError('Microbatch mask differs from window')
        if sample_mask is not None:
            valid = sample_mask.to(logits.device).reshape(-1).bool()
            if valid.shape != values.shape: raise ValueError('Microbatch mask shape mismatch')
            masks = masks & valid[None]
        sums = (masks * values).sum(1)
        with torch.no_grad():
            raw = logits.detach().float().reshape(-1)
            prob = raw.sigmoid() if self.binary else raw
            self.stats[0] += sums.detach().double()
            self.stats[1] += (masks * prob).sum(1).double()
            self.stats[2] += (masks * (prob >= .5)).sum(1).double()
            self.stats[3] += (masks * targets.detach().float().reshape(-1).square()).sum(1).double()
            self.stats[4] += (masks * ((raw < 0) | (raw > 1))).sum(1).double()
        if self.empty:
            return sums.sum() * 0
        if self.alpha is None:
            return (sums.sum() * (self.world*self.accumulation) / self.counts.sum().to(sums)
                    if self.masked else values.mean())
        if self.missing:
            loss = sums.sum() / self.counts.sum().to(sums)
        else:
            weights = sums.new_tensor([self.alpha, 1 - self.alpha])
            loss = (weights * sums / self.counts.to(sums)).sum()
        return loss * (self.world * self.accumulation)

    def finish(self) -> dict[str, float]:
        stats = self.stats.clone()
        if self.world > 1:
            torch.distributed.all_reduce(stats)
        means = stats / self.counts.clamp_min(1)[None, :]
        total = self.counts.sum().clamp_min(1)
        loss = (stats[0].sum() / total if self.alpha is None or self.missing or self.empty
                else self.alpha * means[0, 0] + (1 - self.alpha) * means[0, 1])
        result = {'positive_count': self.counts[0], 'negative_count': self.counts[1],
                  'positive_fraction': self.counts[0] / total, 'loss': loss,
                  'balanced': int(self.alpha is not None),
                  'alpha': -1 if self.alpha is None else self.alpha,
                  'missing_class': self.missing}
        # Absent-class means/rates are undefined: omit, do not invent zeros.
        for i, label in enumerate(('positive', 'negative')):
            if self.counts[i] > 0:
                result[label + ('_mean_bce' if self.binary else '_mean_mse')] = means[0, i]
                result[label + ('_mean_probability' if self.binary else '_mean_prediction')] = means[1, i]
                if self.binary:
                    result['recall' if i == 0 else 'false_positive_rate'] = means[2, i]
                else:
                    result[label + '_zero_baseline_mse'] = means[3, i]
                    result[label + '_out_of_bounds_fraction'] = means[4, i]
        return {f'{self.name}/{k}': float(v) for k, v in result.items()}


class RewardWindow(_BalancedWindow):
    """Regress the current frame's success proximity with a linear head."""
    name = "reward"
    binary = False

    @staticmethod
    def per_row_loss(prediction, targets):
        return (prediction - targets).square()


def continuation_mask(batch, device):
    """Continuation eligibility, excluding paired target-only rows."""
    valid = batch['cont_loss_mask'].to(device).bool().reshape(-1)
    if 'current_loss_mask' in batch:
        valid = valid & batch['current_loss_mask'].to(device).bool().reshape(-1)
    return valid


class ContinuationWindow(_BalancedWindow):
    """A binary target indicates whether to continue. A fully masked window contributes zero."""
    name = "cont"
    binary = True

    @staticmethod
    def per_row_loss(logits, targets):
        return F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

    def finish(self):
        metrics = super().finish()
        metrics["cont/empty_window"] = int(self.empty)
        return metrics


@torch.no_grad()
def step_cost_target(next_value, steps_to_endpoint, steps_to_completion, *, gamma_step):
    """Bounded discounted cost for a real pair. A completion distance of -1 denotes failure."""
    if not 0 < gamma_step < 1:
        raise ValueError("Step cost requires gamma_step in (0, 1)")
    if next_value.shape != steps_to_endpoint.shape or next_value.shape != steps_to_completion.shape:
        raise ValueError("Step-cost TD target shapes disagree")
    if not torch.isfinite(next_value).all():
        raise FloatingPointError("Nonfinite successor value")
    if not bool((steps_to_endpoint >= 0).all() & (steps_to_completion >= -1).all()):
        raise ValueError("Invalid control-step distance")
    reached = (steps_to_completion >= 0) & (steps_to_completion <= steps_to_endpoint)
    steps = torch.where(reached, steps_to_completion, steps_to_endpoint)
    # expm1 retains the short-interval cost when gamma_step is close to one.
    cost = torch.expm1(steps.float() * math.log(gamma_step))
    bootstrap = torch.where(reached, 0., next_value.detach().float().clamp(-1., 0.))
    return (cost + (1. + cost) * bootstrap).clamp(-1., 0.)


def imitation_mask(batch):
    """RoboTwin demonstrations supervise terminal holds. Other rows use recorded actions."""
    return batch.get("action_imitation_mask", batch["action_valid_mask"])


def row_masks(batch, device):
    current = batch['current_loss_mask'].to(device).bool().reshape(-1)
    return {
        'current': current,
        'action': current & batch['action_loss_mask'].to(device).bool().reshape(-1)
                  & imitation_mask(batch).to(device).any(-1),
        'cont': current & batch['cont_loss_mask'].to(device).bool().reshape(-1),
        'value': batch['td_anchor'].to(device).bool().reshape(-1),
        'rows': torch.ones_like(current),
    }


class PairedLossWindow:
    def __init__(self, batches, *, device, accumulation=1):
        self.world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        self.factor = self.world * accumulation
        counts = []
        for batch in batches:
            masks = row_masks(batch, device)
            counts.append(torch.stack([mask.sum() for mask in masks.values()]))
        values = torch.stack(counts).sum(0).double()
        if self.world > 1:
            torch.distributed.all_reduce(values)
        self.counts = dict(zip(masks, values))

    def mean(self, name, values, mask):
        if values.shape != mask.shape:
            raise ValueError('Paired loss row axes disagree')
        return (values * mask.to(values)).sum() * self.factor / self.counts[name].to(values).clamp_min(1)

    def metrics(self):
        result = {'paired/' + key + '_count': float(value) for key, value in self.counts.items()}
        result['paired/physical_count'] = float(self.counts['rows'])
        result['paired/target_only_count'] = result['paired/physical_count']-result['paired/current_count']
        return result


def paired_critic_losses(value, world_q, batch, window, *, gamma_step):
    """Regress anchor V and optional action-conditioned world Q on the same detached endpoint target."""
    value = value.float().reshape(-1)
    if value.shape != batch['td_anchor'].reshape(-1).shape:
        raise ValueError('Expected one V per paired row')
    target = step_cost_target(value[1::2], batch['steps_to_endpoint'].reshape(-1)[::2].to(value.device),
                              batch['steps_to_completion'].reshape(-1)[::2].to(value.device),
                              gamma_step=gamma_step)

    anchors = batch['td_anchor'].to(value.device).bool().reshape(-1)[::2]

    def anchor_loss(rows):
        rows = rows.float().reshape(-1)
        if rows.shape != value.shape:
            raise ValueError('Expected one scalar per paired row')
        errors = F.huber_loss(rows[::2], target, reduction='none', delta=10.)
        return window.mean('value', errors, anchors)

    return {'value_loss': anchor_loss(value),
            'q_loss': anchor_loss(world_q) if world_q is not None else value.new_zeros(())}


def paired_supervised_losses(prediction, batch, *, image_target, state_target, action_target,
                             video_weight, action_weight, reward_window, window,
                             gamma_step, train_world_q, cont_window=None, compute_action_loss=True,
                             cont_enabled=True):
    """Current-row supervised losses and paired anchor TD regression."""
    device = prediction.value.device
    masks = row_masks(batch, device)

    def mse(pred, target, key):
        return masked_mse(pred, target, sample_weight=video_weight,
                          element_mask=element_mask(batch, key, target), reduction='none')

    image = mse(prediction.image, image_target, 'image_token_mask')
    state = mse(prediction.future_state, state_target, 'state_dim_mask')
    action_loss = cont_loss = prediction.value.new_zeros(())
    if compute_action_loss:
        action = action_mse_per_root(prediction.action, action_target, imitation_mask(batch).to(device),
                                     action_weight, batch.get('action_dim_mask'))
        action_loss = window.mean('action', action, masks['action'])
    if cont_enabled:
        target = batch['cont'].to(device).float()
        if cont_window is None:
            cont = F.binary_cross_entropy_with_logits(prediction.cont.float(), target, reduction='none')
            cont_loss = window.mean('cont', cont.reshape(-1), masks['cont'])
        else:
            cont_loss = cont_window.loss(prediction.cont, target, masks['cont'])
    world_q = prediction.world_q if train_world_q else None
    if train_world_q and world_q is None:
        raise ValueError('World Q loss requires a FLUX Q readout')
    return {
        'image_loss': window.mean('current', image, masks['current']),
        'future_state_loss': window.mean('current', state, masks['current']),
        'action_loss': action_loss,
        'cont_loss': cont_loss,
        'reward_loss': reward_window.loss(prediction.reward, batch['reward_target'].to(device).float(), masks['current']),
        **paired_critic_losses(prediction.value, world_q, batch, window, gamma_step=gamma_step),
    }
