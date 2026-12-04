"""Flow-matching losses and the supervision of the terminal-state heads (reward, continuation)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def supervised_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean over supervised samples across all ranks, including zero-valid ranks.

    DDP/ZeRO averages gradients across ranks. Compensate by world size and
    all-reduce only the detached denominator; no gradients flow through masks.
    """
    mask = mask.to(values).reshape(-1)
    if mask.shape != values.shape:
        raise ValueError("sample mask must have shape [batch]")
    count = mask.sum().detach().clone()
    world = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world = torch.distributed.get_world_size()
        torch.distributed.all_reduce(count)
    return (values * mask).sum() * world / count.clamp_min(1)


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


def masked_action_mse(
    prediction: Tensor, target: Tensor, step_mask: Tensor, success_mask: Tensor,
    sample_weight: Tensor | None = None, dimension_mask: Tensor | None = None,
) -> Tensor:
    """Weight valid absolute-action targets by ImageWAM's timestep weights."""
    return supervised_mean(action_mse_per_root(prediction, target, step_mask, sample_weight, dimension_mask),
                           success_mask * step_mask.any(dim=1).to(success_mask))


def masked_bce_with_logits(
    logits: Tensor,
    target: Tensor,
    sample_mask: Tensor | None = None,
) -> Tensor:
    per_sample = F.binary_cross_entropy_with_logits(
        logits.float(), target.float(), reduction="none"
    ).flatten(1).mean(dim=1)
    if sample_mask is None:
        return per_sample.mean()
    return supervised_mean(per_sample, sample_mask)


class RewardWindow:
    """Current-reward BCE or linear MSE over one complete optimizer update.

    Construct before any microbatch forward, with all local window labels.
    Both Accelerate and DeepSpeed divide backward losses by accumulation;
    DDP/ZeRO average gradients over ranks, hence the W*A compensation.
    Positive means target>0 (Gaussian support for MSE), negative means zero.
    alpha=None keeps ordinary mean loss; equal-sized rank/microbatches in the
    runners make this the global mean and preserve legacy BCE exactly.
    """

    def __init__(self, targets: Tensor, *, alpha: float | None, accumulation: int = 1, mode: str = "bce", sample_mask: Tensor | None = None, allow_empty: bool = False):
        if mode not in ("bce", "linear_mse"):
            raise ValueError("Unknown reward loss mode")
        self.mode = mode
        if alpha is not None and not 0 <= alpha <= 1:
            raise ValueError('reward_balance_alpha must be null or in [0,1]')
        if accumulation < 1:
            raise ValueError('accumulation must be positive')
        targets = targets.detach().float().reshape(-1)
        if (not bool(torch.isfinite(targets).all()) or
                not bool(((targets >= 0) & (targets <= 1)).all()) or
                (mode == "bce" and not bool(((targets == 0) | (targets == 1)).all()))):
            raise ValueError('Expected finite current reward targets in [0,1], binary for BCE')
        self.alpha = alpha
        self.world = (torch.distributed.get_world_size()
                      if torch.distributed.is_initialized() else 1)
        self.accumulation = accumulation
        self.masked = sample_mask is not None
        valid = torch.ones_like(targets, dtype=torch.bool) if sample_mask is None else sample_mask.to(targets.device).reshape(-1).bool()
        if valid.shape != targets.shape: raise ValueError('Reward window mask shape mismatch')
        self.counts = torch.stack(((valid & (targets > 0)).sum(), (valid & (targets == 0)).sum())).double()
        if self.world > 1:
            torch.distributed.all_reduce(self.counts)
        self.empty = int(self.counts.sum()) == 0
        self.missing = int(not self.empty and bool((self.counts == 0).any()))
        if self.empty and not allow_empty:
            raise ValueError('Empty reward window')
        # Loss, prediction, threshold count, zero baseline, and out-of-range
        # sums by class. Threshold statistics are reported only for BCE.
        self.stats = torch.zeros(5, 2, device=targets.device, dtype=torch.float64)

    def loss(self, logits: Tensor, targets: Tensor, sample_mask: Tensor | None = None) -> Tensor:
        if logits.shape != targets.shape or logits.numel() != logits.shape[0]:
            raise ValueError('Expected one current reward logit/target per record')
        values = ((logits.float() - targets.float()).square() if self.mode == 'linear_mse'
                  else F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction='none')).reshape(-1)
        positive = targets.reshape(-1) > 0
        masks = torch.stack((positive, ~positive))
        if self.masked != (sample_mask is not None): raise ValueError('Reward microbatch mask differs from window')
        if sample_mask is not None:
            valid = sample_mask.to(logits.device).reshape(-1).bool()
            if valid.shape != values.shape: raise ValueError('Reward microbatch mask shape mismatch')
            masks = masks & valid[None]
        sums = (masks * values).sum(1)
        with torch.no_grad():
            raw = logits.detach().float().reshape(-1)
            prob = raw if self.mode == 'linear_mse' else raw.sigmoid()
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
                result[label + ('_mean_mse' if self.mode == 'linear_mse' else '_mean_bce')] = means[0, i]
                result[label + ('_mean_prediction' if self.mode == 'linear_mse' else '_mean_probability')] = means[1, i]
                if self.mode == 'bce':
                    result['recall' if i == 0 else 'false_positive_rate'] = means[2, i]
                else:
                    result[label + '_zero_baseline_mse'] = means[3, i]
                    result[label + '_out_of_bounds_fraction'] = means[4, i]
        return {'reward/' + k: float(v) for k, v in result.items()}


class SuccessRates:
    """Two rates over supervised current observations in one global optimizer update."""
    def __init__(self, *, device, threshold, window_frames):
        self.threshold, self.window_frames = threshold, window_frames
        self.counts = torch.zeros((2, 2), device=device, dtype=torch.long)

    @torch.no_grad()
    def update(self, prediction, batch):
        from wac.model.inference import reward_success
        steps = batch["steps_to_completion"].reshape(-1)
        groups = torch.stack((steps == 0, (steps < 0) | (steps > self.window_frames)))
        if "current_loss_mask" in batch:
            groups &= batch["current_loss_mask"].reshape(-1).bool()
        if "outcome_known" in batch:
            groups &= batch["outcome_known"].reshape(-1).bool()
        positive = reward_success(prediction.reshape(-1), self.threshold)
        self.counts[0] += (groups & positive).sum(1)
        self.counts[1] += groups.sum(1)

    def finish(self):
        counts = self.counts.clone()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        hits, totals = counts.tolist()
        return {name: hit / total for name, hit, total in zip(
            ("reward/completion_recall", "reward/far_false_positive_rate"), hits, totals) if total}


def continuation_mask(batch, device):
    """Original cont eligibility, excluding paired target-only rows."""
    valid = batch['cont_loss_mask'].to(device).bool().reshape(-1)
    if 'current_loss_mask' in batch:
        valid = valid & batch['current_loss_mask'].to(device).bool().reshape(-1)
    return valid


class ContinuationWindow(RewardWindow):
    """Binary cont class means across all ranks and accumulated microbatches.

    cont=1 is positive (continue); cont=0 is negative (terminate).
    One missing class falls back to mean BCE. A fully masked window is zero.
    Reuses the tested W*A compensation and BCE statistics of RewardWindow.
    """
    def __init__(self, targets, *, sample_mask, accumulation=1, alpha=.5):
        super().__init__(targets, alpha=alpha, accumulation=accumulation,
                         mode='bce', sample_mask=sample_mask, allow_empty=True)

    def finish(self):
        metrics = {'cont/' + key.removeprefix('reward/'): value
                   for key, value in super().finish().items()}
        metrics['cont/empty_window'] = int(self.empty)
        return metrics
