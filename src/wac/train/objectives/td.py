"""One real chunk: detached V-bootstrap TD target, reward bootstrap or bounded discounted step cost."""
import math

import torch

@torch.no_grad()
def td_target(reward,cont,next_value,*,gamma=.99, reward_mode="bce", current_cont=None):
    if reward.shape!=cont.shape or cont.shape!=next_value.shape:
        raise ValueError('TD target shapes disagree')
    if not all(bool(torch.isfinite(x).all()) for x in (reward,cont,next_value)):
        raise FloatingPointError('Nonfinite TD target input')
    if reward_mode not in ('bce', 'linear_mse'):
        raise ValueError('Unknown reward mode')
    valid_reward = ((reward==0)|(reward==1)) if reward_mode=='bce' else ((reward>=0)&(reward<=1))
    if not bool(valid_reward.all()) or not bool(((cont==0)|(cont==1)).all()):
        raise ValueError('Reward targets must match the configured mode; cont stays binary')
    bootstrap = torch.where(cont.bool(), next_value.detach().float(), 0.)
    target = reward.float() + gamma * bootstrap
    if current_cont is not None:
        if current_cont.shape != target.shape or not bool(((current_cont == 0) | (current_cont == 1)).all()):
            raise ValueError('Current continuation must be binary and match the TD target')
        target = torch.where(current_cont.bool(), target, 0.)
    return target.detach()


@torch.no_grad()
def step_cost_target(next_value, steps_to_endpoint, steps_to_completion, *, gamma_step):
    """Bounded discounted cost for a real pair. A completion distance of -1 denotes failure."""
    if not 0 < gamma_step < 1:
        raise ValueError("Step cost requires gamma_step in (0, 1)")
    if next_value.shape != steps_to_endpoint.shape or next_value.shape != steps_to_completion.shape:
        raise ValueError("Step-cost TD target shapes disagree")
    if not bool((steps_to_endpoint >= 0).all() & (steps_to_completion >= -1).all()):
        raise ValueError("Invalid control-step distance")
    reached = (steps_to_completion >= 0) & (steps_to_completion <= steps_to_endpoint)
    steps = torch.where(reached, steps_to_completion, steps_to_endpoint)
    # expm1 retains the short-interval cost when gamma_step is close to one.
    cost = torch.expm1(steps.float() * math.log(gamma_step))
    bootstrap = torch.where(reached, 0., next_value.detach().float().clamp(-1., 0.))
    return (cost + (1. + cost) * bootstrap).clamp(-1., 0.)
