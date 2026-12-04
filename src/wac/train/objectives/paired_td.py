"""One standard forward, paired current rows, and a semi-gradient V target.

All denominators belong to the complete optimizer window. Backward divides
by accumulation and DDP/ZeRO averages over ranks, hence W*A compensation.
"""
import torch
from torch.nn import functional as F

from wac.dataloader.paired import validate_pairs
from wac.model.padding import element_mask
from wac.train.objectives.td import step_cost_target, td_target
from wac.train.objectives.losses import masked_mse, action_mse_per_root


def row_masks(batch, device):
    current = batch['current_loss_mask'].to(device).bool().reshape(-1)
    known = batch.get('outcome_known', torch.ones_like(current)).to(device).bool()
    state = batch.get('supervise_state', torch.ones_like(current)).to(device).bool()
    return {
        'current': current,
        'reward': current & known,
        'state': current & state,
        'action': current & batch['action_loss_mask'].to(device).bool().reshape(-1)
                  & batch['action_valid_mask'].to(device).any(-1),
        'cont': current & batch['cont_loss_mask'].to(device).bool().reshape(-1),
        'value': batch['td_anchor'].to(device).bool().reshape(-1) & known,
        'rows': torch.ones_like(current),
    }


class PairedLossWindow:
    def __init__(self, batches, *, device, accumulation=1, count_failed=False):
        if accumulation < 1: raise ValueError('Invalid accumulation')
        self.world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        self.factor = self.world * accumulation
        counts = []
        for batch in batches:
            validate_pairs(batch)
            masks = row_masks(batch, device)
            if count_failed:
                masks['failed'] = ~batch['episode_success'].to(device).bool()
                if 'outcome_known' in batch:
                    masks['failed'] &= batch['outcome_known'].to(device).bool()
            counts.append(torch.stack([mask.sum() for mask in masks.values()]))
        values = torch.stack(counts).sum(0).double()
        if self.world > 1: torch.distributed.all_reduce(values)
        self.counts = dict(zip(masks, values))
        if self.counts['value'] <= 0: raise ValueError('Empty TD window')

    def mean(self, name, values, mask):
        if values.shape != mask.shape: raise ValueError('Paired loss row axes disagree')
        return (values * mask.to(values)).sum() * self.factor / self.counts[name].to(values).clamp_min(1)

    def metrics(self):
        result = {'paired/' + key + '_count': float(value) for key, value in self.counts.items()}
        result['paired/physical_count'] = float(self.counts['rows'])
        result['paired/target_only_count'] = result['paired/physical_count']-result['paired/current_count']
        return result


def paired_critic_losses(value, world_q, batch, window, *, gamma=.99, reward_mode='bce',
                         value_target='reward_bootstrap', gamma_step=None):
    """Regress anchor V and optional action-conditioned world Q on the same detached endpoint target."""
    validate_pairs(batch)
    value = value.float().reshape(-1)
    if value.shape != batch['td_anchor'].reshape(-1).shape:
        raise ValueError('Expected one V per paired row')
    if value_target == 'step_cost':
        target = step_cost_target(value[1::2], batch['steps_to_endpoint'].to(value.device)[::2],
                                  batch['steps_to_completion'].to(value.device)[::2], gamma_step=gamma_step)
    elif value_target != 'reward_bootstrap':
        raise ValueError('Unknown paired value target')
    elif 'td_discount' in batch:
        from wac.train.adaptation.world_value import value_target as adaptation_target
        target = adaptation_target(value, batch, gamma_step=gamma)
    else:
        reward = batch['reward_target'].to(value.device).reshape(-1)
        cont = batch['cont'].to(value.device).reshape(-1)
        target = td_target(reward[1::2], cont[1::2], value[1::2], gamma=gamma, reward_mode=reward_mode, current_cont=cont[::2])

    def anchor_loss(rows):
        rows = rows.float().reshape(-1)
        if rows.shape != value.shape:
            raise ValueError('Expected one scalar per paired row')
        errors = F.huber_loss(rows[::2], target, reduction='none', delta=10.)
        return window.mean('value', errors, row_masks(batch, value.device)['value'][::2])

    return {'value_loss': anchor_loss(value),
            'q_loss': anchor_loss(world_q) if world_q is not None else value.new_zeros(())}


def paired_value_loss(value, batch, window, **td_options):
    return paired_critic_losses(value, None, batch, window, **td_options)['value_loss']


def paired_supervised_losses(prediction, batch, *, image_target, state_target, action_target,
                             video_weight, action_weight, reward_window, window,
                             reward_mode='bce', gamma=.99, cont_window=None, compute_action_loss=True,
                             reward_enabled=True, cont_enabled=True, value_target='reward_bootstrap', gamma_step=None,
                             train_world_q=False):
    """Current-row supervised losses and paired anchor TD regression."""
    device = prediction.value.device
    masks = row_masks(batch, device)
    mse = lambda pred, target, key: masked_mse(pred, target, sample_weight=video_weight,
        element_mask=element_mask(batch, key, target), reduction='none')
    image = mse(prediction.image, image_target, 'image_token_mask')
    state = mse(prediction.future_state, state_target, 'state_dim_mask')
    action = (action_mse_per_root(prediction.action, action_target,
        batch['action_valid_mask'].to(device), action_weight, batch.get('action_dim_mask'))
        if compute_action_loss else prediction.value.new_zeros(len(prediction.value)))
    zero = prediction.value.new_zeros(())
    cont = (F.binary_cross_entropy_with_logits(prediction.cont.float(), batch['cont'].to(device).float(),
                                              reduction='none').reshape(-1)
            if cont_enabled and cont_window is None else None)
    # Weight-zero heads (e.g. RoboTwin Stage1 R0/cont0) are skipped instead of requiring labels/windows.
    if reward_enabled and reward_window is None: raise ValueError('Paired supervision requires a complete reward window')
    world_q = prediction.world_q if train_world_q else None
    if train_world_q and world_q is None:
        raise ValueError('World Q loss requires a FLUX Q readout')
    return {
        'image_loss': window.mean('current', image, masks['current']),
        'future_state_loss': window.mean('state', state, masks['state']),
        'action_loss': window.mean('action', action, masks['action']),
        'cont_loss': (zero if not cont_enabled else
                      cont_window.loss(prediction.cont, batch['cont'].to(device).float(), masks['cont'])
                      if cont_window is not None else window.mean('cont', cont, masks['cont'])),
        'reward_loss': (reward_window.loss(prediction.reward, batch['reward_target'].to(device).float(), masks['reward'])
                        if reward_enabled else zero),
        **paired_critic_losses(prediction.value, world_q, batch, window, gamma=gamma,
                               reward_mode=reward_mode, value_target=value_target, gamma_step=gamma_step),
    }


def configure_critic_heads(model, *, value, q=False):
    """Freeze unused independent parameters, including AdamW weight decay."""
    expert = model.policy_expert
    expert.with_q = q
    for enabled, modules in ((value, (expert.value_token, expert.value_head)),
                              (q, (expert.q_token, expert.q_head))):
        for module in modules: module.requires_grad_(enabled)
