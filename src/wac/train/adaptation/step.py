"""Stage2 rollout adaptation: one standard forward over paired real observations.

Every physical row is an ordinary current-state example for the world model
(image/state flow matching, reward, continuation). Rows come in adjacent
(anchor, successor) pairs; only anchors receive the V TD loss, bootstrapped from
the successor's V of the same forward, detached. There is no target network.
"""
from __future__ import annotations

import torch

from wac.model.padding import mask_value
from wac.model.flow import add_noise_and_target, sample_training_sigma, training_weight
from wac.model.position_ids import REF_IMAGE_TIME_ID, TARGET_IMAGE_TIME_ID, image_position_ids, text_position_ids
from wac.train.objectives.paired_td import paired_supervised_losses

REWARD_MODE = 'linear_mse'


def paired_losses(model, batch: dict, *, action_scheduler, video_scheduler, grid_height: int, grid_width: int,
                  view_count: int = 1, gamma=.99, reward_window, paired_window, cont_window=None,
                  compute_action_loss=True) -> dict:
    """All Stage2 objectives from one model invocation on a paired batch."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    context = batch["context"].to(device=device, dtype=dtype)
    context_mask = batch["context_mask"].to(device=device, dtype=torch.bool)
    current = batch["current_latents"].to(device=device, dtype=dtype)
    future = batch["future_latents"].to(device=device, dtype=dtype)
    state = batch["state"].to(device=device, dtype=dtype).unsqueeze(1)
    future_state = batch["future_state"].to(device=device, dtype=dtype).unsqueeze(1)
    action = batch["action"].to(device=device, dtype=dtype)
    count = action.shape[0]
    # The model forward validates the action / state widths; this guards what it cannot see.
    if (action.shape[1] != 16 or context.shape[0] != count or current.shape[0] != count
            or future.shape != current.shape or state.ndim != 3 or future_state.shape != state.shape):
        raise ValueError("Adaptation batch violates the pretraining data contract")
    action_sigma = sample_training_sigma(action_scheduler, count, device, dtype)
    video_sigma = sample_training_sigma(video_scheduler, count, device, dtype)
    noisy_action, target_action = add_noise_and_target(action_scheduler, action, action_sigma)
    noisy_image, target_image = add_noise_and_target(video_scheduler, future, video_sigma)
    noisy_state, target_state = add_noise_and_target(video_scheduler, future_state, video_sigma)
    noisy_action = mask_value(noisy_action, batch, "action")
    noisy_state = mask_value(noisy_state, batch, "state")
    noisy_image = mask_value(noisy_image, batch, "image")
    horizon = torch.full((count,), 16, device=device, dtype=torch.long)
    current_ids = image_position_ids(count, grid_height=grid_height, grid_width=grid_width,
                                     time_coord=torch.full_like(horizon, REF_IMAGE_TIME_ID), device=device,
                                     view_count=view_count)
    future_ids = image_position_ids(count, grid_height=grid_height, grid_width=grid_width,
                                    time_coord=torch.full_like(horizon, TARGET_IMAGE_TIME_ID), device=device,
                                    view_count=view_count)
    if current_ids.shape[1] != current.shape[1]:
        raise ValueError("Stage2 world image grid/profile mismatch")
    # World/value-only adaptation labels each row with the length of its reward interval.
    reward_interval = {"reward_window": batch["reward_window"].to(device)} if "reward_window" in batch else {}
    prediction = model(
        context=context, context_ids=text_position_ids(count, context.shape[1], device),
        current_latents=current, current_ids=current_ids,
        noisy_future_latents=noisy_image, future_ids=future_ids,
        state=state, noisy_pred_action=noisy_action, gt_action_cond=action,
        chunk_horizon=horizon, world_horizon=horizon,
        noisy_future_state=noisy_state, action_timestep=action_sigma,
        wm_timestep=video_sigma, context_mask=context_mask, image_token_mask=batch.get("image_token_mask"),
        state_dim_mask=batch.get("state_dim_mask"), embodiment_id=batch.get("embodiment_id"), **reward_interval)
    reward = batch["reward_target"].to(device=device, dtype=torch.float32).reshape(count, 1)
    cont = batch["cont"].to(device=device, dtype=torch.float32).reshape(count, 1)
    if reward_window.mode != REWARD_MODE:
        raise ValueError('Stage2 predicts a linear-MSE reward')
    if (not bool(torch.isfinite(reward).all()) or not bool(torch.isfinite(cont).all())
            or not bool(((reward >= 0) & (reward <= 1)).all())
            or not bool(((cont == 0) | (cont == 1)).all())):
        raise ValueError("Stage2 reward targets must lie in [0,1]; cont stays binary")
    return paired_supervised_losses(
        prediction, batch, image_target=target_image, state_target=target_state, action_target=target_action,
        video_weight=training_weight(video_scheduler, video_sigma),
        action_weight=training_weight(action_scheduler, action_sigma),
        reward_window=reward_window, window=paired_window, reward_mode=REWARD_MODE, gamma=gamma,
        cont_window=cont_window, compute_action_loss=compute_action_loss)
