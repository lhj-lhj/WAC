"""Shared Stage1 and Stage2 flow matching and paired V/Q supervision."""

from __future__ import annotations

import torch

from wac.model.flow import add_noise_and_target, sample_training_sigma, training_weight
from wac.model.layout import REF_IMAGE_TIME_ID, TARGET_IMAGE_TIME_ID, image_position_ids, mask_value
from wac.train.losses import paired_supervised_losses


def paired_losses(model, batch: dict, *, action_scheduler, video_scheduler, world_horizon: int,
                  grid_height: int, grid_width: int, view_count: int = 1, gamma_step, reward_window,
                  paired_window, cont_window=None, compute_action_loss, train_world_q, cont_enabled) -> dict:
    """Use one noise draw per modality. World prediction always sees the recorded controls."""
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype

    def cast(key):
        return batch[key].to(device=device, dtype=dtype, non_blocking=True)

    context = cast("context")
    current, future = cast("current_latents"), cast("future_latents")
    state, future_state = cast("state").unsqueeze(1), cast("future_state").unsqueeze(1)
    action = cast("action")
    count = action.shape[0]
    action_sigma = sample_training_sigma(action_scheduler, count, device, dtype)
    video_sigma = sample_training_sigma(video_scheduler, count, device, dtype)
    noisy_action, target_action = add_noise_and_target(action_scheduler, action, action_sigma)
    noisy_image, target_image = add_noise_and_target(video_scheduler, future, video_sigma)
    noisy_state, target_state = add_noise_and_target(video_scheduler, future_state, video_sigma)
    noisy_action = mask_value(noisy_action, batch, "action")
    noisy_state = mask_value(noisy_state, batch, "state")
    noisy_image = mask_value(noisy_image, batch, "image")

    def image_ids(time):
        return image_position_ids(count, grid_height=grid_height, grid_width=grid_width, view_count=view_count,
                                  time_coord=torch.full((count,), time, device=device, dtype=torch.long),
                                  device=device)

    prediction = model(
        context=context,
        current_latents=current, current_ids=image_ids(REF_IMAGE_TIME_ID),
        noisy_future_latents=noisy_image, future_ids=image_ids(TARGET_IMAGE_TIME_ID),
        state=state, noisy_pred_action=noisy_action, gt_action_cond=action[:, :world_horizon],
        noisy_future_state=noisy_state, action_timestep=action_sigma,
        wm_timestep=video_sigma, context_mask=batch["context_mask"].to(device, torch.bool),
        image_token_mask=batch.get("image_token_mask"),
        state_dim_mask=batch.get("state_dim_mask"))
    return paired_supervised_losses(
        prediction, batch, image_target=target_image, state_target=target_state, action_target=target_action,
        video_weight=training_weight(video_scheduler, video_sigma),
        action_weight=training_weight(action_scheduler, action_sigma),
        reward_window=reward_window, window=paired_window, gamma_step=gamma_step,
        cont_window=cont_window, compute_action_loss=compute_action_loss,
        train_world_q=train_world_q, cont_enabled=cont_enabled)
