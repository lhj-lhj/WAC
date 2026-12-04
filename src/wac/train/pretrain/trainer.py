"""Stage1 joint pretraining: actor, world model and critic heads on one FLUX backbone."""

from __future__ import annotations

from dataclasses import asdict, replace

import torch
from torch import Tensor
from flux2.model import Flux2Params

from wac.config.pretrain import TrainConfig, dump_config
from wac.dataloader import build_dataset, build_sampler
from wac.model.padding import element_mask, mask_value
from wac.train.trainer import Trainer
from wac.train.utils.checkpointing import describe_model
from wac.train.utils.schedule import frozen_until, warmup_cosine
from wac.model.flow import add_noise_and_target, sample_training_sigma, training_weight
from wac.model.position_ids import REF_IMAGE_TIME_ID, TARGET_IMAGE_TIME_ID, image_position_ids, text_position_ids
from wac.model.pretrained import configure_trainable_parameters, load_backbone_checkpoint
from wac.model.runtime import RewardSpec
from wac.train.objectives.losses import (
    ContinuationWindow, RewardWindow, SuccessRates, continuation_mask, masked_action_mse, masked_bce_with_logits, masked_mse,
)
from wac.train.pretrain.optimizer import build_optimizer_param_groups
from wac.dataloader.rewards import stage1_reward_spec

METRIC_NAMES = {"image_loss": "train/loss_video", "action_loss": "train/loss_action",
                "future_state_loss": "train/loss_future_state", "reward_loss": "train/loss_reward",
                "cont_loss": "train/loss_cont", "value_loss": "train/loss_value", "q_loss": "train/loss_q"}


class WACTrainer(Trainer):
    def __init__(self, config: TrainConfig, *, test_only: bool = False) -> None:
        d, o, obj = config.data, config.optimization, config.objectives
        self.config, self.test_only = config, test_only
        self.horizon, self.world_horizon, self.execution_horizon = d.horizons
        self.grid = (d.latent_grid_height, d.latent_grid_width)
        self.loss_weights = dict(obj.loss_weights)
        self.reward_spec = stage1_reward_spec(asdict(obj))
        self.paired = obj.paired_value_td
        self.action_scheduler = config.action_flow.training_scheduler()
        self.video_scheduler = config.video_flow.training_scheduler()
        self.missing_reward_updates = self.missing_cont_updates = 0
        tracker = dict(name=o.run_name, **({"entity": o.tracker_entity} if o.tracker_entity else {}))
        super().__init__(
            output=config.paths.output, max_steps=o.max_steps, microbatch=o.microbatch, accumulation=o.accumulation,
            mixed_precision="bf16", max_grad_norm=o.max_grad_norm, seed=o.seed, num_workers=o.num_workers,
            log_interval=o.log_interval, log_with=o.log_with, tracker_project=o.tracker_project,
            tracker_init=dict(wandb=tracker), tracker_config=dump_config(config),
            checkpoint_interval=o.checkpoint_interval, checkpoint_keep=o.checkpoint_total_limit)
        if self.ranks != len(o.gpus):
            raise RuntimeError(f"Launched with {self.ranks} processes but the config lists {len(o.gpus)} GPUs")

    # ------------------------------------------------------------------ construction
    def build_dataset(self):
        return build_dataset(self.config)

    def build_sampler(self, dataset):
        return build_sampler(self.config, dataset, ranks=self.ranks)

    def build_model(self):
        config, d, m = self.config, self.config.data, self.config.model
        model, report = load_backbone_checkpoint(
            str(config.paths.flux_checkpoint / "flux-2-klein-base-4b.safetensors"),
            params=Flux2Params(**m.flux_params), action_dim=d.action_dim, state_dim=d.state_dim,
            expert_hidden_dim=m.expert_hidden_dim, action_expert_mlp_ratio=m.action_expert_mlp_ratio,
            chunk_horizon=self.horizon, world_horizon=self.world_horizon, embodiments=m.embodiments, action_embodiment=m.action_embodiment,
            image_layout=config.profile.image_layout, state_tokens=m.state_tokens, future_state_tokens=m.future_state_tokens, world_q=self.loss_weights.get("q_loss", 0) > 0,
            reward=RewardSpec(mode=self.reward_spec["mode"], aggregation=self.reward_spec.get("aggregation", "frame"),
                              smoothing=self.reward_spec["smoothing"], terminal_value="zero" if self.paired else None),
            device=self.device, dtype=self.dtype)
        model.configure_inference(replace(m.inference, flow=config.action_flow, world_flow=config.video_flow))
        if model.reward.mode == "linear_mse":
            with torch.no_grad():
                model.reward_out.weight.zero_()
        configure_trainable_parameters(model, "world_policy")
        if self.paired:
            from wac.train.objectives.paired_td import configure_critic_heads
            configure_critic_heads(model, value=self.loss_weights["value_loss"] > 0, q=False)
        if m.gradient_checkpointing:
            model.enable_gradient_checkpointing()
        else:
            model.disable_gradient_checkpointing()
        model.train()
        if self.is_main_process:
            self.logger.info("%s model from %s: FLUX params=%d, action_dim=%d, state_dim=%d, horizon=%d/%d/%d",
                             d.dataset_profile, report.checkpoint, report.checkpoint_parameters, d.action_dim,
                             d.state_dim, self.horizon, self.world_horizon, self.execution_horizon)
        return model

    def build_optimizer(self, model):
        o = self.config.optimization
        groups = build_optimizer_param_groups(model, base_lr=o.lr, robot_lr=o.robot_lr)
        return torch.optim.AdamW(groups, lr=o.lr, betas=(.9, .95), eps=1e-8, weight_decay=o.weight_decay,
                                 fused=True, foreach=False)

    def lr_lambdas(self, optimizer):
        o = self.config.optimization
        schedule = warmup_cosine(o.warmup_steps, o.max_steps, o.min_lr_ratio)
        names = [group.get("name") for group in optimizer.param_groups]
        if o.backbone_freeze_steps and "flux_backbone" not in names:
            raise ValueError("Backbone freeze requested but the optimizer has no flux_backbone group")
        return [frozen_until(o.backbone_freeze_steps, schedule, o.backbone_warmup_steps) if name == "flux_backbone" else schedule
                for name in names]

    def on_prepared(self) -> None:
        from wac.train.utils.seeding import set_global_seed
        # Seed noise / timestep draws per rank only now, so model initialization is rank independent.
        set_global_seed(self.seed)
        self.logger.info("Training RNG: base_seed=%d rank=%d process_seed=%d", self.seed, self.rank, torch.initial_seed())

    # ------------------------------------------------------------------ checkpoints
    def checkpoint_metadata(self) -> dict:
        return dict(stage="pretrain", config=dump_config(self.config), test_only=self.test_only,
                    **describe_model(self.raw_model))

    def state_dict(self) -> dict:
        return dict(super().state_dict(), missing_reward_updates=self.missing_reward_updates,
                    missing_cont_updates=self.missing_cont_updates)

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.missing_reward_updates = state.get("missing_reward_updates", 0)
        self.missing_cont_updates = state.get("missing_cont_updates", 0)

    # ------------------------------------------------------------------ one optimizer step
    def begin_update(self, window: list[dict]) -> None:
        """Class counts for balanced reward / continuation losses span the whole optimizer step."""
        obj = self.config.objectives
        gather = lambda key: torch.cat([batch[key].reshape(-1) for batch in window])
        self._paired_window = None
        if self.paired:
            from wac.train.objectives.paired_td import PairedLossWindow
            actor_window = [dict(batch, action_valid_mask=batch["action_imitation_mask"])
                            if "action_imitation_mask" in batch else batch for batch in window]
            self._paired_window = PairedLossWindow(
                actor_window, device=self.device, accumulation=self.accumulation, count_failed=False)
        self._reward_window = RewardWindow(
            gather("reward_target"), alpha=obj.reward_balance_alpha, accumulation=self.accumulation,
            mode=self.reward_spec["mode"], sample_mask=torch.cat([
                b["current_loss_mask"] & b.get("outcome_known", torch.ones_like(b["current_loss_mask"]))
                for b in window]) if self.paired else None)
        self._cont_window = None
        self._success_rates = None
        if self.config.model.success_threshold is not None:
            self._success_rates = SuccessRates(device=self.device, threshold=self.raw_model.inference.success_threshold,
                                               window_frames=obj.reward_smoothing["window_frames"])
        if obj.cont_balance_alpha is not None:
            self._cont_window = ContinuationWindow(
                gather("cont"), sample_mask=torch.cat([continuation_mask(batch, self.device) for batch in window]),
                alpha=obj.cont_balance_alpha, accumulation=self.accumulation)

    def end_update(self) -> dict[str, float]:
        metrics = self._reward_window.finish()
        self.missing_reward_updates += self._reward_window.missing
        metrics["reward/missing_class_updates"] = self.missing_reward_updates
        if self._success_rates is not None:
            metrics.update(self._success_rates.finish())
        if self._cont_window is not None:
            metrics.update(self._cont_window.finish())
            self.missing_cont_updates += self._cont_window.missing
            metrics["cont/missing_class_updates"] = self.missing_cont_updates
        if self._paired_window is not None:
            metrics.update(self._paired_window.metrics())
        return metrics

    def forward_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        obj, weights = self.config.objectives, self.loss_weights
        h, wh = batch["chunk_horizon"].reshape(-1), batch.get("world_horizon", batch["chunk_horizon"]).reshape(-1)
        if not bool((h == self.horizon).all()) or not bool((wh == self.world_horizon).all()):
            raise ValueError("Batch actor / world horizon differs from the model")
        cast = lambda key: batch[key].to(dtype=self.dtype)
        context, current, future, action = cast("context"), cast("current_latents"), cast("future_latents"), cast("action")
        state, future_state = cast("state").unsqueeze(1), cast("future_state").unsqueeze(1)
        if current.shape[1] != self.grid[0] * self.grid[1] or future.shape[1] != current.shape[1]:
            raise ValueError("FLUX image cache token count mismatch")
        count = action.shape[0]
        action_sigma = sample_training_sigma(self.action_scheduler, count, self.device, self.dtype)
        video_sigma = sample_training_sigma(self.video_scheduler, count, self.device, self.dtype)
        actor_action = cast("actor_action") if "actor_action" in batch else action
        noisy_action, target_action = add_noise_and_target(self.action_scheduler, actor_action, action_sigma)
        noisy_image, target_image = add_noise_and_target(self.video_scheduler, future, video_sigma)
        noisy_state, target_state = add_noise_and_target(self.video_scheduler, future_state, video_sigma)
        # Absent arms / cameras stay normalized zero after noising.
        noisy_action = mask_value(noisy_action, batch, "action")
        noisy_state = mask_value(noisy_state, batch, "state")
        noisy_image = mask_value(noisy_image, batch, "image")
        if "action_imitation_mask" in batch:
            batch = dict(batch, action_valid_mask=batch["action_imitation_mask"])
        action_time = action_sigma
        image_ids = lambda time: image_position_ids(
            count, grid_height=self.grid[0], grid_width=self.grid[1], time_coord=torch.full_like(h, time),
            device=self.device, view_count=self.config.profile.views)
        prediction = self.model(
            context=context, context_ids=text_position_ids(count, context.shape[1], self.device),
            current_latents=current, current_ids=image_ids(REF_IMAGE_TIME_ID),
            noisy_future_latents=noisy_image, future_ids=image_ids(TARGET_IMAGE_TIME_ID),
            state=state, noisy_pred_action=noisy_action, gt_action_cond=action[:, :self.world_horizon],
            chunk_horizon=h, world_horizon=wh, noisy_future_state=noisy_state,
            action_timestep=action_time, wm_timestep=video_sigma, context_mask=batch["context_mask"].bool(),
            image_token_mask=batch.get("image_token_mask"), embodiment_id=batch.get("embodiment_id"),
            state_dim_mask=batch.get("state_dim_mask"),
            **({"reward_window": batch["reward_window"]} if "reward_window" in batch else {}))
        if self._success_rates is not None:
            self._success_rates.update(prediction.reward, batch)
        action_weight = training_weight(self.action_scheduler, action_sigma)
        video_weight = training_weight(self.video_scheduler, video_sigma)
        if self.paired:
            from wac.train.objectives.paired_td import paired_supervised_losses
            return paired_supervised_losses(
                prediction, batch, image_target=target_image, state_target=target_state, action_target=target_action,
                video_weight=video_weight, action_weight=action_weight, reward_window=self._reward_window,
                window=self._paired_window, reward_mode=self.reward_spec["mode"],
                cont_window=self._cont_window, reward_enabled=weights["reward_loss"] > 0,
                cont_enabled=weights["cont_loss"] > 0, value_target=obj.td.mode,
                **({"gamma_step": obj.td.discount} if obj.td.mode == "step_cost" else {"gamma": obj.td.discount}),
                train_world_q=weights["q_loss"] > 0)
        losses = {
            "image_loss": masked_mse(prediction.image, target_image, sample_weight=video_weight,
                                     element_mask=element_mask(batch, "image_token_mask", target_image)),
            "action_loss": masked_action_mse(prediction.action, target_action, batch["action_valid_mask"],
                                             batch["action_loss_mask"], sample_weight=action_weight,
                                             dimension_mask=batch.get("action_dim_mask")),
        }
        if weights["future_state_loss"] > 0:
            state_mask = element_mask(batch, "state_dim_mask", target_state)
            losses["future_state_loss"] = masked_mse(
                prediction.future_state, target_state, sample_weight=video_weight, element_mask=state_mask)
        if weights["reward_loss"] > 0:
            target = batch["reward_target"].float()
            if prediction.reward.shape != target.shape or target.shape != (count, 1):
                raise ValueError("R_t must have one current-frame output and target per sample")
            losses["reward_loss"] = self._reward_window.loss(prediction.reward, target)
        if weights["cont_loss"] > 0:
            target = cast("cont")
            if prediction.cont.shape != target.shape or target.shape != (count, 1):
                raise ValueError("U_t must have one current-frame logit and target per sample")
            losses["cont_loss"] = (
                self._cont_window.loss(prediction.cont, target, continuation_mask(batch, self.device))
                if self._cont_window is not None
                else masked_bce_with_logits(prediction.cont, target, sample_mask=batch["cont_loss_mask"]))
        return losses

    def metrics(self, losses: dict[str, float]) -> dict[str, float]:
        """Weighted objective contributions, under the tracker keys shared with ImageWAM."""
        metrics = {METRIC_NAMES[name]: value * float(self.loss_weights[name]) for name, value in losses.items()}
        metrics["train/loss_total"] = sum(metrics.values())
        metrics["train/loss_shared"] = metrics["train/loss_action"] + metrics["train/loss_video"]
        return metrics
