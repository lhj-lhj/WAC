"""Load the actor, optional adapted world model, and their training-time observation transforms."""
from pathlib import Path

import numpy as np
import torch
from flux2.autoencoder import AutoEncoder, AutoEncoderParams
from safetensors.torch import load_file

from wac.dataloader.base import FeatureNormalizer
from wac.dataloader.cache import crop_language_context, format_prompt
from wac.dataloader.dexjoco import TASKS, cameras, canonical_state, dual, feature_masks
from wac.dataloader.images import VIEW_KEYS, build_dexjoco_vae_input, build_g3_vae_input
from wac.inference.planning import choose
from wac.model.encoders import TextEmbedder, encode_g3_image_tokens, encode_multiview_image_tokens
from wac.train.utils.checkpointing import load_checkpoint, open_checkpoint, read_normalization_stats


def checkpoint(path, profile):
    record = open_checkpoint(path)
    if record.test_only or not record.config or record.config["data"]["dataset_profile"] != profile:
        raise ValueError(f"Expected a production {profile} checkpoint with embedded training config")
    stats = read_normalization_stats(record.directory)
    if not stats or "default" not in stats:
        raise ValueError(f"Missing single-source normalization statistics in {record.directory}")
    return record, stats["default"]


class Policy:
    def __init__(self, profile, *, actor, world, ae, text, mode, candidates=4, device="cuda:0"):
        self.profile, self.device = profile, torch.device(device)
        self.mode, self.candidates = mode, candidates
        record, stats = checkpoint(actor, profile)
        self.norm = FeatureNormalizer.from_payload(stats)
        self.world_norm = self.norm
        self.data = record.config["data"]
        self.execute = self.data.get("execution_horizon") or self.data["chunk_horizon"]

        def load(path):
            model = load_checkpoint(path, device=self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
            model.disable_gradient_checkpointing()
            return model

        self.actor = load(record.weights)
        self.world = self.actor
        world_record = record
        if world is not None:
            if mode != "wm-planning":
                raise ValueError("--world applies only to WM planning")
            world_record, world_stats = checkpoint(world, profile)
            normalization = FeatureNormalizer.from_payload(world_stats)
            if not self.norm.matches(normalization):
                self.world_norm = normalization
            if world_record.weights != record.weights:
                self.world = load(world_record.weights)
        if mode == "wm-planning":
            if self.world.world_horizon != self.execute or self.execute > self.actor.chunk_horizon:
                raise ValueError("Execution horizon must equal the world prediction horizon")
            if world_record.config["data"].get("context_tokens") != self.data.get("context_tokens"):
                raise ValueError("Actor and world model use different language context lengths")
        self.vae = AutoEncoder(AutoEncoderParams())
        self.vae.load_state_dict(load_file(str(ae)), strict=True)
        self.vae.to(device=self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.text = TextEmbedder(Path(text), self.device).eval()
        self.instruction = None
        self.reset(0)

    def _world_actions(self, actions):
        return self.world_norm.normalize_action(self.norm.denormalize_action(actions))

    def reset(self, seed):
        self.actor_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.planning_rng = torch.Generator(device=self.device).manual_seed(seed ^ 0x5A17)

    @torch.inference_mode()
    def predict(self, task, instruction, state, views):
        if not instruction.strip():
            raise ValueError("An episode instruction is required")
        if self.instruction != instruction:
            context, mask = self.text.encode_with_mask([format_prompt(instruction)])
            context, mask = crop_language_context(context[0], mask[0], self.data.get("context_tokens"))
            self.language = dict(context=context[None], context_mask=mask[None])
            self.instruction = instruction
        batch = dict(self.language)
        if self.profile == "robotwin50":
            pixels = build_g3_vae_input({key: views[name] for key, name in zip(VIEW_KEYS, ("head", "left", "right"))})
            latents = encode_g3_image_tokens(self.vae, pixels)
            width = 14
        else:
            if task not in TASKS:
                raise ValueError(f"Expected one of {TASKS}")
            mapping = cameras(task)
            pixels = build_dexjoco_vae_input({key: views[name] for key, name in mapping.items()}, keys=tuple(mapping))
            latents = encode_multiview_image_tokens(self.vae, pixels)
            sm, am, im = feature_masks(task)
            state = canonical_state(np.asarray(state)[:int(sm.sum())], task)
            if not dual(task):
                latents = torch.cat((latents, latents.new_zeros(1, 256, 128)), dim=1)
            for key, mask in (("state_dim_mask", sm), ("action_dim_mask", am), ("image_token_mask", im)):
                batch[key] = torch.as_tensor(mask, device=self.device)[None]
            width = int(am.sum())
        if np.ndim(state) != 1 or latents.shape[0] != 1:
            raise ValueError("Pass one state vector and one frame per camera")
        def normalized_state(normalizer):
            values = torch.as_tensor(normalizer.normalize_state(state), device=self.device, dtype=torch.bfloat16)[None]
            return values * batch["state_dim_mask"] if "state_dim_mask" in batch else values

        batch.update(state=normalized_state(self.norm), current_latents=latents)
        convert = self.world_norm is not self.norm
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            action, selected, scores = choose(self.actor, self.world, batch, mode=self.mode,
                                               candidates=self.candidates, actor_rng=self.actor_rng,
                                               planning_rng=self.planning_rng,
                                               world_state=normalized_state(self.world_norm) if convert else None,
                                               world_actions=self._world_actions if convert else None)
        result = self.norm.denormalize_action(action)[:self.execute, :width].cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite denormalized action")
        return result, selected, None if scores is None else scores.cpu().tolist()
