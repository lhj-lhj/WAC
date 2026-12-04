"""FLUX.2 AE and Qwen3 text encoders, shared by cache generation and online inference.

One encoder per image profile turns the pixels of :mod:`wac.dataloader.images` into latent tokens
``[N, tokens, 128]``; the AE must be the official weights in eval mode and bfloat16.
"""

from __future__ import annotations

from threading import RLock
from pathlib import Path

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from einops import rearrange


# FLUX.2-klein Qwen3 conditioning concatenates these three hidden layers.
OUTPUT_LAYERS_QWEN3 = (9, 18, 27)
MAX_LENGTH = 512


class TextEmbedder(nn.Module):
    """Use the official FLUX.2 Qwen3 forward with local component folders."""

    def __init__(self, checkpoint: str | Path, device: torch.device | str) -> None:
        super().__init__()
        checkpoint = Path(checkpoint)
        device = torch.device(device)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint / "text_encoder",
            # Match the official FLUX.2 Qwen3 loader. Passing a torch dtype
            # through Transformers' newer ``dtype=`` alias mutates the config
            # before it is logged and breaks older versions whose JSON encoder
            # cannot serialize ``torch.dtype``.
            torch_dtype=None,
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).eval()
        self.model.requires_grad_(False)
        self.model.to(device=device, dtype=torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint / "tokenizer",
            local_files_only=True,
        )
        self.max_length = MAX_LENGTH

    @torch.no_grad()
    def encode_with_mask(self, prompts: list[str]) -> tuple[Tensor, Tensor]:
        """Hidden states ``[B, 512, 7680]`` (the FLUX.2 output layers, concatenated) and the token mask.

        Prompts go through the chat template without thinking and are padded to 512 tokens.
        """
        rendered = [self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ) for prompt in prompts]
        encoded = self.tokenizer(
            rendered, return_tensors="pt", padding="max_length", truncation=True,
            max_length=self.max_length,
        )
        input_ids = encoded.input_ids.to(self.model.device)
        attention_mask = encoded.attention_mask.to(self.model.device)
        output = self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, use_cache=False,
        )
        hidden = torch.stack([output.hidden_states[k] for k in OUTPUT_LAYERS_QWEN3], dim=1)
        return rearrange(hidden, "b c l d -> b l (c d)"), attention_mask.bool()


_VAE_LOCK = RLock()


@torch.inference_mode()
def encode_g3_image_tokens(vae, images: Tensor) -> Tensor:
    """``g3`` mosaics ``[N, 3, 288, 256]`` -> tokens ``[N, 288, 128]`` (the 18x16 grid, row major)."""
    parameter = next(vae.parameters())
    if vae.training or parameter.dtype != torch.bfloat16:
        raise ValueError("g3 image encoding requires eval-mode BF16 AE")
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, 288, 256):
        raise ValueError("Expected g3 pixels [N,3,288,256]")
    with _VAE_LOCK:
        latents = vae.encode(images.to(device=parameter.device, dtype=parameter.dtype))
    tokens = latents.flatten(2).transpose(1, 2).contiguous()
    if tuple(tokens.shape[1:]) != (288, 128):
        raise ValueError(f"Unexpected official AE token grid: {tuple(tokens.shape)}")
    return tokens


@torch.inference_mode()
def encode_multiview_image_tokens(vae, images: Tensor) -> Tensor:
    """Separately encoded views ``[N, views, 3, 256, 256]`` -> tokens ``[N, 256 * views, 128]``, view by view."""
    parameter = next(vae.parameters())
    if vae.training or parameter.dtype != torch.bfloat16:
        raise ValueError("Multiview encoding requires the official eval-mode BF16 AE")
    if images.ndim != 5 or images.shape[1] not in (2,3) or tuple(images.shape[2:]) != (3,256,256):
        raise ValueError("Expected [N,2-or-3,3,256,256] physical camera pixels")
    count, views = images.shape[:2]
    with _VAE_LOCK:
        latents = vae.encode(images.reshape(count*views,3,256,256).to(parameter))
    if tuple(latents.shape) != (count*views,128,16,16):
        raise ValueError(f"Unexpected per-camera official AE grid: {tuple(latents.shape)}")
    tokens = latents.flatten(2).transpose(1,2).contiguous().reshape(count,256*views,128)
    if not bool(torch.isfinite(tokens).all()):
        raise ValueError("Nonfinite multiview AE tokens")
    return tokens
