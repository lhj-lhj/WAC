"""On-disk layout of the per-episode caches.

A cache directory holds ``images/episode_<id>.pt`` (AE latents, see :mod:`wac.dataloader.images`)
and ``text/episode_<id>.pt`` (Qwen hidden states of the episode's prompt). A language cache file
is a dict ``{"text_hidden_states": bfloat16 [512, 7680], "text_attention_mask": bool [512]}``.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import Tensor

LATENT_FOLDER_NAME = "images"
# The prompt that is encoded for an instruction.
PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"
CONTEXT_SHAPE = (512, 7680)


def format_prompt(task: str) -> str:
    return PROMPT_TEMPLATE.format(task=str(task).strip())


def episode_cache_path(task_dir: str | Path, episode_index: int) -> Path:
    return Path(task_dir) / LATENT_FOLDER_NAME / f"episode_{episode_index:06d}.pt"


def episode_language_context_path(task_dir: str | Path, episode_index: int) -> Path:
    """Language cache file of an episode.

    ``DEXRSI_LANGUAGE_CACHE_ROOT`` redirects the lookup to another cache root, so that a new image
    cache can reuse an existing language cache.
    """
    task_dir = os.environ.get("DEXRSI_LANGUAGE_CACHE_ROOT", task_dir)
    return Path(task_dir) / "text" / f"episode_{episode_index:06d}.pt"


def load_cache(path: str | Path, what: str):
    """Memory-map a cache file; a missing file is ``FileNotFoundError``, an unreadable one ``ValueError``."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except FileNotFoundError:
        raise
    except Exception as error:
        raise ValueError(f"Unreadable {what}: {path}") from error


def crop_language_context(context: Tensor, mask: Tensor, tokens: int | None = None) -> tuple[Tensor, Tensor]:
    """Keep the first ``tokens`` positions; only right padding may be removed."""
    if tokens is None:
        return context, mask
    if (type(tokens) is not int or context.ndim != 2 or mask.dtype != torch.bool
            or mask.shape != context.shape[:1] or not 1 <= tokens <= context.shape[0]):
        raise ValueError("Invalid language-context crop")
    if bool(mask[tokens:].any()):
        raise ValueError("Language crop would discard valid tokens; re-audit the task prompts")
    return context[:tokens], mask[:tokens]


def read_language_context(path: str | Path, tokens: int | None = None) -> tuple[Tensor, Tensor]:
    """Hidden states and mask of a language cache file, cropped to ``tokens``."""
    payload = load_cache(path, "language cache")
    try:
        context, mask = payload["text_hidden_states"], payload["text_attention_mask"]
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(f"Language cache without text_hidden_states / text_attention_mask: {path}") from error
    if (context.dtype != torch.bfloat16 or tuple(context.shape) != CONTEXT_SHAPE
            or mask.dtype != torch.bool or tuple(mask.shape) != CONTEXT_SHAPE[:1]):
        raise ValueError(
            f"Language cache {path}: expected bfloat16 {list(CONTEXT_SHAPE)} hidden states and a bool [512] mask, "
            f"got {context.dtype} {list(context.shape)} and {mask.dtype} {list(mask.shape)}")
    return crop_language_context(context, mask, tokens)


def has_language_cache(path: str | Path) -> bool:
    """Whether a readable language cache of the right shape exists (cache preparation resumes on this)."""
    try:
        read_language_context(path)
    except (FileNotFoundError, ValueError):
        return False
    return True
