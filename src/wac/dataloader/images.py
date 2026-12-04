"""Camera pixels -> AE inputs, and the latent cache files of an image profile.

Each image profile has one pixel transform, shared by cache generation and online inference, so
cached and live latents are identical:

===========================  ====================================  =================================
profile                      pixel transform                       AE input -> latent tokens
===========================  ====================================  =================================
``g3``                       :func:`build_g3_vae_input`            one 288x256 mosaic -> 18x16
``dexjoco_mixed_rgb3``       :func:`build_dexjoco_vae_input`       2-3 views of 256x256 -> 16x16 each
===========================  ====================================  =================================

A latent cache file holds one episode as bfloat16 ``[frames, tokens, 128]``; its shape is checked
against the profile when it is read (:func:`load_image_cache`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as transforms_F

from wac.dataloader.cache import load_cache

BILINEAR = transforms_F.InterpolationMode.BILINEAR
LATENT_CHANNELS = 128

# Source cameras of the two mosaic profiles, in the order head, left wrist, right wrist.
VIEW_KEYS = ("observation.images.head", "observation.images.wrist_left", "observation.images.wrist_right")


@dataclass(frozen=True)
class ImageProfile:
    """Layout of the AE input and of the cached latents of one frame."""
    view_keys: tuple[str, ...]
    canvas_hw: tuple[int, int]         # AE input size (per view for separately encoded views)
    latent_grid_hw: tuple[int, int]    # token grid of a whole cached frame

    @property
    def tokens(self) -> int:
        return self.latent_grid_hw[0] * self.latent_grid_hw[1]


PROFILES = {
    # Three cameras in one compact mosaic (RoboTwin).
    "g3": ImageProfile(view_keys=VIEW_KEYS, canvas_hw=(288, 256), latent_grid_hw=(18, 16)),
    # DexJoCo: every real view is encoded on its own and the views are stacked; an absent left wrist
    # is a zero latent.
    "dexjoco_mixed_rgb3": ImageProfile(view_keys=("primary", "wrist", "wrist_left"), canvas_hw=(256, 256),
                                       latent_grid_hw=(48, 16)),
}


# ---------------------------------------------------------------------------------------------- pixels
def _rgb_thwc(value) -> np.ndarray:
    """Any RGB frame or batch (CHW / HWC / NCHW / NHWC; uint8 or float in [0, 1]) as uint8 ``[N, H, W, 3]``."""
    value = torch.as_tensor(value).detach().cpu()
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if value.ndim != 4:
        raise ValueError("RGB must be CHW/HWC or NCHW/NHWC")
    if value.shape[-1] != 3 and value.shape[1] == 3:
        value = value.permute(0, 2, 3, 1)
    if value.shape[-1] != 3:
        raise ValueError("RGB needs three channels")
    if value.dtype != torch.uint8:
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError("RGB must be uint8 or finite float in [0,1]")
        if value.numel() and (value.min() < 0 or value.max() > 1):
            raise ValueError("floating RGB must be in [0,1]")
        # Live clients send uint8 / 255: round, so that a float image of integer pixels is not
        # truncated to the preceding integer.
        value = value.mul(255).round().to(torch.uint8)
    return np.ascontiguousarray(value.numpy())


def _unit_float(frames: np.ndarray) -> torch.Tensor:
    """uint8 ``[N, H, W, 3]`` as float32 ``[N, 3, H, W]`` in [0, 1]."""
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32) / 255.0


def _mosaic_views(views) -> dict[str, np.ndarray]:
    raw = {key: _rgb_thwc(views[key]) for key in VIEW_KEYS}
    lengths = {value.shape[0] for value in raw.values()}
    if len(lengths) != 1 or not next(iter(lengths)):
        raise ValueError("camera batch lengths must agree and be nonempty")
    return raw


def _mosaic(head: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The head view above the two wrist views side by side."""
    return torch.cat((head, torch.cat((left, right), dim=-1)), dim=-2)


def build_g3_vae_input(views) -> torch.Tensor:
    """``g3`` pixels ``[N, 3, 288, 256]`` in [-1, 1] from the three :data:`VIEW_KEYS` cameras.

    Every camera is first resized to 240x320 and then to its tile (head 192x256, wrists 96x128),
    both antialiased bilinear, exactly as when the layout was certified.
    """
    raw = _mosaic_views(views)
    cameras = []
    for key, size in zip(VIEW_KEYS, ((192, 256), (96, 128), (96, 128)), strict=True):
        frames = transforms_F.resize(_unit_float(raw[key]), [240, 320], interpolation=BILINEAR, antialias=True)
        cameras.append(transforms_F.resize(frames, list(size), interpolation=BILINEAR, antialias=True))
    composite = _mosaic(*cameras)
    assert tuple(composite.shape[-2:]) == PROFILES["g3"].canvas_hw
    return transforms_F.normalize(composite, mean=[0.5] * 3, std=[0.5] * 3)


def build_dexjoco_vae_input(views, *, keys=("primary", "wrist")) -> torch.Tensor:
    """``dexjoco_mixed_rgb3`` pixels ``[N, views, 3, 256, 256]`` in [-1, 1], one entry per real camera in ``keys``.

    Each physical 640x640 view is resized on its own (antialiased bilinear) and later encoded on
    its own; a camera the robot does not have is never invented here.
    """
    arrays = [_rgb_thwc(views[name]) for name in keys]
    if len({array.shape[0] for array in arrays}) != 1 or not arrays[0].shape[0]:
        raise ValueError("DexJoCo camera frame counts must agree and be nonempty")
    images = []
    for array in arrays:
        value = torch.from_numpy(array).permute(0, 3, 1, 2).float().div(255)
        value = transforms_F.resize(value, [256, 256], interpolation=BILINEAR, antialias=True)
        images.append(transforms_F.normalize(value, mean=[.5] * 3, std=[.5] * 3))
    return torch.stack(images, dim=1)


# ---------------------------------------------------------------------------------------------- latent cache
def save_image_cache(tokens: torch.Tensor, path: str | Path, *, profile: str) -> None:
    """Write one episode of latents ``[frames, tokens, 128]`` as bfloat16; the file appears complete or not at all."""
    path = Path(path)
    value = tokens.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    expected = (PROFILES[profile].tokens, LATENT_CHANNELS)
    if value.ndim != 3 or tuple(value.shape[1:]) != expected or not bool(torch.isfinite(value).all()):
        raise ValueError(f"Latents of profile {profile} must be finite [frames, {expected[0]}, {expected[1]}], "
                         f"got {list(value.shape)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_image_cache(path: str | Path, length: int | None = None, *, profile: str) -> torch.Tensor:
    """Memory-map the latents of one episode and check them against the profile (and ``length`` frames)."""
    value = load_cache(path, "image cache")
    expected = (PROFILES[profile].tokens, LATENT_CHANNELS)
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.bfloat16 or value.ndim != 3
            or tuple(value.shape[1:]) != expected or (length is not None and value.shape[0] != length)):
        found = f"{value.dtype} {list(value.shape)}" if isinstance(value, torch.Tensor) else type(value).__name__
        frames = "frames" if length is None else length
        raise ValueError(f"Image cache {path}: expected bfloat16 [{frames}, {expected[0]}, {expected[1]}] "
                         f"for profile {profile}, got {found}")
    return value


def has_image_cache(path: str | Path, length: int | None = None, *, profile: str) -> bool:
    """Whether a readable latent cache of the right shape exists (cache preparation resumes on this)."""
    try:
        load_image_cache(path, length, profile=profile)
    except (FileNotFoundError, ValueError):
        return False
    return True
