"""FLUX.2 position IDs shared by training and online inference."""

from __future__ import annotations

import torch
from torch import Tensor

# ImageWAM ImageWAM._prepare_flux2_inputs encodes the reference image at 10
# and the prediction target at 0 (ImageWAM G3 FLUX.2 path).
REF_IMAGE_TIME_ID = 10
TARGET_IMAGE_TIME_ID = 0


def text_position_ids(batch_size: int, length: int, device: torch.device) -> Tensor:
    ids = torch.zeros(batch_size, length, 4, device=device, dtype=torch.long)
    ids[:, :, 3] = torch.arange(length, device=device)
    return ids


def image_position_ids(
    batch_size: int,
    *,
    grid_height: int,
    grid_width: int,
    time_coord: Tensor,
    device: torch.device,
    view_count: int = 1,
) -> Tensor:
    if view_count < 1 or grid_height % view_count:
        raise ValueError("Image grid must contain complete per-view rows")
    if view_count > 1:
        return torch.cat([image_position_ids(batch_size, grid_height=grid_height//view_count,
            grid_width=grid_width, time_coord=time_coord+view, device=device)
            for view in range(view_count)],dim=1)
    height = torch.arange(grid_height, device=device)
    width = torch.arange(grid_width, device=device)
    spatial = torch.cartesian_prod(height, width)
    ids = torch.zeros(
        batch_size,
        grid_height * grid_width,
        4,
        device=device,
        dtype=torch.long,
    )
    ids[:, :, 0] = time_coord.to(device=device, dtype=torch.long).reshape(batch_size, 1)
    ids[:, :, 1:3] = spatial[None]
    return ids

