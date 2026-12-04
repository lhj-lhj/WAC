"""Per-rank seeding of the training noise streams."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def global_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", os.environ.get("LOCAL_RANK", "0"))))


def set_global_seed(seed: int) -> int:
    """Seed Python, NumPy and torch (CPU and CUDA) with ``seed + rank``; returns that process seed.

    Every rank draws different flow times and noise, while the run as a whole is reproducible.
    """
    if not 0 < seed < np.iinfo(np.uint32).max:
        raise ValueError("Seed must fit an unsigned 32-bit integer")
    process_seed = seed + global_rank()
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)
    return process_seed
