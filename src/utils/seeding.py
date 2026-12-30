"""Deterministic RNG seeding and automatic device/precision selection."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def seed_everything(seed: int, deterministic_cuda: bool = False) -> None:
    """Seed Python, NumPy, PyTorch CPU, and CUDA RNGs deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def get_device(preferred: Optional[str] = None) -> torch.device:
    """Auto-detect best available compute device (cuda > mps > cpu)."""
    dev: torch.device
    if preferred and preferred != "auto":
        if preferred == "cuda" and torch.cuda.is_available():
            dev = torch.device("cuda")
        elif preferred == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    if dev.type == "cpu":
        # Prevent OpenMP thread oversubscription on small Transformer matrices (~6x speedup on CPU)
        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)
    return dev


def get_autocast_dtype(device: torch.device) -> Optional[torch.dtype]:
    """Return optimal autocast dtype for the given device, or None for fp32."""
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return None
