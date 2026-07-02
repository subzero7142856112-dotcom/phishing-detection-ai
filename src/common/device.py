"""
device.py — CUDA / CPU device selection.
"""
from __future__ import annotations

import torch


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the best available device."""
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device


def device_info(device: torch.device) -> str:
    """Human-readable device description."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        vram = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        return f"CUDA: {name} ({vram:.1f} GB VRAM)"
    return "CPU"


def is_fp16_safe(device: torch.device) -> bool:
    """Check whether FP16 training is safe on this device."""
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    major = torch.cuda.get_device_properties(idx).major
    return major >= 7  # Volta and above


def is_bf16_safe(device: torch.device) -> bool:
    """Check whether BF16 training is safe (Ampere+ only)."""
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    major = torch.cuda.get_device_properties(idx).major
    return major >= 8  # Ampere and above
