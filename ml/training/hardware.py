"""Hardware helpers for training on CPU/MPS/CUDA."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TorchConfig:
    device: torch.device
    dtype: torch.dtype
    fp16: bool
    bf16: bool


def _resolve_device(choice: str) -> torch.device:
    normalized = (choice or "auto").lower()
    if normalized == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if normalized == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if normalized == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_dtype(choice: str, device: torch.device) -> torch.dtype:
    normalized = (choice or "auto").lower()
    if normalized == "fp16":
        return torch.float16
    if normalized == "bf16":
        return torch.bfloat16
    if normalized == "fp32":
        return torch.float32
    if device.type in {"cuda", "mps"}:
        return torch.float16
    return torch.float32


def configure_torch(device_choice: str = "auto", dtype_choice: str = "auto") -> TorchConfig:
    device = _resolve_device(device_choice)
    if device.type == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    dtype = _resolve_dtype(dtype_choice, device)
    fp16 = device.type == "cuda" and dtype == torch.float16
    bf16 = device.type == "cuda" and dtype == torch.bfloat16
    return TorchConfig(device=device, dtype=dtype, fp16=fp16, bf16=bf16)
