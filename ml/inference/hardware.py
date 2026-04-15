"""Inference-specific hardware helpers.

Re-uses ``ml.training.hardware.configure_torch`` and adds ONNX Runtime
execution-provider resolution so that ONNX sessions automatically pick
the fastest available backend (CUDA > CoreML/MPS > CPU).
"""

from __future__ import annotations

from ml.training.hardware import TorchConfig, configure_torch


def get_onnx_providers(device_type: str = "cpu") -> list[str]:
    """Return an ordered list of ONNX Runtime execution providers for *device_type*.

    Parameters
    ----------
    device_type:
        ``torch.device(...).type`` string – ``"cuda"``, ``"mps"``, or ``"cpu"``.
    """
    if device_type == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device_type == "mps":
        # CoreML EP gives acceleration on Apple Silicon.
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def get_inference_device(
    device_choice: str = "auto",
    dtype_choice: str = "auto",
) -> TorchConfig:
    """Thin wrapper around ``configure_torch`` with inference-friendly defaults.

    On Apple-Silicon MPS the dtype is forced to fp32 because many inference
    operators (e.g. layer-norm in DistilBERT) do not yet support fp16 on MPS.
    """
    cfg = configure_torch(device_choice, dtype_choice)
    # MPS fp16 is unreliable for many transformers ops – fall back to fp32.
    if cfg.device.type == "mps" and dtype_choice == "auto":
        import torch

        return TorchConfig(
            device=cfg.device,
            dtype=torch.float32,
            fp16=False,
            bf16=False,
        )
    return cfg
