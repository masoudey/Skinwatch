"""Abstract base class and ONNX mixin for all inference pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Generic, TypeVar

from loguru import logger

from ml.inference.hardware import get_inference_device, get_onnx_providers
from ml.training.hardware import TorchConfig

T_in = TypeVar("T_in")
T_out = TypeVar("T_out")


class BasePipeline(ABC, Generic[T_in, T_out]):
    """Common interface that every modality pipeline must implement.

    Subclasses implement :meth:`load`, :meth:`predict`, and
    :meth:`predict_batch`.  The base class manages device/dtype
    configuration and a ``_loaded`` flag to guard against use before
    loading.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.torch_cfg: TorchConfig = get_inference_device(device, dtype)
        self._loaded: bool = False

    # ── public helpers ──────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        """Load the model lazily on first use."""
        if not self._loaded:
            logger.info("Loading pipeline {} from {}", type(self).__name__, self.model_path)
            self.load()
            self._loaded = True
            logger.info("Pipeline {} ready on {}", type(self).__name__, self.torch_cfg.device)

    # ── abstract interface ──────────────────────────────────────────────

    @abstractmethod
    def load(self) -> None:
        """Load model artifacts into memory."""

    @abstractmethod
    def predict(self, inputs: T_in) -> T_out:
        """Run inference on a single sample."""

    @abstractmethod
    def predict_batch(self, inputs: list[T_in]) -> list[T_out]:
        """Run inference on a batch of samples."""


class ONNXMixin:
    """Mixin that provides an ONNX Runtime session loader.

    Expects ``self.torch_cfg`` to be set (provided by :class:`BasePipeline`).
    """

    def _load_onnx_session(self, onnx_path: str | Path):
        """Create an ``onnxruntime.InferenceSession`` with provider auto-selection."""
        import onnxruntime as ort

        onnx_path = Path(onnx_path)
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        torch_cfg: TorchConfig = getattr(self, "torch_cfg")
        providers = get_onnx_providers(torch_cfg.device.type)

        # Filter to actually-available providers to avoid ORT warnings.
        available = set(ort.get_available_providers())
        providers = [p for p in providers if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 4

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=providers,
        )
        logger.info(
            "Loaded ONNX session from {} with providers {}",
            onnx_path.name,
            session.get_providers(),
        )
        return session
