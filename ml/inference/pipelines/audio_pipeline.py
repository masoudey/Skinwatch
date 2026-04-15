"""Audio / ASR inference pipeline using Whisper.

Whisper is a seq2seq model whose ONNX export is fragile, so this
pipeline always uses native PyTorch.  It supports PEFT (LoRA) adapter
checkpoints produced by ``ml.training.audio.train_paralinguistics``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ml.inference.pipelines.base import BasePipeline

DEFAULT_SAMPLING_RATE = 16_000


@dataclass
class AudioResult:
    """Structured ASR output."""

    text: str
    language: str = "en"


class AudioPipeline(BasePipeline[np.ndarray, AudioResult]):
    """Transcribe speech audio using Whisper (optionally with a LoRA adapter).

    Parameters
    ----------
    model_path:
        Path to a Whisper checkpoint.  If it contains ``adapter_config.json``
        the adapter is loaded and merged before inference.
    base_model:
        HuggingFace model id for the base Whisper model (needed when
        *model_path* is an adapter-only checkpoint).
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        base_model: str = "openai/whisper-base",
        device: str = "auto",
        dtype: str = "auto",
        language: str = "en",
    ) -> None:
        super().__init__(model_path, device=device, dtype=dtype)
        self._base_model = base_model
        self._language = language
        self._processor: Any = None
        self._model: Any = None

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._processor = WhisperProcessor.from_pretrained(
            str(self.model_path),
            language=self._language,
            task="transcribe",
        )

        is_adapter = (self.model_path / "adapter_config.json").exists()

        if is_adapter:
            logger.info("Detected PEFT adapter – loading base model {} and merging", self._base_model)
            base = WhisperForConditionalGeneration.from_pretrained(
                self._base_model,
                torch_dtype=self.torch_cfg.dtype,
                low_cpu_mem_usage=True,
            )
            from peft import PeftModel

            model = PeftModel.from_pretrained(base, str(self.model_path))
            self._model = model.merge_and_unload()
        else:
            self._model = WhisperForConditionalGeneration.from_pretrained(
                str(self.model_path),
                torch_dtype=self.torch_cfg.dtype,
                low_cpu_mem_usage=True,
            )

        self._model.to(self.torch_cfg.device)
        self._model.eval()
        logger.info("Audio pipeline ready on {}", self.torch_cfg.device)

    # ── audio normalisation ─────────────────────────────────────────────

    @staticmethod
    def _ensure_16khz(audio: np.ndarray, sr: int) -> np.ndarray:
        """Resample to 16 kHz if necessary."""
        if sr == DEFAULT_SAMPLING_RATE:
            return audio
        try:
            import librosa

            return librosa.resample(
                audio.astype(np.float32), orig_sr=sr, target_sr=DEFAULT_SAMPLING_RATE,
            )
        except ImportError:
            raise RuntimeError(
                "librosa is required for resampling audio to 16 kHz.  "
                "Install it with: pip install librosa"
            )

    # ── inference ───────────────────────────────────────────────────────

    def predict(self, audio: np.ndarray, *, sampling_rate: int = DEFAULT_SAMPLING_RATE) -> AudioResult:
        """Transcribe a single audio waveform.

        Parameters
        ----------
        audio:
            1-D float32 numpy array (mono, any sample rate).
        sampling_rate:
            Sample rate of *audio*.  Will be resampled to 16 kHz if different.
        """
        self.ensure_loaded()
        return self.predict_batch([(audio, sampling_rate)])[0]

    def predict_batch(
        self,
        inputs: list[tuple[np.ndarray, int] | np.ndarray],
    ) -> list[AudioResult]:
        """Transcribe a batch of audio waveforms.

        Each element can be a bare ``np.ndarray`` (assumed 16 kHz) or a
        ``(array, sampling_rate)`` tuple.
        """
        self.ensure_loaded()
        import torch

        waveforms: list[np.ndarray] = []
        for item in inputs:
            if isinstance(item, tuple):
                arr, sr = item
                waveforms.append(self._ensure_16khz(arr, sr))
            else:
                waveforms.append(item)

        results: list[AudioResult] = []
        # Whisper processes one sample at a time due to variable-length decoding.
        for waveform in waveforms:
            features = self._processor.feature_extractor(
                waveform,
                sampling_rate=DEFAULT_SAMPLING_RATE,
                return_tensors="pt",
            )
            input_features = features.input_features.to(
                device=self.torch_cfg.device,
                dtype=self.torch_cfg.dtype,
            )

            forced_decoder_ids = self._processor.get_decoder_prompt_ids(
                language=self._language,
                task="transcribe",
            )

            with torch.no_grad():
                predicted_ids = self._model.generate(
                    input_features,
                    forced_decoder_ids=forced_decoder_ids,
                    max_new_tokens=448,
                )

            transcription = self._processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
            )[0].strip()

            results.append(AudioResult(text=transcription, language=self._language))
        return results
