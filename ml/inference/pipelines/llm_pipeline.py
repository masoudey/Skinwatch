"""LLM inference pipeline with quantization and vLLM support.

Provides two implementations:

* **LocalLLMPipeline** – loads a causal LLM into the current process via
  HuggingFace ``transformers``, optionally with GPTQ / AWQ / bitsandbytes
  quantization and PEFT adapter merging.
* **VLLMPipeline** – proxies requests to a running vLLM
  OpenAI-compatible server for high-throughput production serving with
  KV-cache, continuous batching, and PagedAttention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from ml.inference.pipelines.base import BasePipeline


@dataclass
class LLMResult:
    """Structured output from an LLM generation call."""

    text: str
    tokens_generated: int = 0
    finish_reason: str = "stop"


# ── Chat template (matches sft_full_finetune.py) ───────────────────────

def format_prompt(user_text: str) -> str:
    """Build the chat template used during SFT training."""
    return f"<|begin_of_text|><|user|>\n{user_text}\n<|assistant|>\n"


# ═══════════════════════════════════════════════════════════════════════
#  Local PyTorch / Quantized Pipeline
# ═══════════════════════════════════════════════════════════════════════


class LocalLLMPipeline(BasePipeline[str, LLMResult]):
    """Run a causal LLM locally with optional quantization.

    Parameters
    ----------
    model_path:
        Path (or HF hub id) for the model checkpoint.
    quantization:
        One of ``"gptq"``, ``"awq"``, ``"bnb-4bit"``, ``"bnb-8bit"``,
        or *None* for full-precision / native dtype.
    max_new_tokens:
        Default maximum tokens to generate per request.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        quantization: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> None:
        super().__init__(model_path, device=device, dtype=dtype)
        self._quantization = quantization
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._tokenizer: Any = None
        self._model: Any = None

    # ── loading ─────────────────────────────────────────────────────────

    def load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = str(self.model_path)

        self._tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
        }

        if self._quantization == "bnb-4bit":
            load_kwargs.update(self._bnb_config(bits=4))
            logger.info("Loading LLM with bitsandbytes 4-bit quantization")
        elif self._quantization == "bnb-8bit":
            load_kwargs.update(self._bnb_config(bits=8))
            logger.info("Loading LLM with bitsandbytes 8-bit quantization")
        elif self._quantization == "gptq":
            load_kwargs["torch_dtype"] = self.torch_cfg.dtype
            logger.info("Loading pre-quantized GPTQ model")
        elif self._quantization == "awq":
            load_kwargs["torch_dtype"] = self.torch_cfg.dtype
            logger.info("Loading pre-quantized AWQ model")
        else:
            load_kwargs["torch_dtype"] = self.torch_cfg.dtype

        # device_map="auto" handles multi-GPU and offloading.
        if self.torch_cfg.device.type == "cuda":
            load_kwargs["device_map"] = "auto"

        self._model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

        # Merge PEFT adapter if present.
        adapter_cfg = self.model_path / "adapter_config.json" if self.model_path else None
        if adapter_cfg and Path(adapter_cfg).exists():
            from peft import PeftModel

            logger.info("Merging PEFT adapter from {}", self.model_path)
            self._model = PeftModel.from_pretrained(self._model, model_id)
            self._model = self._model.merge_and_unload()

        if self.torch_cfg.device.type != "cuda":
            self._model.to(self.torch_cfg.device)

        self._model.eval()
        logger.info(
            "LLM loaded (quantization={}, device={})",
            self._quantization or "none",
            self.torch_cfg.device,
        )

    @staticmethod
    def _bnb_config(bits: int) -> dict[str, Any]:
        """Build ``BitsAndBytesConfig`` kwargs for 4-bit or 8-bit loading."""
        from transformers import BitsAndBytesConfig
        import torch

        if bits == 4:
            return {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                ),
            }
        return {
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
        }

    # ── inference ───────────────────────────────────────────────────────

    def predict(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> LLMResult:
        self.ensure_loaded()
        return self.predict_batch(
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )[0]

    def predict_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> list[LLMResult]:
        self.ensure_loaded()
        import torch

        max_tok = max_new_tokens or self._max_new_tokens
        temp = temperature or self._temperature
        tp = top_p or self._top_p

        formatted = [format_prompt(p) for p in prompts]
        encodings = self._tokenizer(
            formatted,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        input_ids = encodings["input_ids"].to(self._model.device)
        attention_mask = encodings["attention_mask"].to(self._model.device)
        input_len = input_ids.shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tok,
            "do_sample": temp > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if temp > 0:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = tp

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )

        results: list[LLMResult] = []
        for seq in output_ids:
            generated = seq[input_len:]
            text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
            results.append(LLMResult(
                text=text,
                tokens_generated=len(generated),
                finish_reason="length" if len(generated) >= max_tok else "stop",
            ))
        return results


# ═══════════════════════════════════════════════════════════════════════
#  vLLM Remote Pipeline
# ═══════════════════════════════════════════════════════════════════════


class VLLMPipeline(BasePipeline[str, LLMResult]):
    """Proxy requests to a running vLLM OpenAI-compatible server.

    vLLM runs as a separate process with its own GPU memory management,
    KV-cache, and continuous batching.  This pipeline communicates over
    HTTP using the ``/v1/completions`` endpoint.

    Parameters
    ----------
    base_url:
        Root URL of the vLLM server (e.g. ``http://localhost:8000``).
    model_id:
        The ``model`` parameter to pass in API requests.
    """

    def __init__(
        self,
        base_url: str,
        model_id: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        timeout: float = 60.0,
    ) -> None:
        # model_path not used for remote pipeline.
        super().__init__(model_path="", device="cpu")
        self._base_url = base_url.rstrip("/")
        self._model_id = model_id
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._timeout = timeout

    def load(self) -> None:
        """No local model to load – just verify the server is reachable."""
        import httpx

        try:
            resp = httpx.get(f"{self._base_url}/health", timeout=5.0)
            if resp.status_code == 200:
                logger.info("vLLM server at {} is healthy", self._base_url)
            else:
                logger.warning("vLLM health check returned {}", resp.status_code)
        except httpx.ConnectError:
            logger.warning("vLLM server at {} is not reachable – will retry on first request", self._base_url)

    def predict(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> LLMResult:
        self.ensure_loaded()
        return self.predict_batch(
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )[0]

    def predict_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> list[LLMResult]:
        self.ensure_loaded()
        import httpx

        max_tok = max_new_tokens or self._max_new_tokens
        temp = temperature if temperature is not None else self._temperature
        tp = top_p if top_p is not None else self._top_p

        formatted = [format_prompt(p) for p in prompts]

        payload = {
            "model": self._model_id,
            "prompt": formatted,
            "max_tokens": max_tok,
            "temperature": temp,
            "top_p": tp,
        }

        resp = httpx.post(
            f"{self._base_url}/v1/completions",
            json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()

        results: list[LLMResult] = []
        for choice in data.get("choices", []):
            results.append(LLMResult(
                text=choice.get("text", "").strip(),
                tokens_generated=choice.get("usage", {}).get("completion_tokens", 0),
                finish_reason=choice.get("finish_reason", "stop"),
            ))

        # Pad if server returned fewer results than prompts.
        while len(results) < len(prompts):
            results.append(LLMResult(text="", finish_reason="error"))
        return results
