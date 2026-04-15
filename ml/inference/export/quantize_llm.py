"""LLM quantization utilities.

Provides functions to quantize a causal LLM checkpoint to GPTQ, AWQ,
or bitsandbytes formats for efficient GPU inference.

Usage::

    # GPTQ (requires GPU + auto-gptq)
    python -m ml.inference.export.quantize_llm \\
        --method gptq \\
        --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \\
        --output ml/models/llm/llama-3.1-8b-gptq

    # AWQ (requires GPU + autoawq)
    python -m ml.inference.export.quantize_llm \\
        --method awq \\
        --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \\
        --output ml/models/llm/llama-3.1-8b-awq

    # bitsandbytes 4-bit (no separate export – generates a config snippet)
    python -m ml.inference.export.quantize_llm \\
        --method bnb-4bit \\
        --model-path meta-llama/Meta-Llama-3.1-8B-Instruct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from loguru import logger


# ═══════════════════════════════════════════════════════════════════════
#  GPTQ quantization
# ═══════════════════════════════════════════════════════════════════════


def quantize_gptq(
    model_path: str | Path,
    output_path: str | Path,
    *,
    bits: int = 4,
    group_size: int = 128,
    desc_act: bool = True,
    dataset: str = "c4",
    num_samples: int = 256,
    seq_length: int = 2048,
) -> Path:
    """Quantize a model using GPTQ and save the result.

    Requires ``auto-gptq`` and a CUDA GPU for calibration.
    """
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    from transformers import AutoTokenizer

    model_id = str(model_path)
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantize_config = BaseQuantizeConfig(
        bits=bits,
        group_size=group_size,
        desc_act=desc_act,
    )

    logger.info("Loading model {} for GPTQ calibration (bits={}, group={})", model_id, bits, group_size)
    model = AutoGPTQForCausalLM.from_pretrained(model_id, quantize_config=quantize_config)

    logger.info("Preparing calibration dataset ({}, {} samples, seq_len={})", dataset, num_samples, seq_length)
    calibration_data = _load_calibration_data(tokenizer, dataset, num_samples, seq_length)

    logger.info("Running GPTQ quantization – this may take a while...")
    model.quantize(calibration_data)

    model.save_quantized(str(output))
    tokenizer.save_pretrained(str(output))

    logger.info("GPTQ quantized model saved to {}", output)
    return output


# ═══════════════════════════════════════════════════════════════════════
#  AWQ quantization
# ═══════════════════════════════════════════════════════════════════════


def quantize_awq(
    model_path: str | Path,
    output_path: str | Path,
    *,
    bits: int = 4,
    group_size: int = 128,
    zero_point: bool = True,
) -> Path:
    """Quantize a model using AWQ and save the result.

    Requires ``autoawq`` and a CUDA GPU.
    """
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer

    model_id = str(model_path)
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config: dict[str, Any] = {
        "w_bit": bits,
        "q_group_size": group_size,
        "zero_point": zero_point,
        "version": "GEMM",
    }

    logger.info("Loading model {} for AWQ quantization", model_id)
    model = AutoAWQForCausalLM.from_pretrained(model_id)

    logger.info("Running AWQ quantization (bits={}, group={})...", bits, group_size)
    model.quantize(tokenizer, quant_config=quant_config)

    model.save_quantized(str(output))
    tokenizer.save_pretrained(str(output))

    logger.info("AWQ quantized model saved to {}", output)
    return output


# ═══════════════════════════════════════════════════════════════════════
#  bitsandbytes (runtime quantization – no separate export)
# ═══════════════════════════════════════════════════════════════════════


def get_bnb_config(bits: int = 4) -> dict[str, Any]:
    """Return kwargs for ``transformers.BitsAndBytesConfig``.

    Unlike GPTQ/AWQ, bitsandbytes quantization happens at *load time* so
    there is no separate exported artifact.  This function returns the
    configuration dict that should be passed to
    ``AutoModelForCausalLM.from_pretrained()``.
    """
    import torch
    from transformers import BitsAndBytesConfig

    if bits == 4:
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    elif bits == 8:
        config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError(f"bitsandbytes only supports 4 or 8 bits, got {bits}")

    return {"quantization_config": config}


# ═══════════════════════════════════════════════════════════════════════
#  Calibration data helper
# ═══════════════════════════════════════════════════════════════════════


def _load_calibration_data(
    tokenizer: Any,
    dataset_name: str,
    num_samples: int,
    seq_length: int,
) -> list[dict[str, Any]]:
    """Load and tokenize calibration data for GPTQ."""
    from datasets import load_dataset

    if dataset_name == "c4":
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    else:
        ds = load_dataset(dataset_name, split="train", streaming=True)

    samples: list[dict[str, Any]] = []
    for i, example in enumerate(ds):
        if i >= num_samples:
            break
        text = example.get("text", "")
        enc = tokenizer(
            text,
            return_tensors="pt",
            max_length=seq_length,
            truncation=True,
            padding="max_length",
        )
        samples.append({
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
        })

    logger.info("Loaded {} calibration samples", len(samples))
    return samples


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize an LLM checkpoint")
    parser.add_argument(
        "--method",
        choices=["gptq", "awq", "bnb-4bit", "bnb-8bit"],
        required=True,
        help="Quantization method",
    )
    parser.add_argument("--model-path", type=str, required=True, help="Model checkpoint or HF id")
    parser.add_argument("--output", type=Path, default=None, help="Output dir (GPTQ/AWQ only)")
    parser.add_argument("--bits", type=int, default=4, help="Quantization bits (4 or 8)")
    parser.add_argument("--group-size", type=int, default=128, help="Group size")
    parser.add_argument("--num-samples", type=int, default=256, help="GPTQ calibration samples")
    parser.add_argument("--seq-length", type=int, default=2048, help="GPTQ calibration seq length")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.method == "gptq":
        if not args.output:
            raise ValueError("--output is required for GPTQ")
        quantize_gptq(
            args.model_path,
            args.output,
            bits=args.bits,
            group_size=args.group_size,
            num_samples=args.num_samples,
            seq_length=args.seq_length,
        )
    elif args.method == "awq":
        if not args.output:
            raise ValueError("--output is required for AWQ")
        quantize_awq(
            args.model_path,
            args.output,
            bits=args.bits,
            group_size=args.group_size,
        )
    elif args.method.startswith("bnb"):
        bits = 4 if args.method == "bnb-4bit" else 8
        config = get_bnb_config(bits)
        print("bitsandbytes config (pass to from_pretrained):")
        # Print a json-safe representation.
        safe = {"load_in_4bit": bits == 4, "load_in_8bit": bits == 8}
        if bits == 4:
            safe.update({"bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True})
        print(json.dumps(safe, indent=2))


if __name__ == "__main__":
    main()
