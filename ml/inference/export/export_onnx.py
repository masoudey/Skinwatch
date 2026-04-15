"""Export HuggingFace models to ONNX with graph optimisation.

Supports:
  - DistilBERT intent classifier (``AutoModelForSequenceClassification``)
  - DistilBERT NER tagger (``AutoModelForTokenClassification``)
  - Vision classifier (``AutoModelForImageClassification``)

Usage::

    python -m ml.inference.export.export_onnx \\
        --model-type intent \\
        --model-path ml/models/nlu/intent \\
        --output ml/models/nlu/intent/model.onnx

    python -m ml.inference.export.export_onnx \\
        --model-type vision \\
        --model-path ml/models/vision/classifier \\
        --output ml/models/vision/classifier/model.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger

# ── Constants ───────────────────────────────────────────────────────────
NLU_MAX_LENGTH = 96
VISION_SIZE = 224
OPSET_VERSION = 14


# ═══════════════════════════════════════════════════════════════════════
#  Export functions
# ═══════════════════════════════════════════════════════════════════════


def export_intent_model(
    model_path: str | Path,
    output_path: str | Path,
    opset: int = OPSET_VERSION,
) -> Path:
    """Export a SequenceClassification model to ONNX.

    Returns the path to the written ``.onnx`` file.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_path, output_path = Path(model_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.eval()

    dummy = tokenizer(
        "dummy input for tracing",
        return_tensors="pt",
        max_length=NLU_MAX_LENGTH,
        truncation=True,
        padding="max_length",
    )
    input_ids = dummy["input_ids"]
    attention_mask = dummy["attention_mask"]

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    logger.info("Exported intent model to {}", output_path)

    _optimize_onnx(output_path, model_type="bert")
    _verify_onnx(output_path, model, (input_ids, attention_mask))
    return output_path


def export_ner_model(
    model_path: str | Path,
    output_path: str | Path,
    opset: int = OPSET_VERSION,
) -> Path:
    """Export a TokenClassification model to ONNX."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    model_path, output_path = Path(model_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForTokenClassification.from_pretrained(str(model_path))
    model.eval()

    dummy = tokenizer(
        "dummy input for tracing",
        return_tensors="pt",
        max_length=NLU_MAX_LENGTH,
        truncation=True,
        padding="max_length",
    )
    input_ids = dummy["input_ids"]
    attention_mask = dummy["attention_mask"]

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    logger.info("Exported NER model to {}", output_path)

    _optimize_onnx(output_path, model_type="bert")
    _verify_onnx(output_path, model, (input_ids, attention_mask))
    return output_path


def export_vision_model(
    model_path: str | Path,
    output_path: str | Path,
    opset: int = OPSET_VERSION,
) -> Path:
    """Export an ImageClassification model to ONNX."""
    from transformers import AutoModelForImageClassification

    model_path, output_path = Path(model_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = AutoModelForImageClassification.from_pretrained(str(model_path))
    model.eval()

    dummy_pixel_values = torch.randn(1, 3, VISION_SIZE, VISION_SIZE)

    torch.onnx.export(
        model,
        (dummy_pixel_values,),
        str(output_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    logger.info("Exported vision model to {}", output_path)

    _optimize_onnx(output_path)
    _verify_onnx(output_path, model, (dummy_pixel_values,))
    return output_path


# ═══════════════════════════════════════════════════════════════════════
#  Optimisation & verification helpers
# ═══════════════════════════════════════════════════════════════════════


def _optimize_onnx(onnx_path: Path, model_type: str | None = None) -> None:
    """Apply ONNX Runtime graph optimisations in-place."""
    try:
        from onnxruntime.transformers.optimizer import optimize_model

        kwargs: dict = {
            "input": str(onnx_path),
            "model_type": model_type or "bert",
            "opt_level": 2,
        }
        optimized = optimize_model(**kwargs)
        optimized.save_model_to_file(str(onnx_path))
        logger.info("Applied ONNX graph optimisations (type={})", model_type)
    except ImportError:
        logger.warning("onnxruntime.transformers not available – skipping graph optimisation")
    except Exception as exc:
        logger.warning("ONNX optimisation failed (non-fatal): {}", exc)


def _verify_onnx(
    onnx_path: Path,
    torch_model: torch.nn.Module,
    sample_inputs: tuple,
    atol: float = 1e-4,
) -> bool:
    """Verify ONNX outputs match PyTorch within tolerance."""
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_names = [inp.name for inp in session.get_inputs()]

        feed = {}
        for name, tensor in zip(input_names, sample_inputs):
            arr = tensor.numpy() if isinstance(tensor, torch.Tensor) else tensor
            feed[name] = arr.astype(np.int64) if "ids" in name or "mask" in name else arr.astype(np.float32)

        onnx_outputs = session.run(None, feed)

        with torch.no_grad():
            torch_outputs = torch_model(*sample_inputs)
            if hasattr(torch_outputs, "logits"):
                torch_logits = torch_outputs.logits.numpy()
            else:
                torch_logits = torch_outputs[0].numpy()

        matches = np.allclose(onnx_outputs[0], torch_logits, atol=atol)
        if matches:
            logger.info("ONNX verification PASSED (atol={})", atol)
        else:
            max_diff = float(np.abs(onnx_outputs[0] - torch_logits).max())
            logger.warning("ONNX verification FAILED – max diff: {:.6f}", max_diff)
        return matches
    except ImportError:
        logger.warning("onnxruntime not installed – skipping verification")
        return True
    except Exception as exc:
        logger.warning("ONNX verification error (non-fatal): {}", exc)
        return False


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export HuggingFace models to ONNX")
    parser.add_argument(
        "--model-type",
        choices=["intent", "ner", "vision"],
        required=True,
        help="Type of model to export",
    )
    parser.add_argument("--model-path", type=Path, required=True, help="Path to HF checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output .onnx path")
    parser.add_argument("--opset", type=int, default=OPSET_VERSION, help="ONNX opset version")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exporters = {
        "intent": export_intent_model,
        "ner": export_ner_model,
        "vision": export_vision_model,
    }
    exporter = exporters[args.model_type]
    path = exporter(args.model_path, args.output, opset=args.opset)
    print(f"Exported {args.model_type} model to {path}")


if __name__ == "__main__":
    main()
