"""Fine-tune a vision-language model (e.g., Qwen2-VL) on wound/skin datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Image, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoProcessor, Trainer, TrainingArguments

from ml.training.hardware import configure_torch
from ml.training.hf_compat import build_training_args

DEFAULT_VLM_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models" / "vision" / "descriptors"


@dataclass(frozen=True)
class VisionDatasetSpec:
    hf_id: str
    image_column: str
    label_column: str
    prompt_template: str
    local_path: str | None = None


DATASETS: dict[str, VisionDatasetSpec] = {
    "isic2019": VisionDatasetSpec(
        hf_id="isic2019",
        image_column="image",
        label_column="diagnosis",
        prompt_template="Describe the visible characteristics of this lesion, focusing on color, borders, and texture. Known label: {label}.",
    ),
    "derm7pt": VisionDatasetSpec(
        hf_id="DPDermatology/derm7pt",
        image_column="image",
        label_column="diagnosis",
        prompt_template="Summarize the morphologic descriptors (pigment network, streaks, dots, vessels) for this case. Known reference label: {label}.",
    ),
    "ham10000": VisionDatasetSpec(
        hf_id="kuchikihater/HAM10000",
        image_column="image",
        label_column="label",
        prompt_template="Describe the visible characteristics of this lesion, focusing on color, borders, and texture. Known label: {label}.",
        local_path=str(Path(__file__).resolve().parents[2] / "data" / "raw" / "images" / "dermatology" / "ham10000"),
    ),

    "dfuc2024": VisionDatasetSpec(
        hf_id="buda-lab/dfuc2022",
        image_column="image",
        label_column="label",
        prompt_template="Provide a wound assessment (size cues, exudate, surrounding skin). Reference class: {label}.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vision-language adapter training")
    parser.add_argument("--dataset", choices=sorted(DATASETS.keys()), default="derm7pt")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--output", default=str(ARTIFACTS_DIR))
    parser.add_argument("--base-model", type=str, default=DEFAULT_VLM_MODEL)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def load_data(spec: VisionDatasetSpec, split: str, max_samples: int):
    dataset = None
    if spec.local_path:
        local_path = Path(spec.local_path)
        parquet_dir = local_path / "data"
        if local_path.exists() and parquet_dir.exists() and split == "train":
            dataset = load_dataset(
                "parquet",
                data_files=str(parquet_dir / "train-*.parquet"),
                split="train",
            )
    if dataset is None:
        dataset = load_dataset(spec.hf_id, split=split)
    dataset = dataset.cast_column(spec.image_column, Image())
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    return dataset


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)
    spec = DATASETS[args.dataset]
    dataset = load_data(spec, args.split, args.max_samples)

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=torch_cfg.dtype,
        low_cpu_mem_usage=True,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(torch_cfg.device)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.1,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    def preprocess(example: dict[str, Any]) -> dict[str, Any]:
        prompt = spec.prompt_template.format(label=example.get(spec.label_column, "unknown"))
        proc = processor(
            text=prompt,
            images=example[spec.image_column],
            return_tensors="pt",
        )
        proc["labels"] = proc["input_ids"]
        return {k: v.squeeze(0) for k, v in proc.items()}

    prepared = dataset.map(preprocess, remove_columns=dataset.column_names)

    training_args = build_training_args(TrainingArguments,
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        fp16=torch_cfg.fp16,
        bf16=torch_cfg.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=10,
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=prepared,
    )
    trainer.train()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()
