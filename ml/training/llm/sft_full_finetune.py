"""SFT fine-tuning for SkinWatch (full or LoRA).

Usage (local, LoRA):
  python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --output models/llama_sft_lora --mode local

Usage (cloud, full fine-tune):
  python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --base meta-llama/Meta-Llama-3.1-8B-Instruct --output models/llama_sft_full --mode cloud
"""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

from ml.training.hardware import configure_torch
from ml.training.hf_compat import build_training_args

DEFAULT_BASE_LOCAL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_BASE_CLOUD = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT fine-tune for SkinWatch")
    parser.add_argument("--data", type=Path, required=True, help="SFT jsonl with prompt/response")
    parser.add_argument(
        "--base",
        type=str,
        default="auto",
        help="Base checkpoint (auto chooses small for local, 8B for cloud)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output dir for SFT model")
    parser.add_argument("--mode", choices=["local", "cloud"], default="local")
    parser.add_argument("--train-method", choices=["auto", "full", "lora"], default="auto")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target", type=str, default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--lora-bias", type=str, default="none")
    return parser.parse_args()


def format_example(ex: dict) -> str:
    return f"<|begin_of_text|><|user|>\n{ex['prompt']}\n<|assistant|>\n{ex['response']}<|end_of_text|>"


def _resolve_base(args: argparse.Namespace) -> str:
    if args.base == "auto":
        return DEFAULT_BASE_LOCAL if args.mode == "local" else DEFAULT_BASE_CLOUD
    return args.base


def _resolve_train_method(args: argparse.Namespace) -> str:
    if args.train_method == "auto":
        return "lora" if args.mode == "local" else "full"
    return args.train_method


def _parse_targets(value: str) -> list[str]:
    return [t.strip() for t in value.split(",") if t.strip()]


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)
    base_model_id = _resolve_base(args)
    train_method = _resolve_train_method(args)

    from ml.training.experiment_tracking import ExperimentTracker

    tracker = ExperimentTracker(
        experiment="skinwatch-sft",
        run_name=f"sft-{train_method}-{base_model_id.split('/')[-1]}",
        tags={"modality": "llm", "method": train_method},
    )
    tracker.__enter__()
    tracker.log_params({
        "base_model": base_model_id, "mode": args.mode, "train_method": train_method,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "max_seq_len": args.max_seq_len, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
    })

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {
        "torch_dtype": torch_cfg.dtype,
        "low_cpu_mem_usage": True,
    }
    use_device_map = torch_cfg.device.type == "cuda" and args.mode == "cloud"
    if use_device_map:
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if not use_device_map:
        model.to(torch_cfg.device)

    peft_config = None
    if train_method == "lora":
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias=args.lora_bias,
            target_modules=_parse_targets(args.lora_target),
            task_type="CAUSAL_LM",
        )

    ds = load_dataset("json", data_files={"train": str(args.data)})

    training_args = build_training_args(TrainingArguments,
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        fp16=torch_cfg.fp16,
        bf16=torch_cfg.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to=tracker.get_report_to(),
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=ds["train"],
        formatting_func=format_example,
        args=training_args,
        max_seq_length=args.max_seq_len,
        tokenizer=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    tracker.log_artifacts(args.output, artifact_path="model")
    tracker.register_model(args.output, name="skinwatch-llm-sft", stage="Staging")
    tracker.__exit__(None, None, None)
    print(f"Saved SFT model to {args.output} (mode={args.mode}, method={train_method})")


if __name__ == "__main__":
    main()
