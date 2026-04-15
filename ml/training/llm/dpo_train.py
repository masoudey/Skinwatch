"""DPO alignment on top of an SFT checkpoint (full or LoRA)."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DPOTrainer

from ml.training.hardware import configure_torch
from ml.training.hf_compat import build_training_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO train for SkinWatch")
    parser.add_argument("--data", type=Path, required=True, help="dpo.jsonl with prompt/chosen/rejected")
    parser.add_argument("--base", type=str, required=True, help="Base model id or SFT checkpoint")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional LoRA adapter to continue")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["local", "cloud"], default="local")
    parser.add_argument("--train-method", choices=["auto", "full", "lora"], default="auto")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-prompt-length", type=int, default=768)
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


def _resolve_train_method(args: argparse.Namespace) -> str:
    if args.train_method == "auto":
        return "lora" if args.mode == "local" else "full"
    return args.train_method


def _parse_targets(value: str) -> list[str]:
    return [t.strip() for t in value.split(",") if t.strip()]


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)
    train_method = _resolve_train_method(args)

    ds = load_dataset("json", data_files={"train": str(args.data)})["train"]
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {
        "torch_dtype": torch_cfg.dtype,
        "low_cpu_mem_usage": True,
    }
    use_device_map = torch_cfg.device.type == "cuda" and args.mode == "cloud"
    if use_device_map:
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if not use_device_map:
        model.to(torch_cfg.device)

    if train_method == "lora":
        if args.adapter:
            model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
        else:
            peft_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias=args.lora_bias,
                target_modules=_parse_targets(args.lora_target),
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, peft_config)

    from ml.training.experiment_tracking import ExperimentTracker

    tracker = ExperimentTracker(
        experiment="skinwatch-dpo",
        run_name=f"dpo-{train_method}-{args.base.split('/')[-1]}",
        tags={"modality": "llm", "method": "dpo"},
    )
    tracker.__enter__()
    tracker.log_params({
        "base_model": args.base, "mode": args.mode, "train_method": train_method,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "beta": 0.1, "max_length": args.max_length,
    })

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

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        tokenizer=tokenizer,
        beta=0.1,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
    )
    trainer.train()
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    tracker.log_artifacts(args.output, artifact_path="model")
    tracker.register_model(args.output, name="skinwatch-llm-dpo", stage="Staging")
    tracker.__exit__(None, None, None)
    print(f"Saved DPO model to {args.output} (mode={args.mode}, method={train_method})")


if __name__ == "__main__":
    main()
