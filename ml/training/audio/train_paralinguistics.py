"""Fine-tune Whisper ASR models on public speech corpora relevant to triage."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Audio, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    DataCollatorSpeechSeq2SeqWithPadding,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from ml.training.hardware import configure_torch
from ml.training.hf_compat import build_training_args

DEFAULT_ASR_MODEL = "openai/whisper-base"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models" / "audio" / "paralinguistics"


@dataclass(frozen=True)
class AudioDatasetSpec:
    hf_id: str
    config: str | None
    text_column: str
    audio_column: str


DATASETS: dict[str, AudioDatasetSpec] = {
    "common_voice_en": AudioDatasetSpec(
        hf_id="mozilla-foundation/common_voice_17_0",
        config="en",
        text_column="sentence",
        audio_column="audio",
    ),
    "medical_speech_urat": AudioDatasetSpec(
        hf_id="medical-speech/urat",
        config=None,
        text_column="text",
        audio_column="audio",
    ),
    "hope_tts_triage": AudioDatasetSpec(
        hf_id="medical-speech/hope-speech-2022",
        config="english",
        text_column="text",
        audio_column="audio",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper adapter training")
    parser.add_argument("--dataset", choices=sorted(DATASETS.keys()), default="common_voice_en")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--output", default=str(ARTIFACTS_DIR))
    parser.add_argument("--base-model", type=str, default=DEFAULT_ASR_MODEL)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def prepare_dataset(spec: AudioDatasetSpec, split: str, max_samples: int):
    dataset = load_dataset(spec.hf_id, spec.config, split=split)
    dataset = dataset.cast_column(spec.audio_column, Audio(sampling_rate=16000))
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    return dataset


def main() -> None:
    args = parse_args()
    torch_cfg = configure_torch(args.device, args.dtype)
    spec = DATASETS[args.dataset]
    dataset = prepare_dataset(spec, args.split, args.max_samples)

    processor = WhisperProcessor.from_pretrained(args.base_model, language="en", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(
        args.base_model,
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
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )
    model = get_peft_model(model, lora_config)

    def preprocess(batch: dict[str, Any]) -> dict[str, Any]:
        audio = batch[spec.audio_column]
        input_features = processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
        ).input_features[0]
        labels = processor.tokenizer(
            batch[spec.text_column],
            truncation=True,
        ).input_ids
        labels.append(processor.tokenizer.eos_token_id)
        return {
            "input_features": input_features,
            "labels": labels,
        }

    processed = dataset.map(
        preprocess,
        remove_columns=dataset.column_names,
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    from ml.training.experiment_tracking import ExperimentTracker

    tracker = ExperimentTracker(
        experiment="skinwatch-audio",
        run_name=f"whisper-{args.dataset}",
        tags={"modality": "audio", "dataset": args.dataset, "base_model": args.base_model},
    )
    tracker.__enter__()
    tracker.log_params({
        "base_model": args.base_model, "dataset": args.dataset,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "lora_r": 8,
    })

    training_args = build_training_args(Seq2SeqTrainingArguments,
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        predict_with_generate=False,
        logging_steps=25,
        fp16=torch_cfg.fp16,
        bf16=torch_cfg.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        save_strategy="epoch",
        report_to=tracker.get_report_to(),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=processed,
        data_collator=data_collator,
    )
    trainer.train()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    tracker.log_artifacts(args.output, artifact_path="model")
    tracker.register_model(args.output, name="skinwatch-whisper-asr", stage="Staging")
    tracker.__exit__(None, None, None)


if __name__ == "__main__":
    main()
