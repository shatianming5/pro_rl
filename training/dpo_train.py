from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch

from .config import DPOTrainingConfig


def _try_import(module: str) -> None:
    __import__(module)


def _parse_args() -> DPOTrainingConfig:
    parser = argparse.ArgumentParser(
        description="Train a reviewer model with DPO using preference pairs.",
    )
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL dataset produced by dpo_prepare.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Where to write adapter checkpoints.")
    parser.add_argument("--base-model", type=str, required=True, help="HF model id or local path for the policy.")
    parser.add_argument("--ref-model", type=str, help="Reference model id/path (defaults to --base-model).")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO temperature parameter.")
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    default_targets = DPOTrainingConfig.__dataclass_fields__["lora_target_modules"].default_factory()  # type: ignore[call-arg]
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        nargs="+",
        default=None,
        help="Override the default list of target modules for LoRA.",
    )
    args = parser.parse_args()
    return DPOTrainingConfig(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        base_model=args.base_model,
        ref_model=args.ref_model,
        beta=args.beta,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules or default_targets,
    )


def _load_dataset(path: Path, eval_ratio: float, seed: int):
    from datasets import load_dataset

    dataset = load_dataset("json", data_files={"train": str(path)})["train"]
    if eval_ratio <= 0.0 or eval_ratio >= 0.5 or len(dataset) < 2:
        return dataset, None
    split = dataset.train_test_split(test_size=eval_ratio, seed=seed, shuffle=True)
    return split["train"], split["test"]


def _prepare_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _prepare_model(
    model_id: str,
    *,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: Optional[list[str]],
):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    if lora_r and lora_r > 0:
        _try_import("peft")
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)
    return model


def _prepare_ref_model(ref_model_id: str):
    from transformers import AutoModelForCausalLM

    ref_model = AutoModelForCausalLM.from_pretrained(
        ref_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    ref_model.requires_grad_(False)
    return ref_model


def main() -> None:
    # Lazily import heavy dependencies to allow --help without transformers installed.
    _try_import("datasets")
    _try_import("transformers")
    _try_import("trl")

    cfg = _parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset, eval_dataset = _load_dataset(cfg.dataset_path, cfg.eval_ratio, cfg.seed)
    tokenizer = _prepare_tokenizer(cfg.base_model)
    model = _prepare_model(
        cfg.base_model,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
    )
    ref_model_id = cfg.ref_model or cfg.base_model
    ref_model = _prepare_ref_model(ref_model_id)

    from transformers import TrainingArguments
    from trl import DPOTrainer

    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_steps=cfg.warmup_steps,
        logging_steps=cfg.logging_steps,
        report_to=["tensorboard"],
        fp16=torch.cuda.is_available(),
        bf16=False,
        seed=cfg.seed,
        save_strategy="steps",
        save_steps=max(cfg.logging_steps, 100),
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        beta=cfg.beta,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(cfg.output_dir)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(cfg.output_dir)

    summary = asdict(cfg)
    summary["train_size"] = len(train_dataset)
    summary["eval_size"] = len(eval_dataset) if eval_dataset is not None else 0
    (cfg.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
