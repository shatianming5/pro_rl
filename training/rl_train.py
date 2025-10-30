from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import torch

from .config import RLTrainingConfig


def _try_import(module: str) -> None:
    __import__(module)


def _parse_args() -> RLTrainingConfig:
    parser = argparse.ArgumentParser(
        description="Run PPO/GRPO-style fine-tuning on reviewer prompts.",
    )
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL dataset with prompt/meta columns.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Where to store RL checkpoints.")
    parser.add_argument("--base-model", type=str, required=True, help="Policy model id/path.")
    parser.add_argument("--ref-model", type=str, help="Reference model id/path (defaults to base).")
    parser.add_argument("--algorithm", type=str, choices=("ppo", "grpo", "mock"), default="grpo")
    parser.add_argument("--total-episodes", type=int, default=2000)
    parser.add_argument("--rollout-batch-size", type=int, default=4)
    parser.add_argument("--updates-per-rollout", type=int, default=1)
    parser.add_argument("--kl-target", type=float, default=0.02)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps-per-episode", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    args = parser.parse_args()
    return RLTrainingConfig(
        dataset_root=args.dataset,
        output_dir=args.output_dir,
        base_model=args.base_model,
        ref_model=args.ref_model,
        algorithm=args.algorithm,
        total_episodes=args.total_episodes,
        rollout_batch_size=args.rollout_batch_size,
        updates_per_rollout=args.updates_per_rollout,
        kl_target=args.kl_target,
        reward_scale=args.reward_scale,
        seed=args.seed,
        max_steps_per_episode=args.max_steps_per_episode,
        eval_every=args.eval_every,
        save_every=args.save_every,
    )


def _load_dataset(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.expanduser().open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if "prompt" not in payload or "chosen" not in payload:
                raise ValueError("Each dataset entry must contain 'prompt' and 'chosen' fields.")
            payload.setdefault("rejected", "")
            payload.setdefault("meta", {})
            records.append(payload)
    if not records:
        raise ValueError(f"Dataset {path} is empty.")
    return records


def _normalise_action(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return stripped
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _compute_reward(sample: str, reference: str, reward_scale: float) -> float:
    sample_norm = _normalise_action(sample)
    ref_norm = _normalise_action(reference)
    if not sample_norm:
        return -1.0 * reward_scale
    ratio = SequenceMatcher(None, sample_norm, ref_norm).ratio()
    reward = (2.0 * ratio - 1.0) * reward_scale
    return max(min(reward, reward_scale), -reward_scale)


def _reward_function(samples: List[str], references: List[str], reward_scale: float) -> List[float]:
    return [_compute_reward(sample, ref, reward_scale) for sample, ref in zip(samples, references)]


def main() -> None:
    cfg = _parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = _load_dataset(cfg.dataset_root)
    prompts = [item["prompt"] for item in dataset]
    references = [item["chosen"] for item in dataset]
    rejected = [item.get("rejected", "") for item in dataset]

    if cfg.algorithm == "mock":
        _run_mock_rl(cfg, prompts, references, rejected)
        return

    _try_import("datasets")
    _try_import("transformers")
    _try_import("trl")

    from datasets import Dataset
    dataset_hf = Dataset.from_dict(
        {
            "prompt": prompts,
            "chosen": references,
            "rejected": rejected,
        }
    )

    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    ref_model_id = cfg.ref_model or cfg.base_model
    ref_model = AutoModelForCausalLM.from_pretrained(
        ref_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    ref_model.requires_grad_(False)

    from trl import PPOConfig, PPOTrainer

    ppo_config = PPOConfig(
        model_name=cfg.base_model,
        learning_rate=5e-6,
        log_with=None,
        batch_size=cfg.rollout_batch_size,
        mini_batch_size=max(1, cfg.rollout_batch_size // 2),
        gradient_accumulation_steps=1,
        ppo_epochs=cfg.updates_per_rollout,
        seed=cfg.seed,
        target_kl=cfg.kl_target,
    )

    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset_hf,
    )

    total = len(prompts)
    episode = 0
    while episode < cfg.total_episodes:
        batch_indices = []
        batch_prompts: List[str] = []
        batch_references: List[str] = []
        for _ in range(cfg.rollout_batch_size):
            idx = (episode + _) % total
            batch_indices.append(idx)
            batch_prompts.append(prompts[idx])
            batch_references.append(references[idx])

        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        response_tensors = ppo_trainer.generate(
            **inputs,
            do_sample=True,
            max_new_tokens=512,
            eos_token_id=tokenizer.eos_token_id,
        )
        responses = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
        rewards = _reward_function(responses, batch_references, cfg.reward_scale)
        reward_tensors = torch.tensor(rewards, dtype=torch.float32, device=model.device)

        ppo_trainer.step(inputs["input_ids"], response_tensors, reward_tensors)

        if cfg.save_every and (episode + 1) % cfg.save_every == 0:
            save_path = cfg.output_dir / f"checkpoint_{episode + 1}"
            save_path.mkdir(parents=True, exist_ok=True)
            ppo_trainer.save_pretrained(save_path)

        episode += cfg.rollout_batch_size

    ppo_trainer.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    summary = asdict(cfg)
    summary["episodes_consumed"] = episode
    summary["dataset_size"] = total
    summary["algorithm_used"] = cfg.algorithm
    (cfg.output_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _run_mock_rl(
    cfg: RLTrainingConfig,
    prompts: List[str],
    references: List[str],
    rejected: List[str],
) -> None:
    history_path = cfg.output_dir / "mock_rollout.jsonl"
    total = len(prompts)
    iterations = min(cfg.total_episodes, total * 10)
    rewards: List[float] = []

    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as handle:
        for episode in range(iterations):
            idx = episode % total
            if episode % 2 == 0:
                response = references[idx]
                variant = "chosen"
            else:
                fallback = rejected[idx] or references[idx]
                response = fallback
                variant = "rejected"
            reward = _compute_reward(response, references[idx], cfg.reward_scale)
            rewards.append(reward)
            record = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "episode": episode + 1,
                "prompt": prompts[idx],
                "reference": references[idx],
                "variant": variant,
                "response": response,
                "reward": reward,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = asdict(cfg)
    summary["algorithm_used"] = "mock"
    summary["episodes_consumed"] = iterations
    summary["dataset_size"] = total
    summary["average_reward"] = round(sum(rewards) / max(1, len(rewards)), 4)
    summary["reward_range"] = [round(min(rewards), 4), round(max(rewards), 4)] if rewards else [0.0, 0.0]
    (cfg.output_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
