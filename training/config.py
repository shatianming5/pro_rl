from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class PreferenceMiningConfig:
    """
    Configuration for harvesting preference pairs from logged PCT runs.

    Attributes
    ----------
    log_root:
        Directory containing pipeline runs with ``pct_prompts``/``pct_responses``
        artifacts emitted by :mod:`review_loop`.
    output_path:
        Target JSONL file that will store preference triples compatible with
        TRL's :class:`~trl.trainer.dpo_trainer.DPOTrainer`.
    min_margin:
        Smallest acceptable difference between two total scores (``S+B``) to
        treat them as a valid preference pair.
    max_pairs_per_prompt:
        Optional cap to avoid combinatorial explosion when many responses exist
        for the same prompt/context.
    """

    log_root: Path
    output_path: Path
    min_margin: float = 0.01
    max_pairs_per_prompt: Optional[int] = 8


@dataclass
class DPOTrainingConfig:
    """
    Configuration block for DPO fine-tuning using TRL.
    """

    dataset_path: Path
    output_dir: Path
    base_model: str
    ref_model: Optional[str] = None
    beta: float = 0.1
    learning_rate: float = 5e-6
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 100
    logging_steps: int = 10
    eval_ratio: float = 0.05
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class RLTrainingConfig:
    """
    Configuration block for PPO/GRPO training in the gated PCT environment.
    """

    dataset_root: Path
    output_dir: Path
    base_model: str
    ref_model: Optional[str] = None
    algorithm: str = "grpo"  # or "ppo"
    total_episodes: int = 2000
    rollout_batch_size: int = 4
    updates_per_rollout: int = 1
    kl_target: float = 0.02
    reward_scale: float = 1.0
    seed: int = 42
    max_steps_per_episode: int = 6
    eval_every: int = 200
    save_every: int = 200

