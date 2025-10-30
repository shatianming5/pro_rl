### Training Framework Overview

This repository now provides end-to-end helpers for preparing preference data and
fine-tuning reviewer models with DPO and PPO-style objectives. The utilities are
exposed as Python modules under `training/` so they can be orchestrated via
`python -m training.<module>`.

#### 1. Harvest preference pairs

```bash
python -m training.dpo_prepare \
  --log-root logs/review_runs \
  --output data/dpo_pairs.jsonl \
  --min-margin 0.02
```

The script scans each run directory for `pct_prompts/`, `pct_responses/`, and
`scores/` artefacts, compares rounds sharing the same prompt, and emits JSONL
records containing:

- `prompt`: full reviewer context anchored on the relevant PCT level.
- `chosen` / `rejected`: minimal patch JSON inferred from the recorded response.
- `meta`: bookkeeping (`dataset_id`, `round`, score margin, etc.).

#### 2. Run DPO fine-tuning

```bash
python -m training.dpo_train \
  --dataset data/dpo_pairs.jsonl \
  --output-dir checkpoints/dpo \
  --base-model mistral-7b-instruct \
  --ref-model mistral-7b-instruct \
  --beta 0.1 \
  --learning-rate 5e-6 \
  --lora-r 16
```

The trainer wires TRL's `DPOTrainer`, applies an optional LoRA adapter, and
persists the fine-tuned weights plus a run summary.

#### 3. PPO/GRPO-style reinforcement fine-tuning

```bash
python -m training.rl_train \
  --dataset data/dpo_pairs.jsonl \
  --output-dir checkpoints/rl \
  --base-model mistral-7b-instruct \
  --algorithm grpo \
  --total-episodes 4000 \
  --rollout-batch-size 4
```

The script wraps TRL's `PPOTrainer`, reuses preference records as prompts, and
supplies a reward computed from the similarity between generated patches and the
preferred reference. This offers an offline RL warm-start that respects the PCT
gate (level is embedded in each prompt).

> **Note:** Swap the reward function once an online `PCTEnv` is available to
> convert the reward into the true incremental `ΔS` signal described in the PCT
> trajectory design.
