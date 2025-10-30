from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import PreferenceMiningConfig
from .pct_sessions import harvest_preferences, save_pairs_to_jsonl


def _parse_args() -> PreferenceMiningConfig:
    parser = argparse.ArgumentParser(
        description="Harvest DPO preference pairs from PCT reviewer logs.",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        required=True,
        help="Directory containing run folders produced by pipeline + review loop.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSONL file for preference triples.",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.01,
        help="Minimum S+B difference required to accept a preference pair.",
    )
    parser.add_argument(
        "--max-pairs-per-prompt",
        type=int,
        default=8,
        help="Optional cap per prompt group to control dataset size (set <=0 to disable).",
    )
    args = parser.parse_args()
    max_pairs = args.max_pairs_per_prompt if args.max_pairs_per_prompt > 0 else None
    return PreferenceMiningConfig(
        log_root=args.log_root,
        output_path=args.output,
        min_margin=args.min_margin,
        max_pairs_per_prompt=max_pairs,
    )


def main() -> None:
    cfg = _parse_args()
    pairs = harvest_preferences(
        cfg.log_root,
        min_margin=cfg.min_margin,
        max_pairs_per_prompt=cfg.max_pairs_per_prompt,
    )
    save_pairs_to_jsonl(pairs, cfg.output_path)
    summary = {
        "pairs": len(pairs),
        "log_root": str(cfg.log_root.resolve()),
        "output": str(cfg.output_path.resolve()),
        "min_margin": cfg.min_margin,
        "max_pairs_per_prompt": cfg.max_pairs_per_prompt,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
