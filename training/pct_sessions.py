from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from pct_review.pct_tree_manager import DiffResult


@dataclass
class RoundRecord:
    """
    Container summarising a single reviewer round for a dataset.
    """

    dataset_id: str
    run_dir: Path
    round_index: int
    node_label: str
    level: int
    prompt_path: Path
    prompt_text: str
    response_path: Path
    response_payload: Dict[str, object]
    action_json: str
    total_score: float
    score_components: Dict[str, float]
    aggregate_payload: Dict[str, object]

    @property
    def prompt_digest(self) -> str:
        return hashlib.sha1(self.prompt_text.encode("utf-8")).hexdigest()


@dataclass
class PreferencePair:
    """
    Minimal payload required for DPO training.
    """

    prompt: str
    chosen: str
    rejected: str
    meta: Dict[str, object]


def _parse_round_index(name: str) -> Optional[int]:
    """
    Extract the integer index from filenames following ``round_XX_*`` naming.
    """
    parts = name.split("_", 2)
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _infer_level_from_node(node_label: str) -> int:
    if not node_label:
        return 0
    if node_label.startswith("L"):
        digits = []
        for ch in node_label[1:]:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if digits:
            return int("".join(digits))
    return 0


def _load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _render_action(diff: DiffResult) -> str:
    payload: Dict[str, object] = {
        "target_node": diff.target_node,
        "reason": diff.reason,
        "caption_changes": diff.caption_changes,
        "plot_diffs": diff.plot_diffs,
        "node_payload": diff.node_payload,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _score_total(score: Dict[str, object]) -> float:
    aggregate = score.get("aggregate")
    if not isinstance(aggregate, dict):
        return 0.0
    s_val = float(aggregate.get("S", 0.0)) if isinstance(aggregate.get("S"), (int, float)) else 0.0
    b_val = float(aggregate.get("B", 0.0)) if isinstance(aggregate.get("B"), (int, float)) else 0.0
    return s_val + b_val


def _score_components(score: Dict[str, object]) -> Dict[str, float]:
    aggregate = score.get("aggregate")
    if isinstance(aggregate, dict):
        components = {k: float(v) for k, v in aggregate.items() if isinstance(v, (int, float))}
    else:
        components = {}
    metrics = score.get("metrics")
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                components.setdefault(f"metrics.{k}", float(v))
    return components


def _collect_round_records_for_run(run_dir: Path) -> List[RoundRecord]:
    prompt_dir = run_dir / "pct_prompts"
    response_dir = run_dir / "pct_responses"
    score_dir = run_dir / "scores"
    if not prompt_dir.exists() or not response_dir.exists() or not score_dir.exists():
        return []

    dataset_id = run_dir.name
    records: List[RoundRecord] = []

    for prompt_path in sorted(prompt_dir.glob("round_*_*.txt")):
        round_index = _parse_round_index(prompt_path.stem)
        if round_index is None:
            continue
        node_label = prompt_path.stem.split("_", 2)[-1]
        response_path = response_dir / f"{prompt_path.stem}.json"
        score_path = score_dir / f"v{round_index}.json"
        if not response_path.exists() or not score_path.exists():
            continue

        prompt_text = prompt_path.read_text(encoding="utf-8")
        response_payload = _load_json(response_path)
        diff = DiffResult(response_payload)
        action_json = _render_action(diff)

        score_payload = _load_json(score_path)
        total_score = _score_total(score_payload)
        components = _score_components(score_payload)

        record = RoundRecord(
            dataset_id=dataset_id,
            run_dir=run_dir,
            round_index=round_index,
            node_label=node_label,
            level=_infer_level_from_node(node_label),
            prompt_path=prompt_path,
            prompt_text=prompt_text,
            response_path=response_path,
            response_payload=response_payload,
            action_json=action_json,
            total_score=total_score,
            score_components=components,
            aggregate_payload=score_payload,
        )
        records.append(record)
    return records


def collect_round_records(log_root: Path) -> List[RoundRecord]:
    """
    Traverse ``log_root`` and collect all usable round records.
    """
    all_records: List[RoundRecord] = []
    for run_dir in sorted(log_root.iterdir()):
        if not run_dir.is_dir():
            continue
        records = _collect_round_records_for_run(run_dir)
        all_records.extend(records)
    return all_records


def group_by_prompt(records: Sequence[RoundRecord]) -> Dict[Tuple[str, str], List[RoundRecord]]:
    """
    Group records by dataset + node label (digest-agnostic fallback for local reviewer).
    """
    grouped: Dict[Tuple[str, str], List[RoundRecord]] = {}
    for record in records:
        key = (record.dataset_id, record.node_label.lower())
        grouped.setdefault(key, []).append(record)
    return grouped


def generate_preference_pairs(
    records: Sequence[RoundRecord],
    *,
    min_margin: float,
    max_pairs_per_prompt: Optional[int] = None,
) -> List[PreferencePair]:
    """
    Create preference pairs by comparing scores within the same prompt group.
    """
    pairs: List[PreferencePair] = []
    grouped = group_by_prompt(records)
    for (dataset_id, node_label), entries in grouped.items():
        if len(entries) < 2:
            continue
        # Sort highest score first for deterministic selection
        entries_sorted = sorted(entries, key=lambda r: r.total_score, reverse=True)
        per_prompt = 0
        for i, better in enumerate(entries_sorted):
            for worse in entries_sorted[i + 1 :]:
                diff = better.total_score - worse.total_score
                if diff < min_margin:
                    continue
                pair = PreferencePair(
                    prompt=better.prompt_text,
                    chosen=better.action_json,
                    rejected=worse.action_json,
                    meta={
                        "dataset_id": dataset_id,
                        "node_label": node_label,
                        "better_round": better.round_index,
                        "worse_round": worse.round_index,
                        "better_score": better.total_score,
                        "worse_score": worse.total_score,
                        "score_margin": diff,
                    },
                )
                pairs.append(pair)
                per_prompt += 1
                if max_pairs_per_prompt is not None and per_prompt >= max_pairs_per_prompt:
                    break
            if max_pairs_per_prompt is not None and per_prompt >= max_pairs_per_prompt:
                break
    return pairs


def save_pairs_to_jsonl(pairs: Iterable[PreferencePair], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            payload = {
                "prompt": pair.prompt,
                "chosen": pair.chosen,
                "rejected": pair.rejected,
                "meta": pair.meta,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def harvest_preferences(
    log_root: Path,
    *,
    min_margin: float = 0.01,
    max_pairs_per_prompt: Optional[int] = None,
) -> List[PreferencePair]:
    """
    Convenience wrapper that returns preference pairs from ``log_root``.
    """
    records = collect_round_records(log_root)
    return generate_preference_pairs(
        records,
        min_margin=min_margin,
        max_pairs_per_prompt=max_pairs_per_prompt,
    )
