from __future__ import annotations

import json
from math import prod
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _gmean(values: List[float]) -> float:
    clean = [max(v, 1e-6) for v in values]
    return prod(clean) ** (1.0 / len(clean)) if clean else 0.0


def load_rubric(path: Optional[Path]) -> Dict[str, object]:
    if path and path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Default rubric
    return {
        "weights": {
            "vlm": 0.6,
            "metrics": 0.4
        },
        "level_thresholds": {
            "L1": 0.40,
            "L2": 0.50,
            "L3": 0.60,
            "L4": 0.70
        },
        "gates": {
            "contrast": 0.35,
            "saturation": 0.10
        }
    }


def compute_publishability_reward(
    rubric: Dict[str, object],
    metrics: Dict[str, float],
    vlm: Dict[str, float],
    clip: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """
    Combine VLM subscores and objective metrics into a single score S in [0,1],
    return also a baseline B (metrics mean) and level L0-L4 by thresholds.
    """
    # Prepare groups
    vlm_keys = [
        "aesthetics",
        "readability",
        "typography",
        "contrast",
        "saturation",
        "colorfulness",
        "colorblind_safety",
        "colormap_quality",
    ]
    vlm_available = bool(vlm and any(k in vlm for k in vlm_keys))
    vlm_vals = [float(vlm.get(k, 0.0)) for k in vlm_keys]
    vlm_score = _gmean([_clamp01(v) for v in vlm_vals if v is not None]) if vlm_available else 0.0

    metric_vals = [float(v) for v in metrics.values()]
    metrics_score = _gmean([_clamp01(v) for v in metric_vals]) if metric_vals else 0.0

    # Optional CLIP group
    clip_available = bool(clip and isinstance(clip, dict) and clip)
    clip_score = 0.0
    if clip_available:
        clip_vals = [float(v) for v in clip.values() if isinstance(v, (int, float))]
        if clip_vals:
            clip_score = _gmean([_clamp01(v) for v in clip_vals])

    weights = rubric.get("weights", {}) if isinstance(rubric, dict) else {}
    w_vlm = float(weights.get("vlm", 0.6)) if isinstance(weights, dict) else 0.6
    w_met = float(weights.get("metrics", 0.4)) if isinstance(weights, dict) else 0.4
    w_clip = float(weights.get("clip", 0.0)) if isinstance(weights, dict) else 0.0
    if not clip_available:
        w_clip = 0.0
    if not vlm_available:
        w_vlm = 0.0

    # normalize weights if they sum > 0
    wsum = max(1e-6, w_vlm + w_met + w_clip)
    w_vlm, w_met, w_clip = w_vlm / wsum, w_met / wsum, w_clip / wsum

    S = _clamp01(w_vlm * vlm_score + w_met * metrics_score + w_clip * clip_score)
    B = metrics_score  # baseline: objective-only

    # Gates
    gates = rubric.get("gates", {}) if isinstance(rubric, dict) else {}
    gate_ok = True
    if isinstance(gates, dict):
        for k, th in gates.items():
            try:
                if float(metrics.get(k, 0.0)) < float(th):
                    gate_ok = False
                    break
            except Exception:
                continue

    # Level thresholds
    levels = rubric.get("level_thresholds", {}) if isinstance(rubric, dict) else {}
    if not isinstance(levels, dict):
        levels = {}
    def _level(score: float) -> int:
        l4 = float(levels.get("L4", 0.7))
        l3 = float(levels.get("L3", 0.6))
        l2 = float(levels.get("L2", 0.5))
        l1 = float(levels.get("L1", 0.4))
        if score >= l4:
            return 4
        if score >= l3:
            return 3
        if score >= l2:
            return 2
        if score >= l1:
            return 1
        return 0

    level = _level(S)
    if not gate_ok and level > 1:
        level = 1

    payload = {
        "S": round(S, 4),
        "B": round(B, 4),
        "level": int(level),
    }
    if clip_available:
        payload["clip_score"] = round(clip_score, 4)
    return payload


__all__ = ["load_rubric", "compute_publishability_reward"]
