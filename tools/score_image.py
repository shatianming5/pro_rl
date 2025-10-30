from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a scientific figure image using metrics + CLIP (+ optional VLM).")
    parser.add_argument("image", help="Path to the image (.png)")
    parser.add_argument("--env", help="Path to .env for VLM scoring (optional)")
    parser.add_argument("--vision-model", help="Vision model name for VLM scoring (optional)")
    parser.add_argument("--rubric", default=str(Path(__file__).resolve().parents[1] / "reviewer" / "rubric.json"), help="Rubric JSON path")
    parser.add_argument("--aesthetic-head", help="Optional path to LAION aesthetic linear head (pickle with weight/bias)")
    args = parser.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # ensure project root is importable when running from tools/
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # lazy imports (allow partial availability)
    from reviewer.metrics import pack_metrics
    metrics = pack_metrics(image_path).metrics

    try:
        from reviewer.advanced_metrics import compute_advanced_metrics
        metrics.update(compute_advanced_metrics(image_path).values)
    except Exception:
        pass

    clip: Dict[str, float] = {}
    try:
        from reviewer.clip_metrics import score_clip_caption_alignment, score_clip_aesthetic, CLIPConfig
        # no caption text here; use a generic descriptive prompt to avoid bias
        texts = ["scientific figure plot chart"]
        clip_cfg = CLIPConfig()
        try:
            clip["caption_alignment"] = score_clip_caption_alignment(image_path, texts, cfg=clip_cfg)
        except Exception:
            pass
        try:
            head_path = Path(args.aesthetic_head).expanduser().resolve() if args.aesthetic_head else None
            clip["aesthetic"] = score_clip_aesthetic(image_path, cfg=clip_cfg, head_path=head_path)
        except Exception:
            pass
    except Exception:
        pass

    vlm: Dict[str, float] = {}
    if args.env:
        try:
            from reviewer.score_vlm import score_image as score_vlm_image
            vlm = score_vlm_image(env_path=Path(args.env).expanduser().resolve(), model=args.vision_model, image_path=image_path)
        except Exception:
            vlm = {}

    try:
        from reviewer.reward import load_rubric, compute_publishability_reward
        rubric = load_rubric(Path(args.rubric).expanduser().resolve())
        aggregate = compute_publishability_reward(rubric, metrics, vlm, clip=clip)
    except Exception:
        aggregate = {}

    payload: Dict[str, Any] = {
        "image": str(image_path),
        "metrics": metrics,
        "clip": clip,
        "vlm": vlm,
        "aggregate": aggregate,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
