from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict, Optional


def _to_data_url(image_path: Path) -> str:
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def score_image(
    *,
    env_path: Path,
    model: Optional[str],
    image_path: Path,
    system: Optional[str] = None,
) -> Dict[str, float]:
    """
    Ask the vision model to return structured subscores in [0,1].
    Compatible with OpenAI-like /chat/completions and Gemini 2.5 Pro on a gateway.
    """
    if not model:
        return {}
    try:
        from pct_review.llm_api import make_json_caller  # lazy import
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("LLM API not available for scoring") from exc

    llm = make_json_caller(env_path=env_path, model=model, temperature=None)
    prompt = (
        "你是科研图表的审稿专家。请只输出一个 JSON 对象，不要多余文本或解释。\n"
        "对输入图像在以下维度打分（0到1之间，保留三位小数）：\n"
        "- aesthetics（美观）\n"
        "- readability（可读性）\n"
        "- typography（字体/字号/间距）\n"
        "- contrast（对比度感知）\n"
        "- saturation（色彩饱和度合宜）\n"
        "- colorfulness（色彩丰富度）\n"
        "- colorblind_safety（色盲可区分性）\n"
        "- colormap_quality（色图选择与一致性）\n"
        "可选：notes（给 1-3 条极简中文建议的字符串数组）。\n"
        "JSON 字段示例：{\"aesthetics\":0.7,\"readability\":0.66,...,\"notes\":[\"字号略小\"]}"
    )

    data_url = _to_data_url(image_path)
    try:
        reply = llm(prompt, images=[{"label": image_path.name, "data_url": data_url}])
    except Exception:
        # Fallback: try without image (gateway might not support images)
        reply = llm(prompt)

    # Ensure numeric fields exist; fill missing with 0.0
    keys = [
        "aesthetics",
        "readability",
        "typography",
        "contrast",
        "saturation",
        "colorfulness",
        "colorblind_safety",
        "colormap_quality",
    ]
    scored: Dict[str, float] = {}
    for k in keys:
        try:
            v = float(reply.get(k, 0.0))
        except Exception:
            v = 0.0
        # clamp
        if v < 0:
            v = 0.0
        if v > 1:
            v = 1.0
        scored[k] = round(v, 3)
    # notes passthrough
    if isinstance(reply.get("notes"), list):
        scored_notes = []
        for it in reply.get("notes", []):
            if isinstance(it, str):
                scored_notes.append(it)
        if scored_notes:
            # type: ignore[assignment]
            scored["notes"] = scored_notes  # type: ignore[index]
    return scored


__all__ = ["score_image"]
