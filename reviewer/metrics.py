from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


try:  # Pillow is optional but recommended
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover - environment without Pillow
    Image = None  # type: ignore


@dataclass
class MetricResult:
    metrics: Dict[str, float]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def pack_metrics(image_path: Path, meta: Optional[Dict[str, object]] = None) -> MetricResult:
    """
    Compute a small set of objective image metrics in [0,1].

    Lightweight and dependency-minimal proxies:
    - brightness_var: std of grayscale normalized by a rough scale
    - contrast: (p95 - p5) of luminance
    - colorfulness: mean(|R-G|) + 0.3*mean(|(R+G)/2 - B|), normalized
    - saturation: mean(S) in HSV
    - edge_density: proxy via luminance differences between adjacent pixels
    """
    if Image is None or not image_path.exists():
        return MetricResult(metrics={
            "brightness_var": 0.0,
            "contrast": 0.0,
            "colorfulness": 0.0,
            "saturation": 0.0,
            "edge_density": 0.0,
        })

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    pixels = list(img.getdata())
    # Luminance (Rec. 601)
    L = [0.299 * r + 0.587 * g + 0.114 * b for (r, g, b) in pixels]

    # brightness variance (std / 128)
    import math

    meanL = sum(L) / len(L)
    var = sum((x - meanL) ** 2 for x in L) / max(1, len(L) - 1)
    std = math.sqrt(var)
    brightness_var = _clamp01(std / 128.0)

    # contrast via percentiles
    Ln = sorted(L)
    p5 = Ln[int(0.05 * (len(Ln) - 1))]
    p95 = Ln[int(0.95 * (len(Ln) - 1))]
    contrast = _clamp01((p95 - p5) / 255.0)

    # colorfulness (Hasler and Süsstrunk proxy, lightly normalized)
    rg = []
    yb = []
    for (r, g, b) in pixels:
        rg.append(abs(r - g))
        yb.append(abs((r + g) / 2.0 - b))
    mean_rg = sum(rg) / len(rg)
    mean_yb = sum(yb) / len(yb)
    colorfulness_raw = mean_rg + 0.3 * mean_yb
    colorfulness = _clamp01(colorfulness_raw / 255.0)

    # saturation via HSV mean
    if hasattr(img, "convert"):
        hsv = img.convert("HSV")
        S_vals = [s for (_, s, _) in list(hsv.getdata())]
        saturation = _clamp01(sum(S_vals) / (len(S_vals) * 255.0))
    else:
        saturation = 0.0

    # edge density via simple luminance neighbor diffs
    diffs = 0.0
    total = 0.0
    for y in range(h):
        for x in range(w):
            idx = y * w + x
            if x + 1 < w:
                total += 1
                diffs += abs(L[idx] - L[idx + 1])
            if y + 1 < h:
                total += 1
                diffs += abs(L[idx] - L[idx + w])
    edge_density = _clamp01((diffs / max(1.0, total)) / 64.0)

    return MetricResult(metrics={
        "brightness_var": brightness_var,
        "contrast": contrast,
        "colorfulness": colorfulness,
        "saturation": saturation,
        "edge_density": edge_density,
    })


__all__ = ["MetricResult", "pack_metrics"]

