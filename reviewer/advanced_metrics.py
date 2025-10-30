from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None  # type: ignore


@dataclass
class AdvancedMetrics:
    values: Dict[str, float]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _load_rgb(image_path: Path) -> Optional[Tuple["Image.Image", "np.ndarray"]]:  # type: ignore[name-defined]
    if Image is None or np is None or not image_path.exists():
        return None
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    return img, arr


def wcag_text_contrast_proxy(image_path: Path) -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.0
    img, arr = data
    # luminance
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # Otsu-like split: use global median as threshold proxy
    th = float(np.median(L))
    fg = L[L < th]
    bg = L[L >= th]
    if fg.size == 0 or bg.size == 0:
        return 0.0
    L1 = max(1.0, float(np.mean(bg)) + 5.0)
    L2 = max(1.0, float(np.mean(fg)) + 5.0)
    contrast = (L1 + 0.05) / (L2 + 0.05) if L1 > L2 else (L2 + 0.05) / (L1 + 0.05)
    # map typical range [1, 10] to [0,1]
    return _clamp01((contrast - 1.0) / 9.0)


def clutter_highfreq_energy(image_path: Path) -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.0
    _, arr = data
    # simple gradient magnitude
    gx = np.zeros_like(arr[..., 0])
    gy = np.zeros_like(arr[..., 0])
    gx[:, 1:-1] = arr[..., 0][:, 2:] - arr[..., 0][:, :-2]
    gy[1:-1, :] = arr[..., 0][2:, :] - arr[..., 0][:-2, :]
    mag = np.hypot(gx, gy)
    # normalize by intensity
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    norm = np.mean(mag) / (np.mean(L) + 1e-6)
    # map to [0,1], lower is better → invert to 'readability'
    return _clamp01(1.0 - min(1.0, norm / 10.0))


def clutter_pixel_occupancy(image_path: Path) -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.0
    _, arr = data
    # consider near-white background as empty
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    occupancy = 1.0 - float((L > 240).mean())
    # map occupancy to a comfort band: 0.2~0.6 → good
    if occupancy <= 0.2:
        score = occupancy / 0.2
    elif occupancy <= 0.6:
        score = 1.0
    else:
        score = max(0.0, 1.0 - (occupancy - 0.6) / 0.4)
    return _clamp01(score)


def clutter_line_junction(image_path: Path) -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.0
    _, arr = data
    # edge maps on R channel (proxy)
    r = arr[..., 0]
    gx = np.zeros_like(r)
    gy = np.zeros_like(r)
    gx[:, 1:-1] = r[:, 2:] - r[:, :-2]
    gy[1:-1, :] = r[2:, :] - r[:-2, :]
    magx = np.abs(gx)
    magy = np.abs(gy)
    # junctions where both exceed percentile threshold
    tx = np.percentile(magx, 95)
    ty = np.percentile(magy, 95)
    junctions = (magx > tx) & (magy > ty)
    density = float(junctions.mean())
    # fewer junctions is often cleaner → invert
    return _clamp01(1.0 - min(1.0, density * 50.0))


def dpi_resolution_penalty(image_path: Path) -> float:
    if Image is None:
        return 0.0
    img = Image.open(image_path)
    w, h = img.size
    # comfort size band: >=1600x1200 → 1.0; 800x600 → 0.5; <600x450 → 0.2
    area = w * h
    if w >= 1600 and h >= 1200:
        return 1.0
    if w >= 800 and h >= 600:
        return 0.5 + 0.5 * min((w - 800) / 800.0, (h - 600) / 600.0)
    if w >= 600 and h >= 450:
        return 0.2 + 0.3 * min((w - 600) / 200.0, (h - 450) / 150.0)
    return 0.1


# ---- Color space helpers for ΔE2000 ----

def _rgb_to_xyz(rgb: "np.ndarray") -> "np.ndarray":
    rgb = rgb / 255.0
    mask = rgb > 0.04045
    rgb_lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = rgb_lin @ M.T
    return xyz


def _xyz_to_lab(xyz: "np.ndarray") -> "np.ndarray":
    # D65 reference white
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz_n = xyz / ref
    epsilon = 216 / 24389
    kappa = 24389 / 27

    def f(t):
        return np.where(t > epsilon, np.cbrt(t), (kappa * t + 16) / 116)

    fx, fy, fz = f(xyz_n[..., 0]), f(xyz_n[..., 1]), f(xyz_n[..., 2])
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def _deltaE2000(lab1: "np.ndarray", lab2: "np.ndarray") -> "np.ndarray":
    # Vectorized ΔE2000 implementation (approx)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    avg_lp = (L1 + L2) / 2.0
    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    avg_C1_C2 = (C1 + C2) / 2.0
    G = 0.5 * (1 - np.sqrt((avg_C1_C2 ** 7) / (avg_C1_C2 ** 7 + 25 ** 7)))
    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)
    avg_Cp = (C1p + C2p) / 2.0
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    Hdp = h2p - h1p
    Hdp = np.where(Hdp > 180, Hdp - 360, Hdp)
    Hdp = np.where(Hdp < -180, Hdp + 360, Hdp)
    avg_Hp = (h1p + h2p + np.where(np.abs(h1p - h2p) > 180, 360, 0)) / 2.0
    T = 1 - 0.17 * np.cos(np.radians(avg_Hp - 30)) + 0.24 * np.cos(np.radians(2 * avg_Hp)) + 0.32 * np.cos(np.radians(3 * avg_Hp + 6)) - 0.20 * np.cos(np.radians(4 * avg_Hp - 63))
    dLp = L2 - L1
    dCp = C2p - C1p
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(Hdp / 2.0))
    SL = 1 + (0.015 * (avg_lp - 50) ** 2) / np.sqrt(20 + (avg_lp - 50) ** 2)
    SC = 1 + 0.045 * avg_Cp
    SH = 1 + 0.015 * avg_Cp * T
    Rt = -2 * np.sqrt((avg_Cp ** 7) / (avg_Cp ** 7 + 25 ** 7)) * np.sin(np.radians(60 * np.exp(-(((avg_Hp - 275) / 25) ** 2))))
    dE = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + Rt * (dCp / SC) * (dHp / SH))
    return dE


def _simulate_colorblind(arr: "np.ndarray", mode: str) -> "np.ndarray":
    # Simple LMS-based simulation
    # RGB -> LMS
    M_RGB2LMS = np.array([
        [17.8824, 43.5161, 4.11935],
        [3.45565, 27.1554, 3.86714],
        [0.0299566, 0.184309, 1.46709],
    ], dtype=np.float32)
    M_LMS2RGB = np.linalg.inv(M_RGB2LMS)
    rgb = arr.reshape(-1, 3)
    lms = (rgb @ M_RGB2LMS.T)
    if mode == "deuteranopia":
        # remove M channel (approx)
        lms[:, 1] = lms[:, 0] * 0.0 + lms[:, 2] * 0.0
    elif mode == "protanopia":
        # remove L channel (approx)
        lms[:, 0] = lms[:, 1] * 0.0 + lms[:, 2] * 0.0
    else:
        return arr
    rgb_sim = (lms @ M_LMS2RGB.T)
    rgb_sim = np.clip(rgb_sim, 0, 255)
    return rgb_sim.reshape(arr.shape).astype(np.float32)


def colorblind_safety_min_deltaE(image_path: Path, *, k: int = 6, mode: str = "deuteranopia") -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.0
    _, arr = data
    H, W, _ = arr.shape
    # mask near-white
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    mask = L < 245
    samples = arr[mask]
    if samples.size < 1000:
        samples = arr.reshape(-1, 3)
    # kmeans (simple)
    rng = np.random.default_rng(42)
    if samples.shape[0] < k:
        k = max(2, samples.shape[0])
    idx = rng.choice(samples.shape[0], size=min(20000, samples.shape[0]), replace=False)
    subset = samples[idx]
    # init centers
    c_idx = rng.choice(subset.shape[0], size=min(k, subset.shape[0]), replace=False)
    centers = subset[c_idx].astype(np.float32)
    for _ in range(8):
        # assign
        dists = ((subset[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        for j in range(centers.shape[0]):
            pts = subset[labels == j]
            if len(pts) > 0:
                centers[j] = pts.mean(axis=0)
    # deltaE in original and simulated
    xyz = _rgb_to_xyz(centers)
    lab = _xyz_to_lab(xyz)
    centers_s = _simulate_colorblind(centers, mode=mode)
    xyz_s = _rgb_to_xyz(centers_s)
    lab_s = _xyz_to_lab(xyz_s)
    # pairwise min ΔE
    n = centers.shape[0]
    if n < 2:
        return 0.0
    min_de = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            de = float(_deltaE2000(lab[i], lab[j]))
            min_de = min(min_de, de)
    min_de_sim = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            de = float(_deltaE2000(lab_s[i], lab_s[j]))
            min_de_sim = min(min_de_sim, de)
    # map ΔE threshold ~10 → good
    score = _clamp01(min_de_sim / 20.0)
    return score


def colormap_consistency(image_path: Path) -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.0
    _, arr = data
    # compute hue monotonicity across brightness quantiles
    import colorsys

    H, W, _ = arr.shape
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    q = np.quantile(L, np.linspace(0.1, 0.9, 9))
    hues = []
    for i in range(len(q) - 1):
        mask = (L >= q[i]) & (L < q[i + 1])
        if mask.sum() < 100:
            continue
        sel = arr[mask] / 255.0
        hs = [colorsys.rgb_to_hsv(float(r), float(g), float(b))[0] for r, g, b in sel[:: max(1, len(sel) // 2000)]]
        if not hs:
            continue
        hues.append(np.mean(hs))
    if len(hues) < 3:
        return 0.5
    diffs = np.diff(hues)
    # measure monotonicity: fraction of diffs with same sign
    pos = (diffs > 0).sum()
    neg = (diffs < 0).sum()
    mono = max(pos, neg) / max(1, len(diffs))
    return 0.5 + 0.5 * mono


def tick_overlap_proxy(image_path: Path) -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.0
    _, arr = data
    H, W, _ = arr.shape
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # bottom strip & left strip
    bh = max(4, H // 8)
    lw = max(4, W // 8)
    bottom = L[H - bh : H, :]
    left = L[:, :lw]
    # edge along axis
    def edge_density(line_img):
        gx = np.zeros_like(line_img)
        gx[:, 1:-1] = line_img[:, 2:] - line_img[:, :-2]
        return np.mean(np.abs(gx))

    ed_b = edge_density(bottom)
    ed_l = edge_density(left.T)
    # normalize by global intensity
    norm = (ed_b + ed_l) / (np.mean(L) + 1e-6)
    # map to overlap proxy: higher →更可能过密，返回 [0,1]，0更好
    overlap = min(1.0, norm / 50.0)
    return _clamp01(1.0 - overlap)


def gridline_balance(image_path: Path) -> float:
    data = _load_rgb(image_path)
    if data is None:
        return 0.5
    _, arr = data
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    gy = np.zeros_like(L)
    gy[1:-1, :] = L[2:, :] - L[:-2, :]
    gx = np.zeros_like(L)
    gx[:, 1:-1] = L[:, 2:] - L[:, :-2]
    v = np.mean(np.abs(gx))
    h = np.mean(np.abs(gy))
    ratio = (v + h) / (np.mean(L) + 1e-6)
    # best around ~0.15
    diff = abs(ratio - 0.15)
    score = max(0.0, 1.0 - diff / 0.15)
    return _clamp01(score)


def compute_advanced_metrics(image_path: Path) -> AdvancedMetrics:
    values: Dict[str, float] = {}
    values["wcag_text_contrast"] = wcag_text_contrast_proxy(image_path)
    values["clutter_highfreq"] = clutter_highfreq_energy(image_path)
    values["clutter_occupancy"] = clutter_pixel_occupancy(image_path)
    values["clutter_junction"] = clutter_line_junction(image_path)
    values["dpi_resolution"] = dpi_resolution_penalty(image_path)
    values["colorblind_safety"] = colorblind_safety_min_deltaE(image_path, mode="deuteranopia")
    values["colormap_consistency"] = colormap_consistency(image_path)
    values["tick_overlap"] = tick_overlap_proxy(image_path)
    values["gridline_balance"] = gridline_balance(image_path)
    # Clamp all
    for k, v in list(values.items()):
        values[k] = float(_clamp01(float(v)))
    return AdvancedMetrics(values=values)


__all__ = [
    "AdvancedMetrics",
    "compute_advanced_metrics",
    "wcag_text_contrast_proxy",
    "clutter_highfreq_energy",
    "clutter_pixel_occupancy",
    "clutter_line_junction",
    "dpi_resolution_penalty",
    "colorblind_safety_min_deltaE",
    "colormap_consistency",
    "tick_overlap_proxy",
    "gridline_balance",
]
