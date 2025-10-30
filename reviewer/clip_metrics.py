from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple


import base64

try:  # optional heavy deps
    import torch  # type: ignore
    import open_clip  # type: ignore
except Exception:  # pragma: no cover - allow environment without torch/open_clip
    torch = None  # type: ignore
    open_clip = None  # type: ignore

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None  # type: ignore


@dataclass
class CLIPConfig:
    # Default aligned with common LAION aesthetic head (vit_l_14)
    model_name: str = "ViT-L-14"
    pretrained: str = "openai"
    device: Optional[str] = None  # "cuda" | "cpu" | None(auto)


def _device(cfg: Optional[CLIPConfig]) -> str:
    if cfg and cfg.device:
        return cfg.device
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():  # type: ignore[attr-defined]
        return "cuda"
    return "cpu"


@lru_cache(maxsize=2)
def _get_open_clip(model_name: str, pretrained: str, device: str):
    if open_clip is None or torch is None:
        raise RuntimeError("open_clip/torch is not available.")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device)
    model.eval()
    return model, preprocess, tokenizer


def _l2_normalize(x):
    if torch is None:
        return x
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)


def embed_image(image_path: Path, *, cfg: Optional[CLIPConfig] = None):
    if Image is None:
        raise RuntimeError("Pillow is not available.")
    device = _device(cfg)
    model, preprocess, _ = _get_open_clip(
        (cfg.model_name if cfg else "ViT-B-32"),
        (cfg.pretrained if cfg else "laion2b_s34b_b79k"),
        device,
    )
    img = Image.open(image_path).convert("RGB")
    image = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image)
    image_features = _l2_normalize(image_features)
    return image_features


def embed_text(texts: List[str], *, cfg: Optional[CLIPConfig] = None):
    device = _device(cfg)
    model, _, tokenizer = _get_open_clip(
        (cfg.model_name if cfg else "ViT-B-32"),
        (cfg.pretrained if cfg else "laion2b_s34b_b79k"),
        device,
    )
    tokens = tokenizer(texts)
    if hasattr(tokens, "to"):
        tokens = tokens.to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
    text_features = _l2_normalize(text_features)
    return text_features


def _sim_to_unit(sim: float, temperature: float = 1.0) -> float:
    # sim in [-1,1] → unit in [0,1]
    if temperature <= 0:
        temperature = 1.0
    x = sim / temperature
    # map [-1,1] → [0,1] smoothly
    return max(0.0, min(1.0, 0.5 * (math.tanh(1.5 * x) + 1.0)))


def score_clip_caption_alignment(
    image_path: Path,
    texts: List[str],
    *,
    cfg: Optional[CLIPConfig] = None,
    temperature: float = 1.0,
) -> float:
    if open_clip is None or torch is None:
        return 0.0
    if not texts:
        return 0.0
    image_features = embed_image(image_path, cfg=cfg)
    text_features = embed_text(texts, cfg=cfg)
    sims = (image_features @ text_features.T).squeeze(0)  # cosine sims since features are normalized
    best = float(sims.max().item())
    return _sim_to_unit(best, temperature=temperature)


def score_prompt_bank(
    image_path: Path,
    positives: List[str],
    negatives: List[str],
    *,
    cfg: Optional[CLIPConfig] = None,
) -> float:
    if open_clip is None or torch is None:
        return 0.0
    image_features = embed_image(image_path, cfg=cfg)
    pos_features = embed_text(positives, cfg=cfg)
    neg_features = embed_text(negatives, cfg=cfg)
    pos_sim = float((image_features @ pos_features.T).mean().item())
    neg_sim = float((image_features @ neg_features.T).mean().item())
    # difference → [0,1]
    return _sim_to_unit((pos_sim - neg_sim) / 2.0)


def score_clip_aesthetic(
    image_path: Path,
    *,
    cfg: Optional[CLIPConfig] = None,
    head_path: Optional[Path] = None,
) -> float:
    """
    Aesthetic predictor (1–10 → [0,1]). If head weights are not available,
    fallback to a prompt-bank proxy.
    """
    if open_clip is None or torch is None:
        return 0.0
    device = _device(cfg)
    image_features = embed_image(image_path, cfg=cfg)

    # Resolve default head path if not provided
    if head_path is None:
        # 1) local weights folder next to this module
        local = Path(__file__).resolve().parent / "weights" / "sa_0_4_vit_l_14_linear.pth"
        if local.exists():
            head_path = local
        else:
            # 2) LAION default cache
            cache = Path.home() / ".cache" / "emb_reader" / "sa_0_4_vit_l_14_linear.pth"
            if cache.exists():
                head_path = cache

    # Try linear head weights: a dict with keys {"weight": Tensor[n], "bias": float}
    if head_path and head_path.exists():
        # Support LAION .pth/.pt as well as simple pickle with {weight,bias}
        # 1) Try torch state_dict
        try:
            sd = None
            if str(head_path).lower().endswith((".pth", ".pt")):
                sd = torch.load(str(head_path), map_location=device)
            if sd is not None and isinstance(sd, dict):
                # common keys: 'weight'/'bias' or 'linear.weight'/'linear.bias'
                if "weight" in sd and "bias" in sd:
                    w = torch.tensor(sd["weight"], device=device, dtype=image_features.dtype)
                    b = float(sd["bias"]) if not isinstance(sd["bias"], torch.Tensor) else float(sd["bias"].item())
                elif "linear.weight" in sd and "linear.bias" in sd:
                    w = sd["linear.weight"].to(device=device, dtype=image_features.dtype)
                    b = float(sd["linear.bias"].item())
                else:
                    w = None
                    b = 0.0
                if w is not None:
                    if w.ndim == 1:
                        w = w.unsqueeze(0)
                    y = (image_features @ w.T).squeeze(0).item() + b
                    val = (y - 1.0) / 9.0
                    return float(max(0.0, min(1.0, val)))
        except Exception:
            pass
        # 2) Fallback: pickle with {weight,bias}
        try:
            import pickle  # lazy import
            data = pickle.loads(head_path.read_bytes())
            w = torch.tensor(data["weight"], device=device, dtype=image_features.dtype)
            b = float(data.get("bias", 0.0))
            if w.ndim == 1:
                w = w.unsqueeze(0)
            y = (image_features @ w.T).squeeze(0).item() + b
            val = (y - 1.0) / 9.0
            return float(max(0.0, min(1.0, val)))
        except Exception:
            pass

    # Fallback to prompt-bank
    positives = [
        "清晰、整洁、排版规范的学术图表，适度留白，标签易读，对比度良好",
        "高质量发表级图像，统一色图与字体，轴刻度不拥挤",
    ]
    negatives = [
        "刻度拥挤、低对比、颜色刺眼、风格不一致、杂乱",
        "低分辨率、文字模糊、标注遮挡数据",
    ]
    return score_prompt_bank(image_path, positives, negatives, cfg=cfg)


__all__ = [
    "CLIPConfig",
    "embed_image",
    "embed_text",
    "score_clip_caption_alignment",
    "score_prompt_bank",
    "score_clip_aesthetic",
]
