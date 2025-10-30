from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class SpecCheckResult:
    values: Dict[str, float]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _read_helper_code(paths: Sequence[Path]) -> str:
    for p in paths:
        if p and p.exists():
            try:
                return p.read_text(encoding="utf-8")
            except Exception:
                continue
    return ""


def _extract_viz(payload: object) -> Optional[Dict[str, object]]:
    if isinstance(payload, dict):
        vis = payload.get("visualizations")
        if isinstance(vis, list) and vis:
            v = vis[0]
            if isinstance(v, dict):
                return v
    if isinstance(payload, list) and payload:
        v = payload[0]
        if isinstance(v, dict):
            return v
    return None


def _contains_any(code: str, patterns: Sequence[str]) -> bool:
    return any(p in code for p in patterns)


def _chart_type_score(viz: Dict[str, object], code: str) -> float:
    t = str(viz.get("type", "")).lower()
    if not t:
        return 0.5
    patterns: Dict[str, List[str]] = {
        "bar": ["sns.barplot", "ax.bar("],
        "line": ["sns.lineplot", "ax.plot("],
        "scatter": ["sns.scatterplot", "ax.scatter("],
        "heatmap": ["sns.heatmap", "imshow("],
        "box": ["sns.boxplot"],
        "violin": ["sns.violinplot"],
        "area": ["stackplot(", "fill_between("],
        "swarm": ["sns.swarmplot"],
    }
    pats = patterns.get(t)
    if not pats:
        return 0.5
    return 1.0 if _contains_any(code, pats) else 0.0


def _mapping_score(viz: Dict[str, object], code: str) -> float:
    mapping = viz.get("mapping", {})
    if not isinstance(mapping, dict):
        return 0.5
    score = 0.0
    total = 0
    for key in ("x", "y", "color", "facet"):
        val = mapping.get(key)
        if not isinstance(val, str) or not val:
            continue
        total += 1
        if val in code:
            score += 1
    if total == 0:
        return 0.5
    return score / total


def _scale_score(viz: Dict[str, object], code: str) -> float:
    scales = viz.get("scales", {})
    if not isinstance(scales, dict):
        return 0.5
    score = 0.0
    total = 0
    for axis in ("x", "y"):
        st = scales.get(axis)
        if not isinstance(st, dict):
            continue
        transform = str(st.get("transform", "")).lower()
        if not transform:
            continue
        total += 1
        ok = False
        if transform in {"log", "log10"} and (f"set_{axis}scale(\"log" in code or f"set_{axis}scale('log" in code):
            ok = True
        elif transform == "symlog" and (f"set_{axis}scale(\"symlog" in code or f"set_{axis}scale('symlog" in code):
            ok = True
        elif transform == "sqrt":
            ok = ("np.sqrt(" in code) or ("**0.5" in code)
        elif transform == "time":
            ok = ("mdates" in code) or ("DatetimeIndex" in code)
        elif transform in {"linear", ""}:
            ok = True
        score += 1 if ok else 0
    if total == 0:
        return 0.5
    return score / total


def _units_score(viz: Dict[str, object], code: str) -> float:
    # expect axis labels contain units if provided in spec
    scales = viz.get("scales", {})
    if not isinstance(scales, dict):
        return 0.5
    total = 0
    score = 0.0
    for axis, label_func in (("x", "set_xlabel"), ("y", "set_ylabel")):
        st = scales.get(axis)
        if not isinstance(st, dict):
            continue
        units = st.get("units")
        unit_txt = None
        if isinstance(units, dict):
            unit_txt = units.get("target") or units.get("source")
        elif isinstance(units, str):
            unit_txt = units
        if not unit_txt:
            continue
        total += 1
        ok = (label_func + "(") in code and str(unit_txt) in code
        score += 1 if ok else 0
    if total == 0:
        return 0.5
    return score / total


def _palette_clip_score(viz: Dict[str, object], code: str) -> Tuple[float, float]:
    # palette/cmap presence and color clip via vmin/vmax if clip specified
    color = viz.get("scales", {}).get("color", {}) if isinstance(viz.get("scales"), dict) else {}
    if not isinstance(color, dict):
        color = {}
    palette_override = color.get("palette_override", "")
    clip = color.get("clip", [])
    # palette score
    pal_ok = False
    if palette_override:
        pal_ok = ("palette=" in code) or ("cmap=" in code) or (str(palette_override) in code)
    else:
        # if transform is sequential/diverging, expect cmap usage on heatmap
        transform = str(color.get("transform", "")).lower()
        if transform in {"sequential", "diverging"}:
            pal_ok = ("cmap=" in code) or ("sns.heatmap" in code)
        elif transform in {"categorical", ""}:
            pal_ok = True
    # clip score
    clip_ok = True
    if isinstance(clip, list) and len(clip) == 2:
        clip_ok = ("vmin=" in code) and ("vmax=" in code)
    return (1.0 if pal_ok else 0.0), (1.0 if clip_ok else 0.0)


def _stat_annotations_score(viz: Dict[str, object], code: str) -> float:
    sa = viz.get("stat_annotations", {})
    if not isinstance(sa, dict) or not sa:
        return 1.0
    strategy = str(sa.get("strategy", "")).lower()
    if strategy in {"", "off", "none"}:
        return 1.0
    pats = ["scipy", "wilcoxon", "ttest", "mannwhitney", "kruskal", "anova", "pearsonr", "spearmanr", "kendalltau"]
    clues = ["ax.text(", "bracket", "p=", "p <", "p<=", "stars"]
    return 1.0 if (_contains_any(code, pats) or _contains_any(code, clues)) else 0.0


def _figure_score(viz: Dict[str, object], code: str) -> float:
    fig = viz.get("figure", {})
    if not isinstance(fig, dict):
        return 0.5
    ok = 0
    need = 0
    # dpi
    dpi = fig.get("dpi")
    if dpi:
        need += 1
        if "dpi=" in code:
            ok += 1
    # size
    if fig.get("width_in") or fig.get("height_in"):
        need += 1
        if "figsize=(" in code:
            ok += 1
    # layout flags
    if fig.get("tight_layout") or fig.get("constrained_layout"):
        need += 1
        if ("tight_layout()" in code) or ("set_constrained_layout(True)" in code):
            ok += 1
    if need == 0:
        return 0.5
    return ok / need


def _legend_facet_score(viz: Dict[str, object], code: str) -> Tuple[float, float]:
    mapping = viz.get("mapping", {}) if isinstance(viz.get("mapping"), dict) else {}
    color = mapping.get("color") if isinstance(mapping, dict) else None
    legend_score = 1.0
    if color:
        # expect legend present or not forcibly removed
        legend_score = 1.0 if ("legend()" in code and "remove()" not in code) else 0.5
    facet = mapping.get("facet") if isinstance(mapping, dict) else None
    facet_score = 1.0
    if facet:
        facet_score = 1.0 if ("FacetGrid" in code or "col=" in code or "row=" in code) else 0.0
    return legend_score, facet_score


def _expected_intents(viz: Dict[str, object]) -> Dict[str, bool]:
    mapping = viz.get("mapping", {}) if isinstance(viz.get("mapping"), dict) else {}
    st = viz.get("scales", {}) if isinstance(viz.get("scales"), dict) else {}
    sa = viz.get("stat_annotations", {}) if isinstance(viz.get("stat_annotations"), dict) else {}
    t = str(viz.get("type", "")).lower()

    trend = t in {"line", "area"}
    if isinstance(mapping, dict):
        trend = trend or (str(mapping.get("x", "")).lower() in {"time", "date", "datetime"})
        if isinstance(sa, dict):
            inputs = sa.get("inputs", {}) if isinstance(sa.get("inputs"), dict) else {}
            trend = trend or bool(inputs.get("time"))
    if isinstance(st, dict):
        xst = st.get("x", {}) if isinstance(st.get("x"), dict) else {}
        trend = trend or (str(xst.get("transform", "")).lower() == "time")

    comparison = t in {"bar", "box", "violin"}
    if isinstance(mapping, dict):
        comparison = comparison or bool(mapping.get("color")) or bool(mapping.get("facet"))
    if isinstance(sa, dict):
        design = sa.get("design", {}) if isinstance(sa.get("design"), dict) else {}
        inputs = sa.get("inputs", {}) if isinstance(sa.get("inputs"), dict) else {}
        comparison = comparison or bool(design.get("baseline_group")) or bool(inputs.get("group"))

    correlation = t in {"scatter"}
    if isinstance(sa, dict):
        tests = sa.get("tests", {}) if isinstance(sa.get("tests"), dict) else {}
        corr = tests.get("correlation", {}) if isinstance(tests.get("correlation"), dict) else {}
        correlation = correlation or bool(corr.get("method"))

    statistics = False
    if isinstance(sa, dict):
        strategy = str(sa.get("strategy", "")).lower()
        statistics = strategy not in {"", "off", "none"}
        tests = sa.get("tests", {}) if isinstance(sa.get("tests"), dict) else {}
        statistics = statistics or bool(tests)

    return {
        "trend": bool(trend),
        "comparison": bool(comparison),
        "correlation": bool(correlation),
        "statistics": bool(statistics),
    }


def _present_intents_in_code(code: str) -> Dict[str, bool]:
    return {
        "trend": ("sns.lineplot" in code) or ("ax.plot(" in code) or ("rolling(" in code),
        "comparison": ("sns.barplot" in code) or ("ax.bar(" in code) or ("sns.boxplot" in code) or ("sns.violinplot" in code),
        "correlation": ("sns.regplot" in code) or ("sns.lmplot" in code) or ("pearsonr" in code) or ("spearmanr" in code),
        "statistics": ("scipy" in code) or ("wilcoxon" in code) or ("ttest" in code) or ("anova" in code) or ("mannwhitney" in code) or ("kruskal" in code),
    }


def _caption_spec_coverage(viz: Dict[str, object], caption_text: str) -> float:
    caption = caption_text.lower()
    tokens: List[str] = []
    # mapping fields
    mapping = viz.get("mapping", {}) if isinstance(viz.get("mapping"), dict) else {}
    for key in ("x", "y", "color", "facet"):
        val = mapping.get(key)
        if isinstance(val, str) and val:
            tokens.append(val)
    # stat_annotations inputs
    sa = viz.get("stat_annotations", {}) if isinstance(viz.get("stat_annotations"), dict) else {}
    inputs = sa.get("inputs", {}) if isinstance(sa.get("inputs"), dict) else {}
    for key in ("value", "group", "pair", "block", "facet", "baseline_label", "time"):
        val = inputs.get(key)
        if isinstance(val, str) and val:
            tokens.append(val)
    # dedup
    uniq = []
    for t in tokens:
        t = t.strip().lower()
        if not t:
            continue
        if t not in uniq:
            uniq.append(t)
    if not uniq:
        return 0.5
    hit = 0
    for t in uniq:
        if t in caption or t.replace("_", " ") in caption:
            hit += 1
    return hit / len(uniq)


def compute_spec_checks(
    visualizations_path: Path,
    helper_paths: Sequence[Path],
    caption_txt_path: Optional[Path] = None,
) -> SpecCheckResult:
    values: Dict[str, float] = {}
    if not visualizations_path.exists():
        return SpecCheckResult(values={})
    try:
        payload = json.loads(visualizations_path.read_text(encoding="utf-8"))
    except Exception:
        return SpecCheckResult(values={})
    viz = _extract_viz(payload)
    if not viz:
        return SpecCheckResult(values={})
    code = _read_helper_code(helper_paths)
    if not code:
        return SpecCheckResult(values={})

    vals: Dict[str, float] = {}
    vals["spec_type"] = _chart_type_score(viz, code)
    vals["spec_mapping"] = _mapping_score(viz, code)
    vals["spec_scales"] = _scale_score(viz, code)
    vals["spec_units"] = _units_score(viz, code)
    pal, clip = _palette_clip_score(viz, code)
    vals["spec_palette"] = pal
    vals["spec_clip"] = clip
    vals["spec_stat_ann"] = _stat_annotations_score(viz, code)
    vals["spec_fig"] = _figure_score(viz, code)
    legend, facet = _legend_facet_score(viz, code)
    vals["spec_legend"] = legend
    vals["spec_facet"] = facet

    # overall adherence (mean of available)
    if vals:
        vals["spec_adherence"] = sum(vals.values()) / len(vals)

    # intents
    intents_e = _expected_intents(viz)
    intents_p = _present_intents_in_code(code)
    for key, expected in intents_e.items():
        present = intents_p.get(key, False)
        if expected:
            vals[f"intent_{key}"] = 1.0 if present else 0.0
        else:
            vals[f"intent_{key}"] = 0.5
    # overall functionality adherence: mean over expected intents only (if any), else 0.5
    expected_keys = [k for k, v in intents_e.items() if v]
    if expected_keys:
        vals["spec_functionality"] = sum(vals[f"intent_{k}"] for k in expected_keys) / len(expected_keys)
    else:
        vals["spec_functionality"] = 0.5

    # caption coverage
    cap_cov = 0.5
    if caption_txt_path and caption_txt_path.exists():
        try:
            cap_text = caption_txt_path.read_text(encoding="utf-8")
            cap_cov = _caption_spec_coverage(viz, cap_text)
        except Exception:
            cap_cov = 0.5
    vals["caption_spec_coverage"] = cap_cov
    return SpecCheckResult(values=vals)


__all__ = ["SpecCheckResult", "compute_spec_checks"]
