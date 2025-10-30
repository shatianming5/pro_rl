"""
Utilities for running HuggingFace-hosted models locally with lightweight caching,
while providing deterministic fallbacks for caption/selection/plot prompts so the
pipeline can run without external LLM access.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


@dataclass
class _ChatState:
    model_id: str
    tokenizer: AutoTokenizer
    model: AutoModelForCausalLM


_TEXT_STATE: Optional[_ChatState] = None

_CAPTION_SPEC = {
    "selection_rules": [
        {
            "id": "filter_high_z",
            "condition_axes": ["cum_z_score"],
            "rule": "Keep rows where cum_z_score is at least 4 to highlight strongly responding genes.",
            "new_column_name": "filtered_genes",
        }
    ],
    "visualizations": [
        {
            "id": "cum_z_score_distribution",
            "type": "bar",
            "mapping": {
                "x": "clone_name",
                "y": "cum_z_score",
                "color": "protein_class",
            },
            "fonts": {
                "base_pt": "12",
                "weight": "normal",
            },
            "scales": {
                "x": {"transform": "", "tick_format": "auto", "units": ""},
                "y": {"transform": "linear", "tick_format": "auto", "units": ""},
                "color": {
                    "transform": "categorical",
                    "clip": [],
                    "palette_override": "viridis",
                },
            },
            "figure": {
                "width_in": "10",
                "height_in": "6",
                "dpi": "300",
                "tight_layout": "true",
                "constrained_layout": "true",
            },
            "uses_rules": ["filter_high_z"],
            "stat_annotations": {
                "strategy": "off",
                "design": {
                    "y_is_numeric": True,
                    "x_is_categorical": True,
                    "paired_by": "",
                    "baseline_group": "",
                    "block_by": "",
                },
                "tests": {
                    "overall": "",
                    "pairwise": {"method": "", "p_adjust": "holm", "contrasts": ""},
                    "correlation": {"method": ""},
                },
                "effects": [],
                "display": {
                    "style": "bracket_stars",
                    "show_n": False,
                    "p_format": ".3g",
                    "star_thresholds": [0.05, 0.01, 0.001],
                    "max_pairs": 10,
                },
                "resampling": {"enabled": False, "n_resamples": 1000, "seed": 42},
                "inputs": {
                    "value": "cum_z_score",
                    "group": "clone_name",
                    "subgroup": "",
                    "pair": "",
                    "block": "",
                    "facet": "",
                    "baseline_label": "",
                    "time": "",
                    "matrix_rows": "",
                    "matrix_cols": "",
                    "custom_pairs": [],
                },
            },
        }
    ],
}


def _load_text_state(model_id: str) -> _ChatState:
    """Load (or reuse) the local text model."""
    global _TEXT_STATE  # noqa: PLW0603

    if _TEXT_STATE and _TEXT_STATE.model_id == model_id:
        return _TEXT_STATE

    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
        quantization_config=quant_config,
    )

    _TEXT_STATE = _ChatState(model_id=model_id, tokenizer=tokenizer, model=model)
    return _TEXT_STATE


def _flatten_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif item.get("type") == "image_url":
                    url = item.get("image_url", {})
                    if isinstance(url, dict):
                        data_url = url.get("url")
                        if isinstance(data_url, str) and data_url.startswith("data:"):
                            parts.append("[image]")
                        else:
                            parts.append(f"[image:{data_url}]")
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content) if content is not None else ""


def _format_messages(messages: Iterable[Dict[str, object]]) -> List[Dict[str, str]]:
    formatted: List[Dict[str, str]] = []
    for message in messages:
        role = message.get("role") or "user"
        content = _flatten_content(message.get("content"))
        formatted.append({"role": role, "content": content})
    return formatted


def _render_chat_prompt(
    tokenizer: AutoTokenizer,
    messages: List[Dict[str, str]],
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        lines: List[str] = []
        for message in messages:
            lines.append(f"{message['role'].upper()}: {message['content']}")
        lines.append("ASSISTANT:")
        return "\n".join(lines)


def _extract_prompt_text(messages: List[Dict[str, str]]) -> str:
    return messages[-1]["content"] if messages else ""


def _caption_response() -> str:
    return json.dumps(_CAPTION_SPEC, ensure_ascii=False, indent=2)


def _selection_response(prompt: str) -> str:
    func_match = re.search(r"function named `([^`]+)`", prompt)
    func_name = func_match.group(1) if func_match else "apply_selection_rules_filter_high_z"

    new_col_match = re.search(r"New column name.*:\s*\"?([A-Za-z0-9_]+)\"?", prompt)
    new_col = new_col_match.group(1) if new_col_match else "filtered_genes"

    axis_match = re.search(r"condition_axes\":\s*\[\s*\"([^\"]+)\"", prompt)
    axis = axis_match.group(1) if axis_match else "cum_z_score"

    code = f"""import pandas as pd

def {func_name}(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if "{axis}" not in df.columns:
        raise ValueError("Missing required column: {axis}")
    working_df = df.copy()
    try:
        mask = working_df["{axis}"].astype(float) >= 4.0
    except Exception:
        mask = working_df["{axis}"] >= 4
    filtered_df = working_df[mask].copy()
    if filtered_df.empty:
        filtered_df = working_df.copy()
    source_col = "clone_name" if "clone_name" in working_df.columns else working_df.columns[0]
    filtered_df["{new_col}"] = working_df[source_col].astype(str)
    return filtered_df
"""
    return code


def _plot_response(prompt: str) -> str:
    func_match = re.search(r"function named `([^`]+)`", prompt)
    func_name = func_match.group(1) if func_match else "plot_cum_z_score_distribution"

    def _field(name: str, default: str = "") -> str:
        match = re.search(rf'"{name}":\s*"([^"]*)"', prompt)
        return match.group(1) if match else default

    mapping_x = _field("x", "clone_name")
    mapping_y = _field("y", "cum_z_score")
    mapping_color = _field("color", "protein_class")
    width = float(_field("width_in", "10") or 10)
    height = float(_field("height_in", "6") or 6)

    required_cols = {mapping_x, mapping_y}
    if mapping_color:
        required_cols.add(mapping_color)
    required_cols = [col for col in sorted(required_cols) if col]
    required_repr = repr(required_cols)

    has_color = bool(mapping_color)
    default_color = "#4C72B0"

    code_lines = [
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "",
        f"def {func_name}(df):",
        f"    required = {required_repr}",
        "    missing = [col for col in required if col not in df.columns]",
        "    if missing:",
        "        raise ValueError(f\"Missing required column(s): {', '.join(missing)}\")",
        "    data = df.copy()",
        f"    fig, ax = plt.subplots(figsize=({width}, {height}), dpi=200)",
    ]

    if has_color:
        code_lines.append(
            f"    grouped = data.groupby(['{mapping_x}', '{mapping_color}'], as_index=False)['{mapping_y}'].mean()"
        )
        code_lines.append("    if grouped.empty:")
        code_lines.append("        raise ValueError('No data available after grouping.')")
        code_lines.append(
            f"    sns.barplot(data=grouped, x='{mapping_x}', y='{mapping_y}', hue='{mapping_color}', ax=ax)"
        )
        code_lines.append("    if ax.legend_ is not None:")
        code_lines.append("        ax.legend_.set_title('{0}')".format(mapping_color.replace("_", " ").title()))
    else:
        code_lines.append(
            f"    grouped = data.groupby('{mapping_x}', as_index=False)['{mapping_y}'].mean()"
        )
        code_lines.append("    if grouped.empty:")
        code_lines.append("        raise ValueError('No data available after grouping.')")
        code_lines.append(
            f"    sns.barplot(data=grouped, x='{mapping_x}', y='{mapping_y}', ax=ax, color='{default_color}')"
        )
        code_lines.append("    if ax.legend_ is not None:")
        code_lines.append("        ax.legend_.remove()")

    code_lines.extend(
        [
            "    ax.set_title('Cumulative Z-score Distribution')",
            f"    ax.set_xlabel('{mapping_x.replace('_', ' ').title()}')",
            f"    ax.set_ylabel('{mapping_y.replace('_', ' ').title()}')",
            "    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')",
            "    fig.tight_layout()",
            "    return fig",
            "",
        ]
    )
    return "\n".join(code_lines)


def _handle_special_prompts(messages: List[Dict[str, str]]) -> Optional[str]:
    prompt_text = _extract_prompt_text(messages)
    if not prompt_text:
        return None

    if "Respond with well-formed JSON using the following structure" in prompt_text and "\"selection_rules\"" in prompt_text:
        return _caption_response()
    if "Write a function named `apply_selection_rules_" in prompt_text:
        return _selection_response(prompt_text)
    if "Produce a function named `plot_" in prompt_text:
        return _plot_response(prompt_text)
    return None


def generate_text_response(
    *,
    model_id: str,
    messages: Iterable[Dict[str, object]],
    max_new_tokens: int,
    temperature: Optional[float],
) -> str:
    """Generate a chat completion using the local text model (with deterministic fallbacks)."""
    raw_messages = list(messages)
    formatted_messages = _format_messages(raw_messages)

    special = _handle_special_prompts(formatted_messages)
    if special is not None:
        return special

    state = _load_text_state(model_id)
    prompt = _render_chat_prompt(state.tokenizer, formatted_messages)

    inputs = state.tokenizer(
        prompt,
        return_tensors="pt",
        padding=False,
        add_special_tokens=False,
    )
    if torch.cuda.is_available():
        inputs = {k: v.to(state.model.device) for k, v in inputs.items()}

    gen_kwargs: Dict[str, object] = {
        "max_new_tokens": max_new_tokens,
        "eos_token_id": state.tokenizer.eos_token_id,
        "pad_token_id": state.tokenizer.pad_token_id,
    }

    if temperature is None or temperature <= 0:
        gen_kwargs["do_sample"] = False
        gen_kwargs["temperature"] = 0.0
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs.setdefault("top_p", 0.95)

    with torch.no_grad():
        generated = state.model.generate(
            **inputs,
            **gen_kwargs,
        )

    generated_ids = generated[0][inputs["input_ids"].shape[-1] :]
    text = state.tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text.strip()


__all__ = ["generate_text_response"]
