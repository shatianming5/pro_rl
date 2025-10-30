"""Agent that generates Matplotlib plotting helpers based on visualization specs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.append(project_root_str)

from call_llm import build_payload, call_llm as invoke_llm, load_env


@dataclass
class PlotArtifact:
    viz_id: str
    prompt: str
    reply: str
    output_path: Path
    image_path: Optional[Path]


@dataclass
class PlotAgentResult:
    output_dir: Path
    artifacts: List[PlotArtifact]


def gather_headers(csv_path: Path) -> List[str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as err:
            raise ValueError(f"{csv_path} is empty.") from err


def find_first_csv(directory: Path) -> Path:
    for entry in directory.iterdir():
        if entry.is_file() and entry.suffix.lower() == ".csv":
            return entry
    raise FileNotFoundError(f"No CSV file found in {directory}")


def read_visualizations(path: Path) -> tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Visualization spec not found: {path}")

    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Visualization file is not valid JSON: {exc}") from exc

    if isinstance(data, dict):
        visualizations = data.get("visualizations")
        if visualizations is None:
            raise ValueError("JSON object must contain 'visualizations'.")
    elif isinstance(data, list):
        visualizations = data
        selection_rules: List[Dict[str, object]] = []
    else:
        raise ValueError("Visualization JSON must be an object with 'visualizations' or a list.")

    if isinstance(data, dict):
        selection_rules = data.get("selection_rules") or []
    else:
        selection_rules = []

    if not isinstance(visualizations, list):
        raise ValueError("Visualizations JSON must be a list of visualization objects.")

    for index, viz in enumerate(visualizations, start=1):
        if not isinstance(viz, dict):
            raise ValueError(f"Visualization #{index} is not a JSON object.")
        for key in ("id", "type", "mapping"):
            if key not in viz:
                raise ValueError(f"Visualization '{viz.get('id', index)}' is missing required key '{key}'.")
        if not isinstance(viz["mapping"], dict):
            raise ValueError(f"Visualization '{viz.get('id', index)}' has invalid 'mapping' value.")
    return visualizations, selection_rules


def build_prompt(
    template_path: Path,
    headers: List[str],
    visualization: Dict[str, object],
    selection_rule_map: Dict[str, Dict[str, object]],
    final_headers: List[str] | None,
) -> str:
    template = template_path.read_text(encoding="utf-8")

    uses_rules = visualization.get("uses_rules") or []
    selected_rules = []
    for rule_id in uses_rules:
        rule = selection_rule_map.get(rule_id)
        if rule:
            selected_rules.append(rule)

    replacements = {
        "{{VISUALIZATION_JSON}}": json.dumps(visualization, ensure_ascii=False, indent=2),
        "{{HEADERS_JSON}}": json.dumps(headers, ensure_ascii=False, indent=2),
        "{{VIZ_ID}}": visualization.get("id", "viz"),
        "{{VIZ_TYPE}}": visualization.get("type", ""),
        "{{MAPPING_JSON}}": json.dumps(visualization.get("mapping", {}), ensure_ascii=False, indent=2),
        "{{SELECTION_RULES_JSON}}": json.dumps(selected_rules, ensure_ascii=False, indent=2),
        "{{FINAL_HEADERS_JSON}}": json.dumps(final_headers or [], ensure_ascii=False, indent=2),
        "{{STAT_ANNOTATIONS_JSON}}": json.dumps(visualization.get("stat_annotations", {}), ensure_ascii=False, indent=2),
    }

    prompt = template
    for placeholder, value in replacements.items():
        prompt = prompt.replace(placeholder, value)
    return prompt


def extract_python_code(text: str) -> str:
    fence = "```"
    if fence not in text:
        return text
    in_block = False
    code_lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(fence):
            if not in_block:
                in_block = True
                continue
            break
        if in_block:
            code_lines.append(line)
    return "\n".join(code_lines) if code_lines else text


def _format_code_context(code: str, line_no: Optional[int], context: int = 2) -> str:
    if not code.strip():
        return ""
    lines = code.splitlines()
    if line_no is None:
        start = max(len(lines) - (context * 2 + 1), 0)
        end = len(lines)
    else:
        start = max(line_no - context - 1, 0)
        end = min(line_no + context, len(lines))
    formatted: List[str] = []
    for idx in range(start, end):
        marker = ">>" if line_no is not None and (idx + 1) == line_no else "  "
        formatted.append(f"{marker} {idx + 1:04d}: {lines[idx]}")
    return "\n".join(formatted)


def _summarize_error(code: str, error: Exception | str) -> Tuple[str, Optional[int], Optional[str], str]:
    if isinstance(error, str):
        summary = error
        line_no = None
        line_text = None
    else:
        summary = f"{error.__class__.__name__}: {error}"
        line_no = None
        line_text = None

        if isinstance(error, SyntaxError):
            line_no = getattr(error, "lineno", None)
            line_text = getattr(error, "text", None)
        else:
            tb = traceback.TracebackException.from_exception(error)
            for frame in reversed(list(tb.stack)):
                filename = frame.filename or ""
                if filename in {"<string>", "<module>"}:
                    line_no = frame.lineno
                    line_text = frame.line
                    break

    code_lines = code.splitlines()
    if line_no is not None and (line_text is None or not line_text.strip()):
        if 1 <= line_no <= len(code_lines):
            line_text = code_lines[line_no - 1]

    snippet = _format_code_context(code, line_no)
    return summary, line_no, line_text, snippet


def _build_retry_prompt(base_prompt: str, error_summary: str, code_snippet: str) -> str:
    sections = [
        base_prompt.rstrip(),
        "The previous response produced Python code that failed.",
        f"Python error: {error_summary}",
    ]
    if code_snippet:
        sections.append("Failed code context:")
        sections.append("```python")
        sections.append(code_snippet)
        sections.append("```")
    sections.append("Please correct the code and return only the fixed Python implementation.")
    return "\n\n".join(sections)


def sanitize_identifier(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in value)
    if sanitized and sanitized[0].isdigit():
        sanitized = f"_{sanitized}"
    return sanitized or "viz"


def run_plot_agent(
    csv_path: Path | str,
    visualizations_path: Path | str,
    env_path: Path | str,
    *,
    template_path: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    viz_id: Optional[str] = None,
    final_headers_path: Optional[Path | str] = None,
    final_data_path: Optional[Path | str] = None,
    emit_stdout: bool = True,
) -> PlotAgentResult:
    csv_path = Path(csv_path).expanduser().resolve()
    visualizations_path = Path(visualizations_path).expanduser().resolve()
    env_path = Path(env_path).expanduser().resolve()
    template_path = (
        Path(template_path).expanduser().resolve()
        if template_path
        else SCRIPT_DIR / "templates" / "tmp3.txt"
    )
    output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else PROJECT_ROOT / "plot_outputs"
    )
    final_headers_path = (
        Path(final_headers_path).expanduser().resolve()
        if final_headers_path
        else None
    )

    headers = gather_headers(csv_path)
    visualizations, selection_rules = read_visualizations(visualizations_path)

    selection_rule_map: Dict[str, Dict[str, object]] = {}
    for rule in selection_rules:
        rule_id = rule.get("id")
        if isinstance(rule_id, str):
            selection_rule_map[rule_id] = rule

    if viz_id:
        filtered = [viz for viz in visualizations if viz.get("id") == viz_id]
        if not filtered:
            raise ValueError(f"Visualization id '{viz_id}' not found in {visualizations_path}")
        visualizations = filtered

    if not visualizations:
        raise ValueError("No visualizations available to process.")

    output_dir.mkdir(parents=True, exist_ok=True)

    env = load_env(env_path)
    payload_args = Namespace(
        model=None,
        max_tokens=None,
        temperature=None,
        extra_json=None,
        system=None,
    )

    final_headers: List[str] | None = None
    if final_headers_path and final_headers_path.is_file():
        try:
            final_headers = gather_headers(final_headers_path)
        except Exception:
            final_headers = None

    final_data_df: Optional[pd.DataFrame] = None
    if final_data_path:
        data_path = Path(final_data_path).expanduser().resolve()
        if data_path.is_file():
            try:
                final_data_df = pd.read_csv(data_path, encoding="utf-8-sig")
            except Exception as exc:
                raise RuntimeError(f"Failed to load final data from {data_path}: {exc}") from exc

    try:
        original_data_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as exc:
        raise RuntimeError(f"Failed to load source data from {csv_path}: {exc}") from exc

    artifacts: List[PlotArtifact] = []
    max_attempts = 3

    def _format_code_context(code: str, line_no: Optional[int], context: int = 2) -> str:
        if not code.strip():
            return ""
        lines = code.splitlines()
        if line_no is None:
            start_idx = max(len(lines) - (context * 2 + 1), 0)
            end_idx = len(lines)
        else:
            start_idx = max(line_no - context - 1, 0)
            end_idx = min(line_no + context, len(lines))
        formatted: List[str] = []
        for idx in range(start_idx, end_idx):
            marker = ">>" if line_no is not None and (idx + 1) == line_no else "  "
            formatted.append(f"{marker} {idx + 1:04d}: {lines[idx]}")
        return "\n".join(formatted)

    def _summarize_error(code: str, error: Exception | str) -> Tuple[str, Optional[int], Optional[str], str]:
        if isinstance(error, str):
            summary = error
            line_no = None
            line_text = None
        else:
            summary = f"{error.__class__.__name__}: {error}"
            line_no = None
            line_text = None
            if isinstance(error, SyntaxError):
                line_no = getattr(error, "lineno", None)
                line_text = getattr(error, "text", None)
            else:
                tb = traceback.TracebackException.from_exception(error)
                for frame in reversed(list(tb.stack)):
                    filename = frame.filename or ""
                    if filename in {"<string>", "<module>"} or filename.endswith("_plot.py"):
                        line_no = frame.lineno
                        line_text = frame.line
                        break

        code_lines = code.splitlines()
        if line_no is not None and (line_text is None or not line_text.strip()):
            if 1 <= line_no <= len(code_lines):
                line_text = code_lines[line_no - 1]

        snippet = _format_code_context(code, line_no)
        return summary, line_no, line_text, snippet

    def _build_retry_prompt(base_prompt: str, error_summary: str, code_snippet: str) -> str:
        sections = [
            base_prompt.rstrip(),
            "The previous response produced Python code that failed.",
            f"Python error: {error_summary}",
        ]
        if code_snippet:
            sections.append("Failed code context:")
            sections.append("```python")
            sections.append(code_snippet)
            sections.append("```")
        sections.append("Please correct the code and return only runnable Python that defines the plotting helper.")
        return "\n\n".join(sections)


    for index, viz in enumerate(visualizations, start=1):
        if not isinstance(viz, dict):
            raise ValueError(f"Visualization #{index} is not a JSON object.")
        for key in ("id", "type", "mapping"):
            if key not in viz:
                raise ValueError(f"Visualization '{viz.get('id', index)}' is missing required key '{key}'.")
        if not isinstance(viz["mapping"], dict):
            raise ValueError(f"Visualization '{viz.get('id', index)}' has invalid 'mapping' value.")
    return visualizations, selection_rules


def build_prompt(
    template_path: Path,
    headers: List[str],
    visualization: Dict[str, object],
    selection_rule_map: Dict[str, Dict[str, object]],
    final_headers: List[str] | None,
) -> str:
    template = template_path.read_text(encoding="utf-8")

    uses_rules = visualization.get("uses_rules") or []
    selected_rules = []
    for rule_id in uses_rules:
        rule = selection_rule_map.get(rule_id)
        if rule:
            selected_rules.append(rule)

    replacements = {
        "{{VISUALIZATION_JSON}}": json.dumps(visualization, ensure_ascii=False, indent=2),
        "{{HEADERS_JSON}}": json.dumps(headers, ensure_ascii=False, indent=2),
        "{{VIZ_ID}}": visualization.get("id", "viz"),
        "{{VIZ_TYPE}}": visualization.get("type", ""),
        "{{MAPPING_JSON}}": json.dumps(visualization.get("mapping", {}), ensure_ascii=False, indent=2),
        "{{SELECTION_RULES_JSON}}": json.dumps(selected_rules, ensure_ascii=False, indent=2),
        "{{FINAL_HEADERS_JSON}}": json.dumps(final_headers or [], ensure_ascii=False, indent=2),
        "{{STAT_ANNOTATIONS_JSON}}": json.dumps(visualization.get("stat_annotations", {}), ensure_ascii=False, indent=2),
    }

    prompt = template
    for placeholder, value in replacements.items():
        prompt = prompt.replace(placeholder, value)
    return prompt


def extract_python_code(text: str) -> str:
    fence = "```"
    if fence not in text:
        return text
    in_block = False
    code_lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(fence):
            if not in_block:
                in_block = True
                continue
            break
        if in_block:
            code_lines.append(line)
    return "\n".join(code_lines) if code_lines else text


def sanitize_identifier(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in value)
    if sanitized and sanitized[0].isdigit():
        sanitized = f"_{sanitized}"
    return sanitized or "viz"


def run_plot_agent(
    csv_path: Path | str,
    visualizations_path: Path | str,
    env_path: Path | str,
    *,
    template_path: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    viz_id: Optional[str] = None,
    final_headers_path: Optional[Path | str] = None,
    final_data_path: Optional[Path | str] = None,
    emit_stdout: bool = True,
) -> PlotAgentResult:
    csv_path = Path(csv_path).expanduser().resolve()
    visualizations_path = Path(visualizations_path).expanduser().resolve()
    env_path = Path(env_path).expanduser().resolve()
    template_path = (
        Path(template_path).expanduser().resolve()
        if template_path
        else SCRIPT_DIR / "templates" / "tmp3.txt"
    )
    output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else PROJECT_ROOT / "plot_outputs"
    )
    final_headers_path = (
        Path(final_headers_path).expanduser().resolve()
        if final_headers_path
        else None
    )

    headers = gather_headers(csv_path)
    visualizations, selection_rules = read_visualizations(visualizations_path)

    selection_rule_map: Dict[str, Dict[str, object]] = {}
    for rule in selection_rules:
        rule_id = rule.get("id")
        if isinstance(rule_id, str):
            selection_rule_map[rule_id] = rule

    if viz_id:
        filtered = [viz for viz in visualizations if viz.get("id") == viz_id]
        if not filtered:
            raise ValueError(f"Visualization id '{viz_id}' not found in {visualizations_path}")
        visualizations = filtered

    if not visualizations:
        raise ValueError("No visualizations available to process.")

    output_dir.mkdir(parents=True, exist_ok=True)

    env = load_env(env_path)
    payload_args = Namespace(
        model=None,
        max_tokens=None,
        temperature=None,
        extra_json=None,
        system=None,
    )

    final_headers: List[str] | None = None
    if final_headers_path and final_headers_path.is_file():
        try:
            final_headers = gather_headers(final_headers_path)
        except Exception:
            final_headers = None

    final_data_df: Optional[pd.DataFrame] = None
    if final_data_path:
        data_path = Path(final_data_path).expanduser().resolve()
        if data_path.is_file():
            try:
                final_data_df = pd.read_csv(data_path, encoding="utf-8-sig")
            except Exception as exc:
                raise RuntimeError(f"Failed to load final data from {data_path}: {exc}") from exc

    try:
        original_data_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as exc:
        raise RuntimeError(f"Failed to load source data from {csv_path}: {exc}") from exc

    artifacts: List[PlotArtifact] = []
    max_attempts = 3

    for index, viz in enumerate(visualizations, start=1):
        viz_identifier = viz.get("id", f"viz_{index}")
        base_prompt = build_prompt(template_path, headers, viz, selection_rule_map, final_headers)
        current_prompt = base_prompt
        final_prompt = base_prompt
        final_reply: Optional[str] = None
        final_code: Optional[str] = None
        final_image_path: Optional[Path] = None
        output_path = output_dir / f"{viz_identifier}_plot.py"

        for attempt in range(1, max_attempts + 1):
            payload = build_payload(env, payload_args, current_prompt)

            try:
                reply = invoke_llm(env, payload)
            except Exception as exc:
                raise RuntimeError(f"LLM request failed for {viz_identifier}: {exc}") from exc

            if emit_stdout:
                if index > 1 or attempt > 1:
                    print("\n" + "=" * 80 + "\n", end="")
                print(reply)
                print(f"Completed prompt for {viz_identifier} (attempt {attempt})", file=sys.stderr)

            code = extract_python_code(reply)
            if not code.strip():
                error_message = f"No Python code returned for visualization {viz_identifier}."
                if attempt == max_attempts:
                    raise ValueError(error_message)
                error_summary, line_no, line_text, snippet = _summarize_error(code, error_message)
                print(
                    f"[plot_agent] attempt {attempt} failed for {viz_identifier}: {error_summary}",
                    file=sys.stderr,
                )
                if line_no and line_text:
                    print(
                        f"[plot_agent] failing line {line_no}: {line_text.strip()}",
                        file=sys.stderr,
                    )
                print(
                    f"[plot_agent] retrying {viz_identifier} (attempt {attempt + 1}/{max_attempts})",
                    file=sys.stderr,
                )
                current_prompt = _build_retry_prompt(base_prompt, error_summary, snippet)
                continue

            namespace: Dict[str, object] = {"pd": pd, "plt": plt, "sns": sns}
            try:
                exec(code, namespace)
                safe_viz_id = sanitize_identifier(viz_identifier)
                func_name = f"plot_{safe_viz_id}"
                func_obj = namespace.get(func_name)
                if not callable(func_obj):
                    callables = [
                        obj
                        for obj in namespace.values()
                        if callable(obj) and getattr(obj, "__name__", "").startswith("plot_")
                    ]
                    if len(callables) == 1:
                        func_obj = callables[0]
                    else:
                        raise ValueError(f"Could not locate plotting function for {viz_identifier}.")

                datasets: List[tuple[str, pd.DataFrame]] = []
                if final_data_df is not None:
                    datasets.append(("final", final_data_df))
                datasets.append(("original", original_data_df))

                figure_config = viz.get("figure") or {}

                def apply_figure_config(fig_obj: object) -> object:
                    if not hasattr(fig_obj, "set_size_inches"):
                        return fig_obj

                    width_in = figure_config.get("width_in")
                    height_in = figure_config.get("height_in")
                    if width_in and height_in:
                        try:
                            fig_obj.set_size_inches(float(width_in), float(height_in), forward=True)
                        except (TypeError, ValueError):
                            pass

                    dpi_value = figure_config.get("dpi")
                    if dpi_value:
                        try:
                            dpi_float = float(dpi_value)
                            if not 100 <= dpi_float <= 300:
                                dpi_float = 200.0
                        except (TypeError, ValueError):
                            dpi_float = 200.0
                        fig_obj.set_dpi(dpi_float)

                    tight_layout_flag = bool(figure_config.get("tight_layout"))
                    constrained_layout_flag = bool(figure_config.get("constrained_layout"))

                    if constrained_layout_flag:
                        try:
                            fig_obj.set_constrained_layout(True)
                        except Exception:
                            pass
                    if tight_layout_flag and not constrained_layout_flag:
                        try:
                            fig_obj.tight_layout()
                        except Exception:
                            pass

                    return fig_obj

                last_exc: Optional[Exception] = None
                fig = None
                for label, df_candidate in datasets:
                    try:
                        fig_candidate = func_obj(df_candidate.copy())
                        if fig_candidate is None and hasattr(plt, "gcf"):
                            fig_candidate = plt.gcf()
                        fig_candidate = apply_figure_config(fig_candidate)
                        fig = fig_candidate
                        break
                    except Exception as inner_exc:
                        last_exc = inner_exc
                        continue

                if fig is None:
                    last_details = ""
                    if last_exc is not None:
                        last_details = f"{last_exc.__class__.__name__}: {last_exc}"
                    raise RuntimeError(
                        f"Generated plot function failed for {viz_identifier} with available datasets. "
                        f"Last error: {last_details}"
                    ) from last_exc

                image_path = output_dir / f"{viz_identifier}_plot.png"
                if hasattr(fig, "savefig"):
                    try:
                        dpi_value = figure_config.get("dpi")
                        if dpi_value:
                            try:
                                dpi_float = float(dpi_value)
                                if not 100 <= dpi_float <= 300:
                                    dpi_float = 200.0
                            except (TypeError, ValueError):
                                dpi_float = 200.0
                        else:
                            dpi_float = 200.0
                        fig.savefig(image_path, dpi=dpi_float, bbox_inches="tight")
                    finally:
                        plt.close(fig)
                else:
                    plt.close(fig)
                    raise ValueError(f"Plot function for {viz_identifier} did not return a Matplotlib figure.")

            except Exception as exc:
                plt.close("all")
                error_summary, line_no, line_text, snippet = _summarize_error(code, exc)
                if attempt == max_attempts:
                    message = error_summary
                    if line_no and line_text:
                        message = f"{message} (line {line_no}: {line_text.strip()})"
                    raise RuntimeError(
                        f"Generated plot helper failed for {viz_identifier}: {message}"
                    ) from exc
                current_prompt = _build_retry_prompt(base_prompt, error_summary, snippet)
                print(
                    f"[plot_agent] attempt {attempt} failed for {viz_identifier}: {error_summary}",
                    file=sys.stderr,
                )
                if line_no and line_text:
                    print(
                        f"[plot_agent] failing line {line_no}: {line_text.strip()}",
                        file=sys.stderr,
                    )
                print(
                    f"[plot_agent] retrying {viz_identifier} (attempt {attempt + 1}/{max_attempts})",
                    file=sys.stderr,
                )
                continue

            final_prompt = current_prompt
            final_reply = reply
            final_code = code
            final_image_path = image_path
            break

        if final_code is None or final_reply is None:
            raise RuntimeError(f"Failed to generate plotting helper for {viz_identifier} after {max_attempts} attempts.")

        output_path.write_text(final_code.strip() + "\n", encoding="utf-8")

        artifacts.append(
            PlotArtifact(
                viz_id=viz_identifier,
                prompt=final_prompt,
                reply=final_reply,
                output_path=output_path,
                image_path=final_image_path,
            )
        )

    if emit_stdout:
        print(f"Plotting helpers written to {output_dir}")

    return PlotAgentResult(output_dir=output_dir, artifacts=artifacts)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Matplotlib plotting helpers based on visualization specifications.",
    )
    parser.add_argument("--csv", help="Path to the CSV file supplying headers (defaults to first CSV in CWD).")
    parser.add_argument(
        "--visualizations",
        help=(
            "Path to the visualization JSON (defaults to caption_output.json in the project root). "
            "The JSON must contain a 'visualizations' array."
        ),
    )
    parser.add_argument(
        "--viz-id",
        help="Optional visualization id to target. If omitted, all visualizations are processed sequentially.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to store generated plotting snippets (default: project-root/plot_outputs).",
    )
    parser.add_argument("--env", help="Optional path to the .env file (default: project-root/.env).")
    parser.add_argument(
        "--template",
        help="Optional prompt template path (default: agents/templates/tmp3.txt).",
    )
    parser.add_argument(
        "--final-headers",
        help="Optional CSV file to read final headers from (default: rule_outputs/rules_final_output.csv if present).",
    )
    parser.add_argument(
        "--final-data",
        help="Optional CSV file containing the transformed dataset to render plots (default: same as --final-headers if readable).",
    )
    return parser


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()

    working_dir = Path.cwd()
    csv_path = Path(args.csv).expanduser() if args.csv else find_first_csv(working_dir)
    default_visualizations = PROJECT_ROOT / "caption_output.json"
    viz_path = Path(args.visualizations).expanduser() if args.visualizations else default_visualizations
    template_path = Path(args.template).expanduser() if args.template else SCRIPT_DIR / "templates" / "tmp3.txt"
    env_path = Path(args.env).expanduser() if args.env else PROJECT_ROOT / ".env"
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else PROJECT_ROOT / "plot_outputs"
    if args.final_headers:
        final_headers_path = Path(args.final_headers).expanduser()
    else:
        default_rule_headers = PROJECT_ROOT / "rule_outputs" / "rules_final_output.csv"
        fallback_headers = output_dir / "rules_final_output.csv"
        final_headers_path = default_rule_headers if default_rule_headers.is_file() else fallback_headers

    if args.final_data:
        final_data_path = Path(args.final_data).expanduser()
    else:
        final_data_path = final_headers_path if final_headers_path and final_headers_path.is_file() else None

    try:
        run_plot_agent(
            csv_path=csv_path,
            visualizations_path=viz_path,
            env_path=env_path,
            template_path=template_path,
            output_dir=output_dir,
            viz_id=args.viz_id,
            final_headers_path=final_headers_path,
            final_data_path=final_data_path,
            emit_stdout=True,
        )
    except Exception as exc:
        print(f"Error running plot agent: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
