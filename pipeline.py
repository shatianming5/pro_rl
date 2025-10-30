"""Orchestrates the caption -> selection -> plot agent pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
import re
import traceback
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import copy
import shutil

from agents.caption_agent import CaptionAgentResult, find_first_csv as find_csv_default, run_caption_agent
from agents.plot_agent import PlotAgentResult, run_plot_agent
from agents.selection_agent import SelectionAgentResult, run_selection_agent
from call_llm import load_env as load_env_file

PROJECT_ROOT = Path(__file__).resolve().parent
AGENTS_DIR = PROJECT_ROOT / "agents"
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"

_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


def _timestamp() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _slugify_component(value: Optional[str]) -> str:
    if not value:
        return ""
    slug = _SLUG_PATTERN.sub("_", value.strip())
    return slug.strip("._-")


def _derive_run_label(input_dir: Path, csv_path: Path) -> Optional[str]:
    for candidate in (input_dir.name, csv_path.stem):
        slug = _slugify_component(candidate)
        if slug:
            return slug
    return None


def _path(obj: Path) -> str:
    return str(obj.resolve())


def _serialize_caption_result(result: CaptionAgentResult) -> Dict[str, Any]:
    return {
        "output_path": _path(result.output_path),
        "prompt": result.prompt,
        "reply": result.reply,
    }


def _serialize_selection_result(result: SelectionAgentResult) -> Dict[str, Any]:
    return {
        "output_dir": _path(result.output_dir),
        "final_output_path": _path(result.final_output_path),
        "generated_pipeline_path": _path(result.generated_pipeline_path),
        "artifacts": [
            {
                "rule_id": artifact.rule_id,
                "prompt": artifact.prompt,
                "reply": artifact.reply,
                "output_path": _path(artifact.output_path),
            }
            for artifact in result.artifacts
        ],
    }


def _serialize_plot_result(result: PlotAgentResult) -> Dict[str, Any]:
    return {
        "output_dir": _path(result.output_dir),
        "artifacts": [
            {
                "viz_id": artifact.viz_id,
                "prompt": artifact.prompt,
                "reply": artifact.reply,
                "output_path": _path(artifact.output_path),
                "image_path": _path(artifact.image_path) if artifact.image_path else None,
            }
            for artifact in result.artifacts
        ],
    }


def _score_single_run(result: PipelineResult, verbose: bool = False) -> None:
    try:
        from review_loop import _score_current_round  # type: ignore[attr-defined]
    except Exception:
        return

    try:
        _score_current_round(
            dataset_result=result,
            env_path=result.env_path,
            vision_model=None,
            round_index=0,
            verbose=verbose,
        )
    except Exception as exc:
        if verbose:
            print(f"[pipeline] scoring step failed: {exc}")


@dataclass
class PipelineResult:
    run_dir: Path
    csv_path: Path
    caption_path: Path
    caption_txt_path: Path
    caption_template: Optional[Path]
    env_path: Path
    rules_path: Path
    visualizations_path: Path
    selection_template: Optional[Path]
    selection_output_dir: Path
    selection_output_path: Path
    selection_pipeline_path: Path
    plot_template: Optional[Path]
    plot_output_dir: Path
    plot_helper_paths: List[Path]
    plot_image_paths: List[Optional[Path]]
    final_headers_path: Path
    viz_id: Optional[str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full caption -> selection -> plot pipeline.")
    parser.add_argument(
        "input_dir",
        nargs="?",
        help="Directory containing the CSV and caption.txt inputs (default: current working directory).",
    )
    parser.add_argument(
        "--csv",
        help="Path to the input CSV file. Defaults to the first CSV found in the input directory.",
    )
    parser.add_argument(
        "--caption",
        help="Path to the caption text file. Defaults to caption.txt inside the input directory.",
    )
    parser.add_argument("--env", help="Path to the .env configuration file (default: project-root/.env).")
    parser.add_argument("--run-dir", help="Directory to write pipeline outputs (default: logs/review_batch_<UTC timestamp>).")
    parser.add_argument("--rules", help="Optional path to selection rules JSON. Defaults to the caption agent output.")
    parser.add_argument("--visualizations", help="Optional visualization JSON. Defaults to the caption agent output.")
    parser.add_argument("--viz-id", help="Optional visualization identifier to restrict plotting to a single spec.")
    parser.add_argument("--final-headers", help="Optional CSV file providing final headers for the plot agent.")
    parser.add_argument("--caption-template", help="Optional template override for the caption agent.")
    parser.add_argument("--selection-template", help="Optional template override for the selection agent.")
    parser.add_argument("--plot-template", help="Optional template override for the plot agent.")
    parser.add_argument("--verbose", action="store_true", help="Print LLM replies during pipeline execution.")
    parser.add_argument("--review-loop", action="store_true", help="Run iterative reviewer loop after pipeline finishes.")
    parser.add_argument("--review-rounds", type=int, help="Maximum number of reviewer iterations to execute.")
    parser.add_argument("--review-start", default="L0-root", help="Node id to begin the review loop from (default: L0-root).")
    parser.add_argument("--pct-state", default="pct_tree/state.json", help="Path to the PCT tree state file.")
    parser.add_argument(
        "--batch",
        nargs="+",
        help="Process multiple input directories before invoking the reviewer loop.",
    )
    return parser


def _resolve_run_directory(args: argparse.Namespace, env_path: Path, label: Optional[str]) -> Path:
    if args.run_dir:
        return Path(args.run_dir).expanduser().resolve()

    run_env: Dict[str, str] = {}
    try:
        run_env = load_env_file(env_path)
    except FileNotFoundError:
        run_env = {}

    run_dir_root = Path(run_env.get("RUN_DIR_ROOT", str(DEFAULT_LOG_DIR))).expanduser()
    run_dir_root.mkdir(parents=True, exist_ok=True)

    auto_flag = run_env.get("AUTO_RUN_DIR", "true").strip().lower()
    auto_run_dir = auto_flag not in {"false", "0", "no"}
    prefix_raw = run_env.get("RUN_PREFIX", "review_batch")
    prefix = _slugify_component(prefix_raw) or "review_batch"
    label_slug = _slugify_component(label)

    if auto_run_dir:
        parts = [prefix]
        if label_slug and label_slug != prefix:
            parts.append(label_slug)
        parts.append(_timestamp())
        run_name = "_".join(parts)
        return (run_dir_root / run_name).resolve()
    return run_dir_root.resolve()


def _create_batch_root(env_path: Path) -> Path:
    run_env: Dict[str, str] = {}
    try:
        run_env = load_env_file(env_path)
    except FileNotFoundError:
        run_env = {}

    run_dir_root = Path(run_env.get("RUN_DIR_ROOT", str(DEFAULT_LOG_DIR))).expanduser()
    run_dir_root.mkdir(parents=True, exist_ok=True)

    prefix_raw = run_env.get("RUN_PREFIX", "review_batch")
    prefix = _slugify_component(prefix_raw) or "review_batch"
    batch_root = run_dir_root / f"{prefix}_batch_{_timestamp()}"
    batch_root.mkdir(parents=True, exist_ok=True)
    return batch_root


def _relocate_path(path: Optional[Path], old_root: Path, new_root: Path) -> Optional[Path]:
    if path is None:
        return None
    try:
        relative = path.relative_to(old_root)
    except ValueError:
        return path
    return (new_root / relative).resolve()


def run_pipeline(args: argparse.Namespace) -> PipelineResult:
    env_path = Path(args.env).expanduser() if args.env else PROJECT_ROOT / ".env"

    # Resolve common paths before determining output directory
    input_dir = Path(args.input_dir).expanduser().resolve() if args.input_dir else Path.cwd()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    csv_path = Path(args.csv).expanduser() if args.csv else find_csv_default(input_dir)
    caption_txt_path = Path(args.caption).expanduser() if args.caption else input_dir / "caption.txt"
    if not caption_txt_path.is_file():
        raise FileNotFoundError(f"Caption file not found: {caption_txt_path}. Provide --caption if named differently.")

    run_label = _derive_run_label(input_dir, csv_path)

    run_dir = _resolve_run_directory(args, env_path, run_label)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rule_outputs").mkdir(parents=True, exist_ok=True)
    (run_dir / "plot_outputs").mkdir(parents=True, exist_ok=True)

    process_log_path = run_dir / "process_log.json"
    process_log: Dict[str, Any] = {
        "run_dir": _path(run_dir),
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "steps": [],
    }
    if run_label:
        process_log["run_label"] = run_label
    process_log["input_dir"] = _path(input_dir)

    def record_step(step: Dict[str, Any]) -> None:
        process_log["steps"].append(step)
        process_log_path.write_text(json.dumps(process_log, ensure_ascii=False, indent=2), encoding="utf-8")

    emit_stdout = args.verbose

    caption_template = (
        Path(args.caption_template).expanduser()
        if args.caption_template
        else AGENTS_DIR / "templates" / "tmp.txt"
    )
    selection_template = (
        Path(args.selection_template).expanduser()
        if args.selection_template
        else AGENTS_DIR / "templates" / "tmp2.txt"
    )
    plot_template = (
        Path(args.plot_template).expanduser()
        if args.plot_template
        else AGENTS_DIR / "templates" / "tmp3.txt"
    )

    # Step 1: Caption agent
    caption_output_path = run_dir / "caption_output.json"

    try:
        caption_result = run_caption_agent(
            csv_path=csv_path,
            caption_path=caption_txt_path,
            env_path=env_path,
            template_path=caption_template,
            output_path=caption_output_path,
        )
        if not emit_stdout:
            print(f"[caption] wrote {_path(caption_result.output_path)}")
        record_step(
            {
                "name": "caption_agent",
                "status": "success",
                "inputs": {
                    "input_dir": _path(input_dir),
                    "csv": _path(csv_path),
                    "caption": _path(caption_txt_path),
                    "template": _path(caption_template),
                },
                "outputs": _serialize_caption_result(caption_result),
            }
        )
    except Exception as exc:
        record_step(
            {
                "name": "caption_agent",
                "status": "failed",
                "error": str(exc),
            }
        )
        raise

    # Determine selection rules / visualization sources
    rules_path = Path(args.rules).expanduser() if args.rules else caption_output_path
    visualizations_path = Path(args.visualizations).expanduser() if args.visualizations else caption_output_path

    # Step 2: Selection agent
    selection_output_dir = run_dir / "rule_outputs"
    selection_pipeline_path = run_dir / "generated_rule_pipeline.py"

    try:
        selection_result = run_selection_agent(
            csv_path=csv_path,
            rules_path=rules_path,
            env_path=env_path,
            template_path=selection_template,
            output_dir=selection_output_dir,
            pipeline_script_path=selection_pipeline_path,
            emit_stdout=emit_stdout,
        )
        if not emit_stdout:
            print(f"[selection] wrote {_path(selection_result.final_output_path)}")
        record_step(
            {
                "name": "selection_agent",
                "status": "success",
                "inputs": {
                    "csv": _path(csv_path),
                    "rules": _path(rules_path),
                    "template": _path(selection_template),
                },
                "outputs": _serialize_selection_result(selection_result),
            }
        )
    except Exception as exc:
        record_step(
            {
                "name": "selection_agent",
                "status": "failed",
                "error": str(exc),
            }
        )
        raise

    # Step 3: Plot agent
    final_headers_path = (
        Path(args.final_headers).expanduser()
        if args.final_headers
        else selection_result.final_output_path
    )
    plot_output_dir = run_dir / "plot_outputs"

    try:
        plot_result = run_plot_agent(
            csv_path=csv_path,
            visualizations_path=visualizations_path,
            env_path=env_path,
            template_path=plot_template,
            output_dir=plot_output_dir,
            viz_id=args.viz_id,
            final_headers_path=final_headers_path,
            final_data_path=selection_result.final_output_path,
            emit_stdout=emit_stdout,
        )
        if not emit_stdout:
            written = [_path(artifact.output_path) for artifact in plot_result.artifacts]
            print(f"[plot] wrote {len(written)} artifact(s)")
        record_step(
            {
                "name": "plot_agent",
                "status": "success",
                "inputs": {
                    "csv": _path(csv_path),
                    "visualizations": _path(visualizations_path),
                    "template": _path(plot_template),
                    "final_headers": _path(final_headers_path),
                    "viz_id": args.viz_id,
                },
                "outputs": _serialize_plot_result(plot_result),
            }
        )
    except Exception as exc:
        record_step(
            {
                "name": "plot_agent",
                "status": "failed",
                "error": str(exc),
            }
        )
        raise

    return PipelineResult(
        run_dir=run_dir,
        csv_path=csv_path,
        caption_path=caption_output_path,
        caption_txt_path=caption_txt_path,
        caption_template=caption_template,
        env_path=env_path,
        rules_path=rules_path,
        visualizations_path=visualizations_path,
        selection_template=selection_template,
        selection_output_dir=selection_output_dir,
        selection_output_path=selection_result.final_output_path,
        selection_pipeline_path=selection_pipeline_path,
        plot_template=plot_template,
        plot_output_dir=plot_output_dir,
        plot_helper_paths=[Path(artifact.output_path) for artifact in plot_result.artifacts],
        plot_image_paths=[Path(artifact.image_path) if artifact.image_path else None for artifact in plot_result.artifacts],
        final_headers_path=final_headers_path,
        viz_id=args.viz_id,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_dirs: List[Optional[str]] = []
    if getattr(args, "batch", None):
        input_dirs.extend(args.batch)
    if getattr(args, "input_dir", None):
        input_dirs.append(args.input_dir)
    if not input_dirs:
        input_dirs.append(None)

    results: List[PipelineResult] = []
    for directory in input_dirs:
        args_local = copy.deepcopy(args)
        setattr(args_local, "batch", None)
        setattr(args_local, "input_dir", directory)
        try:
            result = run_pipeline(args_local)
        except Exception as exc:
            print("Pipeline failed:")
            traceback.print_exception(type(exc), exc, exc.__traceback__)
            sys.exit(1)
        print(f"Pipeline completed. Outputs available at {result.run_dir}")
        results.append(result)
        _score_single_run(result, verbose=args.verbose)

    if len(results) > 1 and args.review_loop:
        env_path = Path(args.env).expanduser() if args.env else PROJECT_ROOT / ".env"
        batch_root = _create_batch_root(env_path)
        for index, result in enumerate(results, start=1):
            old_run_dir = result.run_dir.resolve()
            new_run_dir = (batch_root / old_run_dir.name).resolve()
            if new_run_dir.exists():
                new_run_dir = batch_root / f"{old_run_dir.name}_{index:02d}"
            shutil.move(str(old_run_dir), str(new_run_dir))

            result.run_dir = new_run_dir

            relocated_caption = _relocate_path(result.caption_path, old_run_dir, new_run_dir)
            if relocated_caption is not None:
                result.caption_path = relocated_caption

            relocated_rules = _relocate_path(result.rules_path, old_run_dir, new_run_dir)
            if relocated_rules is not None:
                result.rules_path = relocated_rules

            relocated_visualizations = _relocate_path(result.visualizations_path, old_run_dir, new_run_dir)
            if relocated_visualizations is not None:
                result.visualizations_path = relocated_visualizations

            relocated_sel_dir = _relocate_path(result.selection_output_dir, old_run_dir, new_run_dir)
            if relocated_sel_dir is not None:
                result.selection_output_dir = relocated_sel_dir

            relocated_sel_path = _relocate_path(result.selection_output_path, old_run_dir, new_run_dir)
            if relocated_sel_path is not None:
                result.selection_output_path = relocated_sel_path

            relocated_pipeline_path = _relocate_path(result.selection_pipeline_path, old_run_dir, new_run_dir)
            if relocated_pipeline_path is not None:
                result.selection_pipeline_path = relocated_pipeline_path

            relocated_plot_dir = _relocate_path(result.plot_output_dir, old_run_dir, new_run_dir)
            if relocated_plot_dir is not None:
                result.plot_output_dir = relocated_plot_dir

            result.plot_helper_paths = [
                _relocate_path(path, old_run_dir, new_run_dir) or path for path in result.plot_helper_paths
            ]

            relocated_images: List[Optional[Path]] = []
            for path in result.plot_image_paths:
                if path is None:
                    relocated_images.append(None)
                    continue
                relocated = _relocate_path(path, old_run_dir, new_run_dir)
                relocated_images.append(relocated if relocated is not None else path)
            result.plot_image_paths = relocated_images

            relocated_headers = _relocate_path(result.final_headers_path, old_run_dir, new_run_dir)
            if relocated_headers is not None:
                result.final_headers_path = relocated_headers

    if args.review_loop and results:
        from review_loop import run_review_loop

        run_review_loop(
            pipeline_results=results,
            state_path=Path(args.pct_state).expanduser(),
            start_node=args.review_start,
            max_rounds=args.review_rounds,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
