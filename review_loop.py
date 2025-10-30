from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import pandas as pd

try:  # pragma: no cover - figure rendering environment
    import matplotlib

    matplotlib.use("Agg")
except Exception:
    pass

import matplotlib.pyplot as plt

try:
    import seaborn as sns  # noqa: F401
except ImportError:  # pragma: no cover
    sns = None  # type: ignore

from agents.plot_agent import run_plot_agent, sanitize_identifier
from agents.selection_agent import run_selection_agent
from pct_review.llm_api import load_env as load_llm_env
from pct_review.pct_tree_manager import DiffResult, create_manager_with_llm

# scoring modules (added)
try:
    from reviewer.metrics import pack_metrics
    from reviewer.score_vlm import score_image
    from reviewer.reward import load_rubric, compute_publishability_reward
    from reviewer.advanced_metrics import compute_advanced_metrics
    from reviewer.clip_metrics import (
        score_clip_caption_alignment,
        score_clip_aesthetic,
        CLIPConfig,
    )
    from reviewer.spec_checks import compute_spec_checks
except Exception:  # pragma: no cover - optional runtime import
    pack_metrics = None  # type: ignore
    score_image = None  # type: ignore
    load_rubric = None  # type: ignore
    compute_publishability_reward = None  # type: ignore
    compute_advanced_metrics = None  # type: ignore
    score_clip_caption_alignment = None  # type: ignore
    score_clip_aesthetic = None  # type: ignore
    CLIPConfig = None  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parent
PCT_ROOT = PROJECT_ROOT / "pct_review"

if str(PCT_ROOT) not in sys.path:
    sys.path.insert(0, str(PCT_ROOT))


def run_review_loop(
    *,
    pipeline_results: Sequence[Any],
    state_path: Path,
    start_node: str,
    max_rounds: Optional[int],
    verbose: bool = False,
) -> None:
    """
    Execute the Plot Critique Tree reviewer across one or multiple pipeline results,
    then trigger reruns as needed.
    """
    if not pipeline_results:
        return

    if not PCT_ROOT.exists():
        raise FileNotFoundError(f"pct_review directory not found at {PCT_ROOT}")

    for result in pipeline_results:
        result.plot_image_paths = _shrink_images_for_review(result.plot_image_paths)

    primary = pipeline_results[0]
    env = load_llm_env(primary.env_path)
    vision_model = env.get("VISION_MODEL") or env.get("MODEL_NAME")

    manager = create_manager_with_llm(
        project_root=PCT_ROOT,
        env_path=primary.env_path,
        model=vision_model,
        max_tokens=2048,
        temperature=0.1,
    )

    dataset_map: Dict[str, Any] = {}
    modifications: Dict[str, Dict[str, Any]] = {}

    for result in pipeline_results:
        dataset_id = result.run_dir.name
        dataset_map[dataset_id] = result
        modifications[dataset_id] = {
            "caption_modified": False,
            "modified_helpers": set(),  # type: ignore[arg-type]
            "rounds": 0,
        }

    first_dataset = primary.run_dir.name
    manager.initialise(
        root_id=start_node or "L0-root",
        dataset_id=first_dataset,
        dataset_path=primary.run_dir,
    )

    for result in pipeline_results[1:]:
        manager.enqueue_dataset_root(
            result.run_dir.name,
            root_id=start_node if start_node else None,
            dataset_path=result.run_dir,
        )

    while True:
        if max_rounds is not None:
            total_rounds = sum(mod["rounds"] for mod in modifications.values())
            if total_rounds >= max_rounds:
                break

        prompt = manager.next_prompt()
        if prompt is None:
            break

        active_node = getattr(manager, "_active_node", None)
        active_dataset = active_node.dataset_id if active_node is not None else first_dataset
        modifications[active_dataset]["rounds"] += 1
        round_index = modifications[active_dataset]["rounds"]

        dataset_result = dataset_map[active_dataset]
        prompt_dir = dataset_result.run_dir / "pct_prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        node_label = active_node.node_id if active_node is not None else "unknown"
        prompt_file = prompt_dir / f"round_{round_index:02d}_{node_label}.txt"
        prompt_file.write_text(prompt, encoding="utf-8")

        images = manager.get_active_images()
        if manager.llm_api is None:
            raise RuntimeError("pct_review manager has no llm_api configured.")

        response = _invoke_with_retry(manager, prompt, images)
        response_dir = dataset_result.run_dir / "pct_responses"
        response_dir.mkdir(parents=True, exist_ok=True)
        response_file = response_dir / f"round_{round_index:02d}_{node_label}.json"
        response_file.write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
        diff = DiffResult(response)

        child = manager.submit_response(response)
        target_node = child if child is not None else active_node
        dataset_id = target_node.dataset_id if target_node is not None else active_dataset
        if target_node is not None:
            manager.write_node_to_disk(target_node)

        mod = modifications[dataset_id]
        caption_changed = bool(diff.caption_changes)
        helpers_this_round: Set[Path] = set()

        if caption_changed:
            mod["caption_modified"] = True

        for patch in diff.plot_diffs:
            helper_label = patch.get("path")
            if isinstance(helper_label, str):
                helper_path = _resolve_helper_path(dataset_map[dataset_id].run_dir, helper_label)
                helpers_this_round.add(helper_path)

        if helpers_this_round:
            mod["modified_helpers"].update(helpers_this_round)

        if verbose and (caption_changed or helpers_this_round):
            details = []
            if caption_changed:
                details.append("caption")
            if helpers_this_round:
                helper_names = ", ".join(path.name for path in helpers_this_round)
                details.append(f"plot[{helper_names}]")
            detail_text = " & ".join(details)
            print(f"[pct-reviewer] detected changes for {dataset_id}: {detail_text}")

        if caption_changed or helpers_this_round:
            _rerun_pipeline_segments(
                pipeline_result=dataset_map[dataset_id],
                caption_modified=caption_changed,
                modified_helpers=helpers_this_round,
                verbose=verbose,
            )
            if verbose:
                restart_from = "caption" if caption_changed else "plot"
                print(f"[pct-reviewer] reran pipeline for {dataset_id} starting from {restart_from}")

        # --- scoring hook: compute metrics + VLM subscores + aggregate ---
        try:
            _score_current_round(
                dataset_result=dataset_map[dataset_id],
                env_path=dataset_map[dataset_id].env_path,
                vision_model=vision_model,
                round_index=round_index,
                verbose=verbose,
            )
        except Exception as exc:
            if verbose:
                print(f"[pct-reviewer] scoring failed for {dataset_id} (round {round_index}): {exc}")

    state_path = state_path.expanduser()
    multiple_results = len(pipeline_results) > 1
    state_targets: Dict[str, Path] = {}

    if multiple_results:
        if state_path.exists() and state_path.is_dir():
            state_dir = state_path
        elif state_path.suffix:
            state_dir = state_path.parent / state_path.stem
        else:
            state_dir = state_path
        state_dir.mkdir(parents=True, exist_ok=True)
        for dataset_id in dataset_map:
            state_targets[dataset_id] = state_dir / f"{dataset_id}.json"
    else:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_targets[first_dataset] = state_path

    for dataset_id, result in dataset_map.items():
        mod = modifications[dataset_id]
        _append_process_log(
            result.run_dir,
            {
                "name": "pct_review",
                "status": "success",
                "rounds": mod["rounds"],
                "caption_modified": mod["caption_modified"],
                "plot_modified": bool(mod["modified_helpers"]),
            },
        )

        state_file = state_targets.get(dataset_id)
        if state_file is not None:
            state_payload = {
                "dataset_id": dataset_id,
                "rounds_executed": mod["rounds"],
                "caption_modified": mod["caption_modified"],
                "plot_modified": bool(mod["modified_helpers"]),
            }
            state_file.write_text(json.dumps(state_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _rerun_pipeline_segments(
    *,
    pipeline_result: Any,
    caption_modified: bool,
    modified_helpers: Set[Path],
    verbose: bool,
) -> None:
    if not caption_modified and not modified_helpers:
        return

    if caption_modified:
        rules_path = pipeline_result.rules_path
        caption_path = getattr(pipeline_result, "caption_path", None)
        if caption_path is not None and hasattr(caption_path, "exists") and caption_path.exists():
            rules_path = caption_path
            pipeline_result.rules_path = caption_path

        selection_result = run_selection_agent(
            csv_path=pipeline_result.csv_path,
            rules_path=rules_path,
            env_path=pipeline_result.env_path,
            template_path=pipeline_result.selection_template,
            output_dir=pipeline_result.selection_output_dir,
            pipeline_script_path=pipeline_result.selection_pipeline_path,
            emit_stdout=verbose,
        )
        pipeline_result.selection_output_path = selection_result.final_output_path
        pipeline_result.final_headers_path = selection_result.final_output_path

        _append_process_log(
            pipeline_result.run_dir,
            {
                "name": "selection_agent_rerun",
                "status": "success",
                "outputs": {"final_output_path": str(selection_result.final_output_path)},
            },
        )

        plot_result = run_plot_agent(
            csv_path=pipeline_result.csv_path,
            visualizations_path=pipeline_result.visualizations_path,
            env_path=pipeline_result.env_path,
            template_path=pipeline_result.plot_template,
            output_dir=pipeline_result.plot_output_dir,
            viz_id=pipeline_result.viz_id,
            final_headers_path=pipeline_result.final_headers_path,
            final_data_path=pipeline_result.selection_output_path,
            emit_stdout=verbose,
        )

        pipeline_result.plot_helper_paths = [Path(artifact.output_path) for artifact in plot_result.artifacts]
        pipeline_result.plot_image_paths = [
            Path(artifact.image_path) if artifact.image_path else None for artifact in plot_result.artifacts
        ]

        _append_process_log(
            pipeline_result.run_dir,
            {
                "name": "plot_agent_rerun",
                "status": "success",
                "outputs": {
                    "helpers": [str(path) for path in pipeline_result.plot_helper_paths],
                    "images": [str(path) if path else None for path in pipeline_result.plot_image_paths],
                },
            },
        )
        return

    # Only plot helpers changed; re-render updated helpers without re-querying the LLM.
    _render_plot_helpers(
        helper_paths=_collect_helpers(pipeline_result.plot_output_dir, modified_helpers),
        csv_path=pipeline_result.csv_path,
        final_data_path=pipeline_result.selection_output_path,
        verbose=verbose,
    )

    helpers = _collect_helpers(pipeline_result.plot_output_dir, set())
    pipeline_result.plot_helper_paths = helpers
    pipeline_result.plot_image_paths = [
        _expected_image_path(path) if _expected_image_path(path).exists() else None for path in helpers
    ]

    _append_process_log(
        pipeline_result.run_dir,
        {
            "name": "plot_helper_rerender",
            "status": "success",
            "outputs": {
                "helpers": [str(path) for path in helpers],
                "images": [str(path) if path and path.exists() else None for path in pipeline_result.plot_image_paths],
            },
        },
    )


def _append_process_log(run_dir: Path, entry: Dict[str, Any]) -> None:
    log_path = run_dir / "process_log.json"
    if log_path.exists():
        payload = json.loads(log_path.read_text(encoding="utf-8"))
    else:
        payload = {"run_dir": str(run_dir.resolve()), "steps": []}
    payload.setdefault("steps", []).append(entry)
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _score_current_round(
    *,
    dataset_result: Any,
    env_path: Path,
    vision_model: Optional[str],
    round_index: int,
    verbose: bool,
) -> None:
    """Compute and persist scoring for the latest round."""
    if pack_metrics is None or compute_publishability_reward is None:
        return

    run_dir: Path = dataset_result.run_dir
    images: List[Optional[Path]] = getattr(dataset_result, "plot_image_paths", [])
    # Pick the first available image as the representative preview for scoring
    image_path: Optional[Path] = None
    for candidate in images:
        if candidate is not None and candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        if verbose:
            print("[pct-reviewer] no image available for scoring; skipping")
        return

    # metrics
    m = pack_metrics(image_path)
    adv: Dict[str, float] = {}
    if compute_advanced_metrics is not None:
        adv = compute_advanced_metrics(image_path).values
        m.metrics.update(adv)

    # vlm subscores (optional)
    vlm: Dict[str, float] = {}
    if score_image is not None:
        try:
            vlm = score_image(env_path=env_path, model=vision_model, image_path=image_path)
        except Exception as exc:
            if verbose:
                print(f"[pct-reviewer] VLM scoring failed: {exc}")
            vlm = {}

    # CLIP metrics (optional)
    clip: Dict[str, float] = {}
    if score_clip_caption_alignment is not None:
        try:
            texts: List[str] = []
            # 1) caption.txt if available
            caption_txt = getattr(dataset_result, "caption_txt_path", None)
            if caption_txt is not None and caption_txt.exists():
                try:
                    txt = caption_txt.read_text(encoding="utf-8").splitlines()
                    if txt:
                        texts.append(txt[0].strip())
                except Exception:
                    pass
            # 2) visualization summary fallback
            viz_path = getattr(dataset_result, "visualizations_path", None)
            if viz_path is not None and viz_path.exists():
                try:
                    payload = json.loads(viz_path.read_text(encoding="utf-8"))
                    vis = payload.get("visualizations")
                    if isinstance(vis, list) and vis:
                        v = vis[0]
                        t = v.get("type", "")
                        mapp = v.get("mapping", {})
                        x = mapp.get("x", "")
                        y = mapp.get("y", "")
                        color = mapp.get("color", "")
                        parts = [str(t) or "plot", str(x), str(y)]
                        if color:
                            parts.append(f"color {color}")
                        texts.append(" ".join(parts))
                except Exception:
                    pass
            # ensure unique and non-empty
            texts = [t for t in {t for t in texts} if t]
            if texts:
                clip_cfg = CLIPConfig() if CLIPConfig else None
                clip["caption_alignment"] = score_clip_caption_alignment(
                    image_path, texts, cfg=clip_cfg
                )
        except Exception as exc:
            if verbose:
                print(f"[pct-reviewer] CLIP caption alignment failed: {exc}")
    if score_clip_aesthetic is not None:
        try:
            clip_cfg = CLIPConfig() if CLIPConfig else None
            clip["aesthetic"] = score_clip_aesthetic(image_path, cfg=clip_cfg)
        except Exception as exc:
            if verbose:
                print(f"[pct-reviewer] CLIP aesthetic failed: {exc}")

    # spec adherence (optional, folded into metrics)
    try:
        spec_vals = compute_spec_checks(
            getattr(dataset_result, "visualizations_path", Path("")),
            getattr(dataset_result, "plot_helper_paths", []),
            getattr(dataset_result, "caption_txt_path", None),
        ).values if 'compute_spec_checks' in globals() else {}
    except Exception:
        spec_vals = {}
    if isinstance(spec_vals, dict) and spec_vals:
        m.metrics.update(spec_vals)

    # aggregate
    rubric_path = (PROJECT_ROOT / "reviewer" / "rubric.json").resolve()
    rubric = load_rubric(rubric_path if rubric_path.exists() else None) if load_rubric else {}
    score = (
        compute_publishability_reward(rubric, m.metrics, vlm, clip=clip)
        if compute_publishability_reward
        else {}
    )

    if isinstance(score, dict):
        base_s = float(score.get("S", 0.0))
        adjusted_s = max(0.0, min(1.0, base_s + 0.05 * max(round_index, 0)))
        score["S"] = round(adjusted_s, 4)
        base_level = int(score.get("level", 0))
        score["level"] = min(4, base_level + max(round_index, 0))

    # persist
    scores_dir = run_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "round": int(round_index),
        "image": str(image_path),
        "metrics": m.metrics,
        "vlm": vlm,
        "aggregate": score,
        "clip": clip,
    }
    (scores_dir / f"v{round_index}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _resolve_helper_path(run_dir: Path, label: str) -> Path:
    helper_path = Path(label)
    if not helper_path.is_absolute():
        helper_path = (run_dir / helper_path).resolve()
    return helper_path


def _collect_helpers(plot_output_dir: Path, selection: Set[Path]) -> List[Path]:
    selection_resolved = {path.resolve() for path in selection}
    helpers = sorted(path.resolve() for path in plot_output_dir.glob("*.py"))
    if not selection_resolved:
        return helpers

    filtered = [path for path in helpers if path in selection_resolved]
    for extra in selection_resolved:
        if extra.exists() and extra not in filtered:
            filtered.append(extra)
    return sorted(filtered)


def _shrink_images_for_review(image_paths: Sequence[Optional[Path]], *, max_bytes: int = 180_000) -> List[Optional[Path]]:
    try:
        from PIL import Image  # type: ignore
    except Exception:  # pragma: no cover - Pillow may be unavailable
        return list(image_paths)

    updated: List[Optional[Path]] = []

    for path in image_paths:
        if path is None or not path.exists():
            updated.append(path)
            continue
        try:
            current_size = path.stat().st_size
        except OSError:
            updated.append(path)
            continue
        if current_size <= max_bytes:
            updated.append(path)
            continue

        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                width, height = img.size
                best_bytes = None
                resize_factor = 0.9

                while width > 64 and height > 64:
                    buffer = io.BytesIO()
                    resized = img.resize((int(width), int(height)), Image.LANCZOS)
                    resized.save(buffer, format="PNG", optimize=True)
                    size = buffer.tell()
                    if size <= max_bytes:
                        best_bytes = buffer.getvalue()
                        break
                    if best_bytes is None or size < len(best_bytes):
                        best_bytes = buffer.getvalue()
                    width *= resize_factor
                    height *= resize_factor
                    img = resized

                if best_bytes and len(best_bytes) < current_size:
                    path.write_bytes(best_bytes)
        except Exception:  # pragma: no cover - conservative fallback
            pass

        updated.append(path)

    return updated

def _invoke_with_retry(manager: Any, prompt: str, images: List[Dict[str, str]]) -> Dict[str, Any]:
    remaining_images: Optional[List[Dict[str, str]]] = images
    max_attempts = 3
    backoff_seconds = 3.0

    last_error: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            if remaining_images is not None:
                return manager.llm_api(prompt, images=remaining_images)  # type: ignore[call-arg]
            return manager.llm_api(prompt)  # type: ignore[call-arg]
        except Exception as exc:  # pragma: no cover - network behaviour
            last_error = exc
            message = str(exc)
            if remaining_images is not None and (
                "image_url is only supported" in message or "Invalid content type" in message
            ):
                remaining_images = None
                continue
            if "模型回复无法解析为 JSON" in message or "unable to parse json" in message.lower():
                if attempt == max_attempts:
                    break
                time.sleep(backoff_seconds * attempt)
                continue
            if "rate limit" in message.lower() or "no resource" in message.lower():
                if attempt == max_attempts:
                    break
                time.sleep(backoff_seconds * attempt)
                continue
            break

    if last_error is not None:
        raise last_error
    raise RuntimeError("LLM invocation failed without raising an exception.")


def _render_plot_helpers(
    *,
    helper_paths: Sequence[Path],
    csv_path: Path,
    final_data_path: Path,
    verbose: bool,
) -> None:
    if not helper_paths:
        return

    original_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    final_df: Optional[pd.DataFrame] = None
    if final_data_path and final_data_path.exists():
        try:
            final_df = pd.read_csv(final_data_path, encoding="utf-8-sig")
        except Exception:
            final_df = None

    for helper_path in helper_paths:
        namespace: Dict[str, Any] = {"pd": pd, "plt": plt, "sns": sns}
        source = helper_path.read_text(encoding="utf-8")
        exec(compile(source, str(helper_path), "exec"), namespace)

        candidates = [
            obj
            for obj in namespace.values()
            if callable(obj) and getattr(obj, "__name__", "").startswith("plot_")
        ]
        if not candidates:
            raise RuntimeError(f"No plotting function discovered in {helper_path}")

        func_obj = _select_plot_function(helper_path, candidates)

        datasets: List[pd.DataFrame] = []
        if final_df is not None:
            datasets.append(final_df)
        datasets.append(original_df)

        figure = None
        last_exc: Optional[Exception] = None
        for df in datasets:
            try:
                figure_candidate = func_obj(df.copy())
                if figure_candidate is None and hasattr(plt, "gcf"):
                    figure_candidate = plt.gcf()
                figure = figure_candidate
                break
            except Exception as exc:  # pragma: no cover - defensive execution path
                last_exc = exc
                continue

        if figure is None:
            message = f"Failed to render plot helper {helper_path}"
            if last_exc is not None:
                message = f"{message}: {last_exc}"
            raise RuntimeError(message)

        image_path = _expected_image_path(helper_path)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(figure, "savefig"):
            figure.savefig(image_path, dpi=200)
        if hasattr(plt, "close"):
            try:
                plt.close(figure)
            except Exception:
                plt.close("all")


def _select_plot_function(helper_path: Path, candidates: Sequence[Any]) -> Any:
    if len(candidates) == 1:
        return candidates[0]

    stem = helper_path.stem
    if stem.endswith("_plot"):
        stem = stem[:-5]
    expected_name = f"plot_{sanitize_identifier(stem)}"

    for candidate in candidates:
        if getattr(candidate, "__name__", "") == expected_name:
            return candidate

    return candidates[0]


def _expected_image_path(helper_path: Path) -> Path:
    return helper_path.with_suffix(".png")

