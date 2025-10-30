"""Agent that prepares selection-rule prompts for an OpenAI-compatible LLM."""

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

import pandas as pd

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
class SelectionRuleArtifact:
    rule_id: str
    prompt: str
    reply: str
    output_path: Path


@dataclass
class SelectionAgentResult:
    output_dir: Path
    final_output_path: Path
    generated_pipeline_path: Path
    artifacts: List[SelectionRuleArtifact]


def gather_headers(csv_path: Path) -> List[str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as err:
            raise ValueError(f"{csv_path} is empty.") from err


def read_rules(rules_path: Path):
    if not rules_path.is_file():
        raise FileNotFoundError(f"Selection rules file not found: {rules_path}")

    try:
        content = rules_path.read_text(encoding="utf-8")
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Selection rules file is not valid JSON: {exc}") from exc

    if isinstance(data, dict):
        rules = data.get("selection_rules")
        if rules is None:
            raise ValueError("Selection rules JSON object must contain 'selection_rules'.")
    else:
        rules = data

    if not isinstance(rules, list):
        raise ValueError("Selection rules JSON must be a list of rule objects.")

    for index, rule in enumerate(rules, start=1):
        if not isinstance(rule, dict):
            raise ValueError(f"Rule #{index} is not a JSON object.")
        rule.setdefault("id", f"rule_{index}")
        rule.setdefault("condition_axes", [])
        rule.setdefault("rule", "")
        rule.setdefault("new_column_name", "")
    return rules


def find_first_csv(directory: Path) -> Path:
    for entry in directory.iterdir():
        if entry.is_file() and entry.suffix.lower() == ".csv":
            return entry
    raise FileNotFoundError(f"No CSV file found in {directory}")


def build_prompt(template_path: Path, headers: List[str], rules) -> str:
    template = template_path.read_text(encoding="utf-8")
    prompt = template

    prompt = prompt.replace("{{HEADERS_JSON}}", json.dumps(headers, ensure_ascii=False, indent=2))
    prompt = prompt.replace("{{HEADERS_CSV}}", ", ".join(headers))
    prompt = prompt.replace("{{RULES_JSON}}", json.dumps(rules, ensure_ascii=False, indent=2))

    if rules:
        if len(rules) == 1:
            rule = rules[0]
            prompt = prompt.replace("{{RULE_ID}}", rule.get("id", "rule"))
            prompt = prompt.replace(
                "{{RULE_CONDITION_AXES}}",
                json.dumps(rule.get("condition_axes", []), ensure_ascii=False, indent=2),
            )
            prompt = prompt.replace("{{RULE_DESCRIPTION}}", rule.get("rule", ""))
            prompt = prompt.replace("{{RULE_NEW_COLUMN}}", rule.get("new_column_name", ""))
        else:
            prompt = prompt.replace("{{RULE_ID}}", "combined_rules")
            prompt = prompt.replace("{{RULE_CONDITION_AXES}}", "[]")
            prompt = prompt.replace("{{RULE_DESCRIPTION}}", "")
            prompt = prompt.replace("{{RULE_NEW_COLUMN}}", "")
    else:
        prompt = prompt.replace("{{RULE_ID}}", "")
        prompt = prompt.replace("{{RULE_CONDITION_AXES}}", "[]")
        prompt = prompt.replace("{{RULE_DESCRIPTION}}", "")
        prompt = prompt.replace("{{RULE_NEW_COLUMN}}", "")

    return prompt


def sanitize_identifier(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in value)
    if sanitized and sanitized[0].isdigit():
        sanitized = f"_{sanitized}"
    return sanitized or "rule"


def path_literal(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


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
    if code_lines:
        return "\n".join(code_lines)
    return text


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


def run_selection_agent(
    csv_path: Path | str,
    rules_path: Path | str,
    env_path: Path | str,
    *,
    template_path: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    pipeline_script_path: Optional[Path | str] = None,
    emit_stdout: bool = True,
) -> SelectionAgentResult:
    csv_path = Path(csv_path).expanduser().resolve()
    rules_path = Path(rules_path).expanduser().resolve()
    env_path = Path(env_path).expanduser().resolve()
    template_path = (
        Path(template_path).expanduser().resolve()
        if template_path
        else SCRIPT_DIR / "templates" / "tmp2.txt"
    )
    output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else PROJECT_ROOT / "rule_outputs"
    )
    pipeline_script_path = (
        Path(pipeline_script_path).expanduser().resolve()
        if pipeline_script_path
        else output_dir / "generated_rule_pipeline.py"
    )

    headers = gather_headers(csv_path)
    full_rules = read_rules(rules_path)

    if not full_rules:
        raise ValueError("No selection rules available to process.")

    try:
        original_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as exc:
        raise RuntimeError(f"Failed to load CSV data: {exc}") from exc
    cumulative_df = original_df.copy()

    output_dir.mkdir(parents=True, exist_ok=True)

    generated_code_lines = [
        "from pathlib import Path",
        "import pandas as pd",
        "",
        f"CSV_PATH = Path(r\"{path_literal(csv_path)}\")",
        f"OUTPUT_DIR = Path(r\"{path_literal(output_dir)}\")",
        "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)",
        "",
        "original_df = pd.read_csv(CSV_PATH, encoding=\"utf-8-sig\")",
        "",
        "def save_csv(df, filename):",
        "    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)",
        "    df.to_csv(OUTPUT_DIR / filename, index=False, encoding=\"utf-8-sig\")",
        "",
        "cumulative_df = original_df.copy()",
        "",
    ]

    env = load_env(env_path)

    payload_args = Namespace(
        model=None,
        max_tokens=None,
        temperature=None,
        extra_json=None,
        system=None,
    )

    artifacts: List[SelectionRuleArtifact] = []
    max_attempts = 3

    for index, rule in enumerate(full_rules, start=1):
        current_headers = sorted((original_df if index == 1 else cumulative_df).columns.tolist())
        rule_id = rule.get("id", f"rule_{index}")
        safe_rule_id = sanitize_identifier(rule_id)

        base_prompt = build_prompt(template_path, headers if index == 1 else current_headers, [rule])
        current_prompt = base_prompt
        final_prompt = base_prompt
        final_reply: Optional[str] = None
        final_code: Optional[str] = None
        final_func_name: Optional[str] = None
        final_df_result: Optional[pd.DataFrame] = None

        for attempt in range(1, max_attempts + 1):
            payload = build_payload(env, payload_args, current_prompt)

            try:
                reply = invoke_llm(env, payload)
            except Exception as exc:
                raise RuntimeError(f"LLM request failed for {rule_id}: {exc}") from exc

            if emit_stdout:
                if index > 1 or attempt > 1:
                    print("\n" + "=" * 80 + "\n", end="")
                print(reply)
                print(f"Completed prompt for {rule_id} (attempt {attempt})", file=sys.stderr)

            code = extract_python_code(reply)
            if not code.strip():
                error_message = f"No Python code returned for {rule_id}."
                if attempt == max_attempts:
                    raise ValueError(error_message)
                error_summary, line_no, line_text, snippet = _summarize_error(code, error_message)
                if line_no and line_text:
                    print(
                        f"[selection_agent] attempt {attempt} failed for {rule_id}: {error_summary} "
                        f"(line {line_no}: {line_text.strip()})",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"[selection_agent] attempt {attempt} failed for {rule_id}: {error_summary}",
                        file=sys.stderr,
                    )
                current_prompt = _build_retry_prompt(base_prompt, error_summary, snippet)
                print(
                    f"[selection_agent] retrying {rule_id} (attempt {attempt + 1}/{max_attempts})",
                    file=sys.stderr,
                )
                continue

            namespace = {"pd": pd}
            try:
                exec(code, namespace)

                function_items = [
                    (name, obj)
                    for name, obj in namespace.items()
                    if callable(obj) and not name.startswith("__")
                ]
                if len(function_items) != 1:
                    raise ValueError(
                        f"Expected exactly one callable in generated code for {rule_id}, found {len(function_items)}."
                    )
                func_name, func_obj = function_items[0]

                rule_input_df = original_df.copy() if index == 1 else cumulative_df.copy()
                df_result = func_obj(rule_input_df)

                if not hasattr(df_result, "columns"):
                    raise ValueError(f"Generated function for {rule_id} did not return a DataFrame.")

                new_col_name = str(rule.get("new_column_name", "")).strip()
                if new_col_name and new_col_name not in df_result.columns:
                    axes = rule.get("condition_axes") or []
                    df_result = df_result.copy()
                    fallback_assigned = False
                    for axis in axes:
                        if isinstance(axis, str) and axis in df_result.columns:
                            df_result[new_col_name] = df_result[axis]
                            fallback_assigned = True
                            break
                    if not fallback_assigned:
                        df_result[new_col_name] = True

            except Exception as exc:
                error_summary, line_no, line_text, snippet = _summarize_error(code, exc)
                if attempt == max_attempts:
                    message = error_summary
                    if line_no and line_text:
                        message = f"{message} (line {line_no}: {line_text.strip()})"
                    raise RuntimeError(f"Generated code failed for {rule_id}: {message}") from exc

                if line_no and line_text:
                    print(
                        f"[selection_agent] attempt {attempt} failed for {rule_id}: {error_summary} "
                        f"(line {line_no}: {line_text.strip()})",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"[selection_agent] attempt {attempt} failed for {rule_id}: {error_summary}",
                        file=sys.stderr,
                    )
                current_prompt = _build_retry_prompt(base_prompt, error_summary, snippet)
                print(
                    f"[selection_agent] retrying {rule_id} (attempt {attempt + 1}/{max_attempts})",
                    file=sys.stderr,
                )
                continue

            final_prompt = current_prompt
            final_reply = reply
            final_code = code
            final_func_name = func_name
            final_df_result = df_result
            break

        if final_code is None or final_reply is None or final_func_name is None or final_df_result is None:
            raise RuntimeError(f"Failed to generate selection helper for {rule_id} after {max_attempts} attempts.")

        cumulative_df = final_df_result

        rule_output_path = output_dir / f"{safe_rule_id}_output.csv"
        cumulative_df.to_csv(rule_output_path, index=False, encoding="utf-8-sig")

        generated_code_lines.append(final_code.rstrip())
        generated_code_lines.append("")
        generated_code_lines.append(f"result_{safe_rule_id}_df = {final_func_name}(cumulative_df.copy())")
        generated_code_lines.append(
            f"save_csv(result_{safe_rule_id}_df, \"rule_{safe_rule_id}_output.csv\")"
        )
        generated_code_lines.append(f"cumulative_df = result_{safe_rule_id}_df")
        generated_code_lines.append("")

        artifacts.append(
            SelectionRuleArtifact(
                rule_id=rule_id,
                prompt=final_prompt,
                reply=final_reply,
                output_path=rule_output_path,
            )
        )

    final_output_path = output_dir / "rules_final_output.csv"
    cumulative_df.to_csv(final_output_path, index=False, encoding="utf-8-sig")

    generated_code_lines.append('save_csv(cumulative_df, "rules_final_output.csv")')
    generated_code_lines.append("")
    generated_code_lines.append('print("Selection rules processing complete.")')

    pipeline_script_path.write_text("\n".join(generated_code_lines) + "\n", encoding="utf-8")

    if emit_stdout:
        print(f"Selection rule outputs written to {output_dir}")
        print(f"Generated pipeline saved to {pipeline_script_path}")

    return SelectionAgentResult(
        output_dir=output_dir,
        final_output_path=final_output_path,
        generated_pipeline_path=pipeline_script_path,
        artifacts=artifacts,
    )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate selection-rule prompts and invoke an OpenAI-compatible LLM.",
    )
    parser.add_argument("--csv", help="Optional path to the CSV file. Defaults to the first .csv in the current directory.")
    parser.add_argument(
        "--rules",
        help=(
            "Optional path to the selection rules JSON file. "
            "Defaults to caption_output.json in the project root (falls back to selection_rules.json if missing)."
        ),
    )
    parser.add_argument("--env", help="Optional path to the .env file (default: project-root/.env).")
    parser.add_argument(
        "--template",
        help="Optional prompt template path (default: agents/templates/tmp2.txt).",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to store rule outputs (default: project-root/rule_outputs).",
    )
    parser.add_argument(
        "--pipeline-script",
        help="Path to write the generated rule pipeline script (default: <output-dir>/generated_rule_pipeline.py).",
    )
    return parser


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()

    working_dir = Path.cwd()
    csv_path = Path(args.csv).expanduser() if args.csv else find_first_csv(working_dir)
    default_rules = PROJECT_ROOT / "caption_output.json"
    fallback_rules = working_dir / "selection_rules.json"
    rules_path = Path(args.rules).expanduser() if args.rules else (default_rules if default_rules.is_file() else fallback_rules)
    template_path = Path(args.template).expanduser() if args.template else SCRIPT_DIR / "templates" / "tmp2.txt"
    env_path = Path(args.env).expanduser() if args.env else PROJECT_ROOT / ".env"
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else PROJECT_ROOT / "rule_outputs"
    pipeline_script = Path(args.pipeline_script).expanduser() if args.pipeline_script else output_dir / "generated_rule_pipeline.py"

    try:
        run_selection_agent(
            csv_path=csv_path,
            rules_path=rules_path,
            env_path=env_path,
            template_path=template_path,
            output_dir=output_dir,
            pipeline_script_path=pipeline_script,
            emit_stdout=True,
        )
    except Exception as exc:
        print(f"Error running selection agent: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
