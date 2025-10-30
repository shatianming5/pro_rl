"""Agent that reads figure metadata and uses an LLM to derive structured captions."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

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
class CaptionAgentResult:
    output_path: Path
    reply: str
    prompt: str


def gather_headers(csv_path: Path) -> List[str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as err:
            raise ValueError(f"{csv_path} is empty.") from err


def read_caption(caption_path: Path) -> str:
    if not caption_path.is_file():
        raise FileNotFoundError(f"Caption file not found: {caption_path}")
    return caption_path.read_text(encoding="utf-8").strip()


def find_first_csv(directory: Path) -> Path:
    for entry in directory.iterdir():
        if entry.suffix.lower() == ".csv" and entry.is_file():
            return entry
    raise FileNotFoundError(f"No CSV file found in {directory}")


def summarize_columns(csv_path: Path, sample_rows: int = 200) -> str:
    try:
        df = pd.read_csv(csv_path, nrows=sample_rows, encoding="utf-8-sig")
    except Exception as exc:
        return f"Unable to infer column statistics (error: {exc})."

    summaries: List[str] = []
    for column in df.columns:
        series = df[column]
        dtype = str(series.dtype)
        summary_parts = [f"name={column}", f"dtype={dtype}"]

        non_null = series.dropna()
        if pd.api.types.is_numeric_dtype(series):
            if not non_null.empty:
                summary_parts.append(f"mean={float(non_null.mean()):.4g}")
                summary_parts.append(f"std={float(non_null.std(ddof=0)):.4g}")
                summary_parts.append(f"min={float(non_null.min()):.4g}")
                summary_parts.append(f"max={float(non_null.max()):.4g}")
        elif pd.api.types.is_bool_dtype(series):
            counts = non_null.value_counts().to_dict()
            summary_parts.append(f"value_counts={counts}")
        elif pd.api.types.is_datetime64_any_dtype(series):
            if not non_null.empty:
                summary_parts.append(f"min={non_null.min()}")
                summary_parts.append(f"max={non_null.max()}")
        else:
            top_values = non_null.astype(str).value_counts().head(3).index.tolist()
            if top_values:
                summary_parts.append(f"examples={top_values}")

        missing_ratio = series.isna().mean()
        summary_parts.append(f"missing_ratio={missing_ratio:.1%}")
        summaries.append("- " + ", ".join(summary_parts))

    return "\n".join(summaries) if summaries else "No column statistics available."


def build_prompt(template_path: Path, headers: Sequence[str], caption: str, column_summary: str) -> str:
    template = template_path.read_text(encoding="utf-8")
    headers_json = json.dumps(list(headers), ensure_ascii=False, indent=2)
    headers_csv = ", ".join(headers)
    prompt = template.replace("{{HEADERS_JSON}}", headers_json)
    prompt = prompt.replace("{{HEADERS_CSV}}", headers_csv)
    prompt = prompt.replace("{{COLUMN_SUMMARY}}", column_summary)
    prompt = prompt.replace("{{CAPTION}}", caption)
    return prompt


_CODE_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n```$", re.DOTALL)


def _strip_code_fence(text: str) -> str:
    match = _CODE_FENCE_PATTERN.match(text.strip())
    if match:
        return match.group(1).strip()
    return text


def run_caption_agent(
    csv_path: Path | str,
    caption_path: Path | str,
    env_path: Path | str,
    *,
    template_path: Optional[Path | str] = None,
    output_path: Optional[Path | str] = None,
) -> CaptionAgentResult:
    csv_path = Path(csv_path).expanduser().resolve()
    caption_path = Path(caption_path).expanduser().resolve()
    env_path = Path(env_path).expanduser().resolve()
    template_path = (
        Path(template_path).expanduser().resolve()
        if template_path
        else SCRIPT_DIR / "templates" / "tmp.txt"
    )
    output_path = (
        Path(output_path).expanduser().resolve()
        if output_path
        else PROJECT_ROOT / "caption_output.json"
    )

    headers = gather_headers(csv_path)
    caption = read_caption(caption_path)
    column_summary = summarize_columns(csv_path)
    prompt = build_prompt(template_path, headers, caption, column_summary)

    env = load_env(env_path)
    payload_args = Namespace(
        model=None,
        max_tokens=None,
        temperature=None,
        extra_json=None,
        system=None,
    )
    payload = build_payload(env, payload_args, prompt)

    reply = invoke_llm(env, payload)
    reply = _strip_code_fence(reply)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(reply, encoding="utf-8")

    return CaptionAgentResult(output_path=output_path, reply=reply, prompt=prompt)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate structured output for a figure by prompting an OpenAI-compatible LLM.",
    )
    parser.add_argument("--csv", help="Optional path to the CSV file. Defaults to the first .csv in the current directory.")
    parser.add_argument("--caption", help="Optional caption file path. Defaults to caption.txt in the current directory.")
    parser.add_argument(
        "--output",
        help="Optional output file to store the LLM response (default: caption_output.json in project root).",
    )
    parser.add_argument("--env", help="Optional path to the .env file (default: project-root/.env).")
    parser.add_argument(
        "--template",
        help="Optional prompt template path (default: agents/templates/tmp.txt).",
    )
    return parser


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()

    working_dir = Path.cwd()
    csv_path = Path(args.csv).expanduser() if args.csv else find_first_csv(working_dir)
    caption_path = Path(args.caption).expanduser() if args.caption else working_dir / "caption.txt"
    template_path = Path(args.template).expanduser() if args.template else SCRIPT_DIR / "templates" / "tmp.txt"
    env_path = Path(args.env).expanduser() if args.env else PROJECT_ROOT / ".env"
    output_path = Path(args.output).expanduser() if args.output else PROJECT_ROOT / "caption_output.json"

    try:
        result = run_caption_agent(
            csv_path=csv_path,
            caption_path=caption_path,
            env_path=env_path,
            template_path=template_path,
            output_path=output_path,
        )
    except Exception as exc:  # pragma: no cover - execution failures are surfaced to CLI
        print(f"Error preparing or invoking caption agent: {exc}")
        sys.exit(1)

    print(result.reply)


if __name__ == "__main__":
    main()
