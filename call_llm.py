"""Simple client for invoking an OpenAI-compatible LLM using credentials stored in a .env file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

try:
    import requests
except ImportError:  # pragma: no cover - requests should be installed for API calls
    print("This script requires the 'requests' package. Install it with 'pip install requests'.")
    sys.exit(1)

try:
    from local_models import generate_text_response  # type: ignore
except ImportError:  # pragma: no cover - local model support optional
    generate_text_response = None  # type: ignore


def load_env(env_path: Path) -> Dict[str, str]:
    """Parse a .env file into a dictionary of key/value pairs."""
    if not env_path.is_file():
        raise FileNotFoundError(f".env file not found at {env_path}")

    env: Dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip().lstrip("\ufeff")] = value.strip()
    return env


def resolve_prompt(args: argparse.Namespace) -> str:
    """Determine the prompt based on CLI arguments or stdin."""
    if args.prompt:
        return args.prompt

    if args.prompt_file:
        prompt_path = Path(args.prompt_file).expanduser()
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()

    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            return piped

    prompt = input("Enter prompt: ").strip()
    if not prompt:
        raise ValueError("Prompt is empty.")
    return prompt


def build_payload(env: Dict[str, str], args: argparse.Namespace, prompt: str) -> Dict[str, object]:
    """Construct request payload for OpenAI-compatible chat completion."""
    model = args.model or env.get("MODEL_NAME") or "gpt-4o-mini"
    max_tokens = (
        args.max_tokens if args.max_tokens is not None else int(env.get("LLM_MAX_OUTPUT_TOKENS", "1024"))
    )

    messages = []
    system_msg = args.system or env.get("LLM_SYSTEM_MESSAGE")
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({"role": "user", "content": prompt})

    payload: Dict[str, object] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }

    if args.temperature is not None:
        payload["temperature"] = args.temperature
    elif "LLM_TEMPERATURE" in env:
        payload["temperature"] = float(env["LLM_TEMPERATURE"])

    if args.extra_json:
        extra = json.loads(args.extra_json)
        if not isinstance(extra, dict):
            raise ValueError("--extra-json must encode a JSON object.")
        payload.update(extra)

    return payload


def call_llm(env: Dict[str, str], payload: Dict[str, object]) -> str:
    """Send the chat completion request and return the assistant's reply."""
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    if provider == "local":
        if generate_text_response is None:
            raise RuntimeError("Local model support is unavailable. Install transformers/bitsandbytes.")
        model_id = payload.get("model") or env.get("MODEL_NAME")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("MODEL_NAME must be defined for local LLM usage.")
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Local LLM expects 'messages' to be a list.")
        max_tokens = payload.get("max_tokens") or payload.get("max_completion_tokens")
        try:
            max_new_tokens = int(max_tokens) if max_tokens is not None else 1024
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid max_tokens value: {max_tokens}") from exc
        temperature = payload.get("temperature")
        if temperature is not None:
            temperature = float(temperature)
        return generate_text_response(
            model_id=model_id,
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    base_url = env.get("BASE_URL")
    api_key = env.get("API_KEY")
    if not base_url or not api_key:
        raise KeyError("BASE_URL and API_KEY must be defined in the .env file.")

    endpoint = base_url.rstrip("/") + "/chat/completions"

    def resolve_timeout(value: str) -> float:
        raw = value.strip().lower()
        if raw.endswith("ms"):
            return max(float(raw[:-2]) / 1000, 1.0)
        if raw.endswith("s"):
            return max(float(raw[:-1]), 1.0)
        return max(float(raw), 1.0)

    timeout_seconds = resolve_timeout(env.get("LLM_TIMEOUT", "60"))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_seconds)
    response.raise_for_status()
    data = response.json()

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise ValueError(f"Unexpected response format: {data}") from exc


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Call an OpenAI-compatible LLM using credentials stored in .env.")
    parser.add_argument("--env-file", default=".env", help="Path to the .env file (default: ./.env).")
    parser.add_argument("--prompt", help="Prompt text to send to the model.")
    parser.add_argument("--prompt-file", help="Path to a text file containing the prompt.")
    parser.add_argument("--model", help="Override the model name.")
    parser.add_argument("--system", help="Optional system prompt.")
    parser.add_argument("--max-tokens", type=int, help="Override max tokens for the response.")
    parser.add_argument("--temperature", type=float, help="Sampling temperature.")
    parser.add_argument(
        "--extra-json",
        help="Additional JSON object merged into the request payload (e.g. '{\"top_p\":0.8}').",
    )
    return parser


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()

    env_path = Path(args.env_file).expanduser()
    env = load_env(env_path)
    prompt = resolve_prompt(args)
    payload = build_payload(env, args, prompt)

    try:
        reply = call_llm(env, payload)
    except requests.HTTPError as http_error:
        print(f"Request failed with status {http_error.response.status_code}: {http_error.response.text}")
        sys.exit(1)
    except Exception as exc:  # pragma: no cover - general error path
        print(f"Error: {exc}")
        sys.exit(1)

    print(reply)


if __name__ == "__main__":
    main()
