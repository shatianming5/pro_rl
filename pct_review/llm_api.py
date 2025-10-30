"""
轻量版的 LLM 调用封装，直接移植自 ``D:\\pro\\call_llm.py``，但去掉了命令行解析，
便于在 PCT 审稿实验中直接以函数方式调用。

使用方式示例::

    from pathlib import Path
    from llm_api import make_json_caller
    llm = make_json_caller(env_path=Path(\"../.env\"), model=\"gpt-4o-mini\")
    response = llm(\"... prompt ...\")  # 返回 JSON 字典
"""

from __future__ import annotations

import json
import sys
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import requests
except ImportError:  # pragma: no cover
    raise RuntimeError("需要先安装 requests 模块，例如 pip install requests")

try:
    from local_models import generate_text_response  # type: ignore
except ImportError:  # pragma: no cover - local generation optional
    generate_text_response = None  # type: ignore


# --------------------------------------------------------------------------- #
# 环境与载荷
# --------------------------------------------------------------------------- #


def load_env(env_path: Path) -> Dict[str, str]:
    """读取 .env 文件，返回键值对字典（原样移植自上级项目）。"""
    if not env_path.is_file():
        raise FileNotFoundError(f".env 文件不存在：{env_path}")

    env: Dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip().lstrip("\ufeff")] = value.strip()
    return env


def build_payload(
    env: Dict[str, str],
    prompt: str,
    *,
    model: Optional[str] = None,
    system: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    extra_json: Optional[Dict[str, Any]] = None,
    images: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """组装 OpenAI 兼容 chat completion 的请求载荷。"""
    resolved_model = model or env.get("MODEL_NAME") or "gpt-4o-mini"
    resolved_max_tokens = max_tokens if max_tokens is not None else int(env.get("LLM_MAX_OUTPUT_TOKENS", "1024"))
    model_hint = model or env.get("MODEL_NAME") or resolved_model
    token_field = env.get("LLM_MAX_TOKENS_FIELD") or (
        "max_completion_tokens" if model_hint.startswith("o3") else "max_tokens"
    )

    messages: List[Dict[str, Any]] = []
    system_msg = system or env.get("LLM_SYSTEM_MESSAGE")
    if system_msg:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_msg}]})

    user_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    if images:
        for image in images:
            url = image.get("data_url")
            if not url:
                continue
            user_content.append({
                "type": "image_url",
                "image_url": {"url": url},
            })
    messages.append({"role": "user", "content": user_content})

    payload: Dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        token_field: resolved_max_tokens,
    }

    supports_temperature_env = env.get("LLM_SUPPORTS_TEMPERATURE")
    if supports_temperature_env is None:
        allow_temperature = not model_hint.startswith("o3")
    else:
        allow_temperature = supports_temperature_env.strip().lower() in {"1", "true", "yes"}

    if allow_temperature:
        if temperature is not None:
            payload["temperature"] = temperature
        elif "LLM_TEMPERATURE" in env:
            payload["temperature"] = float(env["LLM_TEMPERATURE"])

    if extra_json:
        payload.update(extra_json)

    return payload


# --------------------------------------------------------------------------- #
# 调用主逻辑
# --------------------------------------------------------------------------- #


def call_llm(env: Dict[str, str], payload: Dict[str, Any]) -> str:
    """发送请求并返回生成的文本。"""
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    if provider == "local":
        if generate_text_response is None:
            raise RuntimeError("本地模型不可用，请安装必要依赖或检查配置。")
        model_id = payload.get("model") or env.get("MODEL_NAME")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("使用本地模型时需提供 MODEL_NAME。")
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError("本地模型调用要求 payload['messages'] 为列表。")
        max_tokens = payload.get("max_tokens") or payload.get("max_completion_tokens")
        max_new_tokens = int(max_tokens) if max_tokens is not None else 1024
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
        raise KeyError("需要在 .env 中定义 BASE_URL 与 API_KEY。")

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
        raise ValueError(f"返回格式异常：{data}") from exc


def invoke_raw(
    prompt: str,
    *,
    env_path: Path,
    model: Optional[str] = None,
    system: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    extra_json: Optional[Dict[str, Any]] = None,
    images: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """一行调用封装，方便脚本直接获取原始文本回复。"""
    env = load_env(env_path)
    payload = build_payload(
        env,
        prompt,
        model=model,
        system=system,
        max_tokens=max_tokens,
        temperature=temperature,
        extra_json=extra_json,
        images=images,
    )
    return call_llm(env, payload)


# --------------------------------------------------------------------------- #
# 与 PCT 管理器对接的便捷函数
# --------------------------------------------------------------------------- #


def _strip_code_fence(text: str) -> str:
    """
    去掉 Markdown 三引号包裹的代码块，常见于模型输出 ` ```json ... ``` ` 的情况。
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text

    # Remove leading fence with optional language
    stripped = stripped[3:]
    if stripped.startswith("json") or stripped.startswith("JSON"):
        stripped = stripped[4:]
    # Trim leading newline or carriage return
    stripped = stripped.lstrip("\r\n")

    end_index = stripped.rfind("```")
    if end_index != -1:
        stripped = stripped[:end_index]
    return stripped.strip()


def make_json_caller(
    *,
    env_path: Path,
    model: Optional[str] = None,
    system: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    extra_json: Optional[Dict[str, Any]] = None,
) -> Callable[[str], Dict[str, Any]]:
    """
    返回一个可直接塞进 ``PCTreeManager`` 的回调。
    默认假设模型返回 JSON 文本，若解析失败会抛出详细异常。
    """
    env = load_env(env_path)
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    reviewer_mode = (env.get("LOCAL_REVIEWER_MODE") or "").strip().lower()
    if provider == "local":
        cycle = {"count": 0}
        palettes = [
            "magma",
            "plasma",
            "cividis",
            "rocket",
            "crest",
            "flare",
            "Spectral",
            "coolwarm",
            "PuRd",
            "viridis",
        ]
        font_sizes = ["12", "11", "12", "13", "12", "11", "12", "11", "13", "12"]
        if reviewer_mode != "llm":
            reason = env.get("LOCAL_REVIEWER_REASON") or "local reviewer disabled"

            def _stub(_prompt: str, *, images: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
                return {
                    "reason": reason,
                    "target_node": None,
                    "caption_changes": [],
                    "plot_diffs": [],
                }

            return _stub

        def _simulated(_prompt: str, *, images: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
            cycle["count"] += 1
            turn = cycle["count"]
            return {
                "target_node": "L1-layout",
                "caption_changes": [
                    {
                        "path": "visualizations[0].scales.color.palette_override",
                        "new_value": palettes[(turn - 1) % len(palettes)],
                    },
                    {
                        "path": "visualizations[0].fonts.base_pt",
                        "new_value": font_sizes[(turn - 1) % len(font_sizes)],
                    },
                ],
                "plot_diffs": [],
                "reason": f"第 {turn} 轮调整配色与字号以探索更清晰的对比。",
            }

        return _simulated

    def _normalise_json_text(raw: str) -> str:
        cleaned = raw.replace("\r\n", "\n")
        result: List[str] = []
        in_string = False
        escape = False
        for ch in cleaned:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == "\"":
                    in_string = False
                elif ch == "\n":
                    result.append("\\n")
                    continue
            else:
                if ch == "\"":
                    in_string = True
            if ch != "\r":
                result.append(ch)
        return "".join(result)

    def _escape_newlines_in_strings(raw: str) -> str:
        result: List[str] = []
        in_string = False
        escape = False
        for ch in raw:
            if in_string:
                if escape:
                    result.append(ch)
                    escape = False
                elif ch == "\\":
                    result.append(ch)
                    escape = True
                elif ch == "\"":
                    result.append(ch)
                    in_string = False
                elif ch == "\n":
                    result.append("\\n")
                    continue
                elif ch == "\r":
                    result.append("\\r")
                    continue
                elif ch == "\t":
                    result.append("\\t")
                    continue
                else:
                    result.append(ch)
            else:
                if ch == "\"":
                    in_string = True
                result.append(ch)
        return "".join(result)

    def _repair_diff_blocks(raw: str) -> str:
        pattern = re.compile(r'"diff"\s*:\s*\[(.*?)\]', re.DOTALL)

        def _repair_block(match: re.Match[str]) -> str:
            block = match.group(1)
            lines = block.splitlines()
            repaired_lines: List[str] = []
            for line in lines:
                original = line
                stripped = original.strip()
                if not stripped:
                    continue
                comma = stripped.endswith(",")
                stripped = stripped.rstrip(",").strip()
                if stripped.startswith("\"") and stripped.endswith("\""):
                    inner = stripped[1:-1]
                else:
                    inner = stripped
                inner = inner.replace("\\", "\\\\").replace("\"", "\\\"")
                repaired = "\"" + inner + "\""
                if comma:
                    repaired += ","
                repaired_lines.append("        " + repaired)
            if not repaired_lines:
                return '"diff": []'
            return '"diff": [\n' + "\n".join(repaired_lines) + "\n    ]"

        return pattern.sub(_repair_block, raw)

    def _escape_newlines_in_strings(raw: str) -> str:
        result: List[str] = []
        in_string = False
        escape = False
        for ch in raw:
            if in_string:
                if escape:
                    result.append(ch)
                    escape = False
                elif ch == "\\":
                    result.append(ch)
                    escape = True
                elif ch == "\"":
                    result.append(ch)
                    in_string = False
                elif ch == "\n":
                    result.append("\\n")
                    continue
                elif ch == "\r":
                    result.append("\\r")
                    continue
                elif ch == "\t":
                    result.append("\\t")
                    continue
                else:
                    result.append(ch)
            else:
                if ch == "\"":
                    in_string = True
                result.append(ch)
        return "".join(result)

    def _call(prompt: str, *, images: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        reply = invoke_raw(
            prompt,
            env_path=env_path,
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_json=extra_json,
            images=images,
        )
        reply = _strip_code_fence(reply)
        try:
            return json.loads(reply)
        except json.JSONDecodeError as exc:
            normalised = _normalise_json_text(reply)
            if normalised != reply:
                try:
                    return json.loads(normalised)
                except json.JSONDecodeError:
                    pass
            escaped = _escape_newlines_in_strings(reply)
            if escaped != reply:
                try:
                    return json.loads(escaped)
                except json.JSONDecodeError:
                    pass
            repaired = _repair_diff_blocks(escaped)
            if repaired != reply:
                try:
                    return json.loads(repaired)
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"模型回复无法解析为 JSON：{reply}") from exc
    return _call


__all__ = [
    "load_env",
    "build_payload",
    "call_llm",
    "invoke_raw",
    "make_json_caller",
]
