from __future__ import annotations

import json
from pathlib import Path
import sys

from llm_api import load_env
from pct_tree_manager import create_manager_with_llm


def _write_utf8(text: str) -> None:
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))


def main() -> None:
    project_root = Path(__file__).resolve().parent
    env_path = project_root.parent / ".env"
    env = load_env(env_path)
    vision_model = env.get("VISION_MODEL") or env.get("MODEL_NAME")
    manager = create_manager_with_llm(
        project_root,
        env_path=env_path,
        model=vision_model,
        temperature=None,
    )

    prompt = manager.next_prompt()
    if prompt is None:
        raise RuntimeError("队列为空，无法生成 prompt。")

    print("=== Prompt ===")
    _write_utf8(prompt)

    images = manager.get_active_images()
    response = manager.llm_api(prompt, images=images)  # type: ignore[arg-type]

    print("=== LLM Response ===")
    _write_utf8(json.dumps(response, ensure_ascii=False, indent=2))

    child = manager.submit_response(response)
    if child is None:
        _write_utf8("模型未生成子节点。")
    else:
        _write_utf8(f"生成子节点：{child.node_id}")


if __name__ == "__main__":
    main()
