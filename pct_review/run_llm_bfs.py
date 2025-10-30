"""
驱动整个 PCT 树的 L0→L4 审稿流程，逐层调用真实 LLM。

会把每轮 prompt / response 以 UTF-8 文本写入 tmp/prompts 与 tmp/responses 目录，
方便检查每层输出是否符合预期。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llm_api import load_env
from pct_tree_manager import create_manager_with_llm


def _write_utf8(text: str) -> None:
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drive PCT tree across L0-L4 with real LLM calls.")
    parser.add_argument("--max-rounds", type=int, default=5, help="Maximum number of BFS rounds to execute.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    prompt_dir = project_root / "tmp" / "prompts"
    response_dir = project_root / "tmp" / "responses"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    response_dir.mkdir(parents=True, exist_ok=True)

    visited_levels = set()
    round_idx = 0

    while True:
        if round_idx >= args.max_rounds:
            _write_utf8(f"达到最大轮次限制：{args.max_rounds}，提前结束。")
            break
        prompt = manager.next_prompt()
        if prompt is None:
            _write_utf8("队列为空，提前结束。")
            break
        active_node = getattr(manager, "_active_node", None)
        current_level = active_node.level if active_node else -1
        if current_level >= 0:
            visited_levels.add(current_level)

        prompt_path = prompt_dir / f"round_{round_idx:02d}_L{current_level}.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        _write_utf8(f"[Round {round_idx}] 已写入 prompt -> {prompt_path}")

        images = manager.get_active_images()
        try:
            response = manager.llm_api(prompt, images=images)  # type: ignore[arg-type]
        except Exception as exc:
            _write_utf8(f"[Round {round_idx}] LLM 调用失败：{exc}")
            break

        response_path = response_dir / f"round_{round_idx:02d}.json"
        response_path.write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_utf8(f"[Round {round_idx}] 已写入 response -> {response_path}")

        try:
            child = manager.submit_response(response)
        except Exception as exc:
            _write_utf8(f"[Round {round_idx}] 应用 diff 失败：{exc}")
            break
        if child is None:
            queue = getattr(manager, "_queue", [])
            next_level = queue[0].level if queue else "N/A"
            _write_utf8(f"[Round {round_idx}] 模型未产生子节点，流程停在 L{next_level}。")
            break

        visited_levels.add(child.level)
        _write_utf8(f"[Round {round_idx}] 生成子节点 {child.node_id} (L{child.level})，已访问层级：{sorted(visited_levels)}")

        if child.level >= 4:
            _write_utf8("已到达 L4，流程完成。")
            break

        round_idx += 1


if __name__ == "__main__":
    main()
