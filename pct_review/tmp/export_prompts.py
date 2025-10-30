"""
Helper script to materialise prompts for each reviewer level (L0–L4).
"""

from __future__ import annotations

from pathlib import Path
import sys
from copy import deepcopy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pct_tree_manager import NodeState, create_default_manager


def clone_caption(manager):
    return deepcopy(manager.default_caption)


def clone_helpers(manager):
    return {k: helper.copy_with_source(helper.source) for k, helper in manager.default_helpers.items()}


def main():
    manager = create_default_manager(PROJECT_ROOT)

    nodes = []

    root_node = NodeState(
        node_id="L0-root",
        caption=clone_caption(manager),
        plot_helpers=clone_helpers(manager),
    )
    root_node.reason = "根节点示例，无上一级。"
    nodes.append(root_node)

    l1_node = NodeState(
        node_id="L1-demo",
        caption=clone_caption(manager),
        plot_helpers=clone_helpers(manager),
        parent=root_node,
    )
    l1_node.reason = "示例 L1 节点，关注期刊语境与视觉基调。"
    root_node.children.append(l1_node)
    nodes.append(l1_node)

    l2_node = NodeState(
        node_id="L2-demo",
        caption=clone_caption(manager),
        plot_helpers=clone_helpers(manager),
        parent=l1_node,
    )
    l2_node.reason = "示例 L2 节点，审视映射与图形家族。"
    l1_node.children.append(l2_node)
    nodes.append(l2_node)

    l3_node = NodeState(
        node_id="L3-demo",
        caption=clone_caption(manager),
        plot_helpers=clone_helpers(manager),
        parent=l2_node,
    )
    l3_node.reason = "示例 L3 节点，聚焦轴域与统计策略。"
    l2_node.children.append(l3_node)
    nodes.append(l3_node)

    l4_node = NodeState(
        node_id="L4-demo",
        caption=clone_caption(manager),
        plot_helpers=clone_helpers(manager),
        parent=l3_node,
    )
    l4_node.reason = "示例 L4 节点，检查标签与局部对比度等细节。"
    l3_node.children.append(l4_node)
    nodes.append(l4_node)

    output_dir = Path(__file__).resolve().parent
    for node in nodes:
        prompt = manager.build_prompt(node)
        target = output_dir / f"{node.node_id}_prompt.txt"
        target.write_text(prompt, encoding="utf-8")
        sys.stdout.buffer.write(f"保存 {target}\n".encode("utf-8"))


if __name__ == "__main__":
    main()
