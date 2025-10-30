"""
PCT (Plot Critique Tree) manager that follows the traversal sketch in ``fkcode.txt``.

The goal is to offer a small, academically oriented harness that can:
1. Build level-aware prompts for reviewers stationed on L0-L4.
2. Call an external language model with the assembled prompt.
3. Apply the returned patches onto caption JSON payloads and plot helper code.
4. Continue the breadth-first expansion of the tree, mirroring the pseudo code.

The implementation favours clarity over heavy abstractions so that reviewers can
adapt the flow to their paper-specific needs.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import base64
import json
import re
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #


def _infer_level_from_node_id(node_id: str) -> int:
    """
    Extract the level digit from a node id such as ``L2-main``.
    Falls back to 0 when the pattern is missing, keeping the traversal robust.
    """
    match = re.match(r"L(\d+)", node_id)
    if not match:
        return 0
    return int(match.group(1))


@dataclass
class PlotHelper:
    """
    Stores the source code associated with a plot helper.

    Parameters
    ----------
    label:
        A human readable identifier, typically the relative path of the script.
    source:
        The full source text.
    path:
        The filesystem path where the helper resides.
    status:
        Optional execution status (e.g., ``ok`` or ``failed``) carried along in prompts.
    error:
        When a helper failed during generation, the captured error message.
    """

    label: str
    source: str
    path: Path
    status: str = "ok"
    error: Optional[str] = None

    def copy_with_source(self, new_source: str) -> "PlotHelper":
        """Return a shallow copy updated with ``new_source``."""
        return PlotHelper(
            label=self.label,
            source=new_source,
            path=self.path,
            status=self.status,
            error=self.error,
        )


@dataclass
class PlotImage:
    """Stores base64-encoded plot artefacts for prompt inclusion."""

    label: str
    data_url: str
    description: Optional[str] = None


@dataclass
class DatasetBundle:
    """Container for dataset-specific artefacts."""

    dataset_id: str
    base_path: Path
    caption: Dict[str, Any]
    helpers: Dict[str, PlotHelper]
    images: Dict[str, PlotImage]


@dataclass
class NodeState:
    """
    Captures the state of a node within the PCT traversal.
    """

    node_id: str
    dataset_id: str
    caption: Dict[str, Any]
    plot_helpers: Dict[str, PlotHelper]
    parent: Optional["NodeState"] = None
    reason: Optional[str] = None
    response_payload: Dict[str, Any] = field(default_factory=dict)
    children: List["NodeState"] = field(default_factory=list)
    prompt_history: List[str] = field(default_factory=list)
    response_history: List[Dict[str, Any]] = field(default_factory=list)
    level: int = field(init=False)
    latest_prompt: Optional[str] = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.level = _infer_level_from_node_id(self.node_id)


@dataclass
class DiffResult:
    """
    Normalises the raw JSON response emitted by the LLM.
    """

    raw: Dict[str, Any]

    @property
    def target_node(self) -> Optional[str]:
        value = self.raw.get("target_node")
        if isinstance(value, str) and value.lower() != "null":
            return value
        return None

    @property
    def caption_changes(self) -> List[Dict[str, Any]]:
        candidates = [
            self.raw.get("caption_change"),
            self.raw.get("caption_changes"),
        ]
        for entry in candidates:
            if isinstance(entry, list):
                return entry
        return []

    @property
    def plot_diffs(self) -> List[Dict[str, Any]]:
        candidates = [
            self.raw.get("plot_diffs"),
            self.raw.get("plot_diff"),
        ]
        for entry in candidates:
            if isinstance(entry, list):
                return entry
        return []

    @property
    def node_payload(self) -> Dict[str, Any]:
        value = self.raw.get("node")
        if isinstance(value, dict):
            return value
        return {}

    @property
    def reason(self) -> str:
        text = self.raw.get("reason")
        if isinstance(text, str):
            return text
        return ""


@dataclass
class BackgroundArtifacts:
    """
    Bundles artefacts (caption, templates, CSV previews) that enrich prompts.
    """

    caption_text: Optional[str] = None
    agent_template: Optional[str] = None
    csv_preview: Optional[str] = None
    caption_json_source: Optional[Dict[str, Any]] = None


# --------------------------------------------------------------------------- #
# Utility helpers
# --------------------------------------------------------------------------- #


def _parse_path_tokens(path: str) -> List[str]:
    """
    Split a dotted path (``selection_rules[0].rule``) into tokens.
    """
    tokens: List[str] = []
    scanner = re.finditer(r"([^\.\[\]]+)|\[(\d+)\]", path)
    for match in scanner:
        if match.group(1) is not None:
            tokens.append(match.group(1))
        else:
            tokens.append(int(match.group(2)))  # type: ignore
    return tokens


def _set_deep_value(payload: Dict[str, Any], dotted_path: str, new_value: Any) -> None:
    """
    Apply a value to a nested dict/list structure given a dotted path.
    """
    tokens = _parse_path_tokens(dotted_path)
    if not tokens:
        raise ValueError("Empty path provided for caption change.")

    cursor: Any = payload
    for token in tokens[:-1]:
        if isinstance(token, int):
            if not isinstance(cursor, list) or token >= len(cursor):
                raise KeyError(f"List index {token} missing in path '{dotted_path}'.")
            cursor = cursor[token]
        else:
            if token not in cursor:
                raise KeyError(f"Key '{token}' missing in path '{dotted_path}'.")
            cursor = cursor[token]

    last_token = tokens[-1]
    if isinstance(last_token, int):
        if not isinstance(cursor, list) or last_token >= len(cursor):
            raise KeyError(f"List index {last_token} missing in path '{dotted_path}'.")
        cursor[last_token] = new_value
    else:
        if not isinstance(cursor, dict):
            raise TypeError(f"Cannot assign key '{last_token}' within non-dict path.")
        cursor[last_token] = new_value


def _apply_unified_diff(original: str, diff_lines: Sequence[str]) -> str:
    """
    Apply a unified diff (provided as a sequence of lines) onto ``original`` text.
    """
    if not diff_lines:
        return original

    orig_lines = original.splitlines(keepends=True)
    patched: List[str] = []
    idx = 0

    i = 0
    while i < len(diff_lines):
        line = diff_lines[i]
        if line.startswith("---") or line.startswith("+++") or not line:
            i += 1
            continue
        if not line.startswith("@@"):
            raise ValueError(f"Malformed diff header: {line}")

        header = line
        match = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)", header)
        if not match:
            raise ValueError(f"Cannot parse diff hunk header: {header}")
        target_index = int(match.group(1)) - 1

        if target_index < 0:
            target_index = 0

        patched.extend(orig_lines[idx:min(target_index, len(orig_lines))])
        idx = min(target_index, len(orig_lines))
        i += 1

        while i < len(diff_lines) and not diff_lines[i].startswith("@@"):
            chunk_line = diff_lines[i]
            if not chunk_line:
                i += 1
                continue
            marker = chunk_line[0]
            payload = chunk_line[1:]
            if marker == " ":
                if idx < len(orig_lines):
                    patched.append(orig_lines[idx])
                    idx += 1
                i += 1
            elif marker == "-":
                if idx < len(orig_lines):
                    idx += 1
                i += 1
            elif marker == "+":
                if not payload.endswith("\n"):
                    payload += "\n"
                patched.append(payload)
                i += 1
            else:
                raise ValueError(f"Unknown diff marker '{marker}' in line '{chunk_line}'.")

    patched.extend(orig_lines[idx:])
    return "".join(patched)


def _ensure_lines(value: Any) -> List[str]:
    """
    Normalise the diff representation into a list of strings.
    """
    if isinstance(value, str):
        return value.splitlines()
    if isinstance(value, Iterable):
        return [str(item) for item in value]
    raise TypeError("Diff payload must be a string or iterable of strings.")


def _format_code_block(language: str, content: str) -> str:
    """Wrap content inside a fenced code block."""
    stripped = content.rstrip("\n")
    return f"```{language}\n{stripped}\n```"


def _replace_placeholder(text: str, placeholder: str, value: str) -> str:
    """Replace placeholder text when it is present."""
    if placeholder in text:
        return text.replace(placeholder, value)
    return text


# --------------------------------------------------------------------------- #
# Core manager
# --------------------------------------------------------------------------- #


class PCTreeManager:
    """
    Breadth-first orchestrator for the Plot Critique Tree.
    """

    def __init__(
        self,
        project_root: Path,
        llm_api: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> None:
        self.project_root = project_root
        self.llm_api = llm_api
        self.instruction_documents = self._load_instruction_documents()
        self.background = self._load_background()
        self.dataset_bundles: Dict[str, DatasetBundle] = {}
        self.default_dataset_id = "testdata"
        default_dataset_path = self.project_root / self.default_dataset_id
        if default_dataset_path.exists():
            self.dataset_bundles[self.default_dataset_id] = self._load_dataset_bundle(
                self.default_dataset_id, default_dataset_path
            )
        self._queue: Deque[NodeState] = deque()
        self._node_index: Dict[str, Dict[str, NodeState]] = {}

    # ---------------------- loading routines -------------------------------- #

    def _load_instruction_documents(self) -> Dict[int, str]:
        documents: Dict[int, str] = {}
        for level in range(5):
            path = self.project_root / f"pct_L{level}.txt"
            if path.exists():
                documents[level] = path.read_text(encoding="utf-8")
        return documents

    def _load_background(self) -> BackgroundArtifacts:
        caption_text_path = self.project_root / "testdata" / "caption.txt"
        template_path = self.project_root / "agents" / "templates" / "tmp.txt"
        csv_preview_path = self.project_root / "testdata" / "preview.csv"

        artifacts = BackgroundArtifacts()
        if caption_text_path.exists():
            artifacts.caption_text = caption_text_path.read_text(encoding="utf-8")
        if template_path.exists():
            artifacts.agent_template = template_path.read_text(encoding="utf-8")
        if csv_preview_path.exists():
            artifacts.csv_preview = csv_preview_path.read_text(encoding="utf-8")
        return artifacts

    def _load_dataset_bundle(self, dataset_id: str, dataset_path: Path) -> DatasetBundle:
        dataset_path = dataset_path.resolve()
        caption_path = dataset_path / "caption_output.json"
        if caption_path.exists():
            caption = json.loads(caption_path.read_text(encoding="utf-8"))
            if not self.background.caption_json_source:
                self.background.caption_json_source = deepcopy(caption)
        else:
            caption = {}

        helpers: Dict[str, PlotHelper] = {}
        for helper_path in dataset_path.rglob("*.py"):
            if "__pycache__" in helper_path.parts:
                continue
            rel = helper_path.relative_to(dataset_path).as_posix()
            helpers[rel] = PlotHelper(
                label=rel,
                source=helper_path.read_text(encoding="utf-8"),
                path=helper_path,
            )

        images: Dict[str, PlotImage] = {}
        for image_path in dataset_path.rglob("*.png"):
            if "__pycache__" in image_path.parts:
                continue
            rel = image_path.relative_to(dataset_path).as_posix()
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            data_url = f"data:image/png;base64,{encoded}"
            images[rel] = PlotImage(label=rel, data_url=data_url)

        return DatasetBundle(
            dataset_id=dataset_id,
            base_path=dataset_path,
            caption=caption,
            helpers=helpers,
            images=images,
        )

    def _ensure_dataset_bundle(self, dataset_id: str, dataset_path: Optional[Path] = None) -> DatasetBundle:
        if dataset_id in self.dataset_bundles:
            return self.dataset_bundles[dataset_id]
        if dataset_path is None:
            dataset_path = self.project_root / dataset_id
        bundle = self._load_dataset_bundle(dataset_id, dataset_path)
        self.dataset_bundles[dataset_id] = bundle
        return bundle

    def _resolve_dataset_path(self, dataset_id: str) -> Path:
        if dataset_id in self.dataset_bundles:
            return self.dataset_bundles[dataset_id].base_path
        candidate = self.project_root / dataset_id
        if candidate.exists():
            return candidate
        fallback = self.project_root / self.default_dataset_id
        if fallback.exists():
            return fallback
        raise FileNotFoundError(f"Dataset path not found for '{dataset_id}'.")

    def _clone_bundle_caption(self, bundle: DatasetBundle) -> Dict[str, Any]:
        return deepcopy(bundle.caption)

    def _clone_bundle_helpers(self, bundle: DatasetBundle) -> Dict[str, PlotHelper]:
        return {label: helper.copy_with_source(helper.source) for label, helper in bundle.helpers.items()}

    def _resolve_helper_path(self, dataset_id: str, label: str) -> Path:
        """
        Resolve a helper label into an absolute filesystem path within the dataset.
        """
        dataset_root = self._resolve_dataset_path(dataset_id).resolve()
        label_path = Path(label)
        if label_path.is_absolute():
            return label_path.resolve()
        candidate = (dataset_root / label_path).resolve()
        try:
            candidate.relative_to(dataset_root)
        except ValueError as exc:  # pragma: no cover - defensive path validation
            raise ValueError(f"Helper path '{label}' escapes dataset directory '{dataset_root}'.") from exc
        return candidate

    def write_node_to_disk(self, node: NodeState) -> None:
        """
        Persist the caption JSON and helper sources of ``node`` to its dataset directory.
        """
        dataset_path = self._resolve_dataset_path(node.dataset_id)
        caption_path = dataset_path / "caption_output.json"
        caption_path.parent.mkdir(parents=True, exist_ok=True)
        caption_path.write_text(json.dumps(node.caption, ensure_ascii=False, indent=2), encoding="utf-8")

        for helper in node.plot_helpers.values():
            helper_path = helper.path
            if not helper_path.is_absolute():
                helper_path = (dataset_path / helper.label).resolve()
            helper_path.parent.mkdir(parents=True, exist_ok=True)
            helper_path.write_text(helper.source, encoding="utf-8")

    # ---------------------- prompt assembly --------------------------------- #

    def build_prompt(self, node: NodeState) -> str:
        doc = self.instruction_documents.get(node.level, "")
        doc = _replace_placeholder(doc, "L几", f"L{node.level}")
        doc = _replace_placeholder(doc, "当前节点：{}", f"当前节点：{node.node_id}")
        doc = doc.replace("{图片(base64)}", "")
        doc = doc.replace("{图片 (base64)}", "")

        parent_block = self._format_parent_info(node)
        child_block = self._format_child_info(node)

        doc, parent_embedded = self._embed_section(
            doc,
            parent_block,
            [
                "{父节点信息：{修改的具体内容和 path} 和 reason}",
                "{父亲节点信息：{caption_change修改的具体内容和path}和reason}",
                "{父节点信息：{caption_change 修改的具体内容和 path} 和 reason}",
                "1. **父节点（L1）信息**，若无则为 `null`：\n   ```\n   {\n       \"node_id\": \"...\",\n       \"diff_summary\": {\n           \"caption\": [\"@@ ...\", \"- ...\", \"+ ...\"],     # 父节点 -> 当前节点 的 caption diff\n           \"plot\": [\n               {\n                   \"path\": \".../plot.py\",\n                   \"diff\": [\"@@ ...\", \"- ...\", \"+ ...\"]\n               },\n               ...\n           ]\n       }\n   }\n   ```",
            ],
        )
        doc, child_embedded = self._embed_section(
            doc,
            child_block,
            [
                "{子节点信息们：{修改的具体内容和 path} 和 reason}",
                "{子节点信息们：{caption_change修改的具体内容和path}和reason}",
                "{子节点信息：{修改的具体内容和 path} 和 reason}",
                "2. **子节点（L3）数组**：\n   ```\n   {\n       \"node_id\": \"L3-xxx\",\n       \"diff_summary\": {\n           \"caption\": [\"@@ ...\", \"- ...\", \"+ ...\"],\n           \"plot\": [\n               {\n                   \"path\": \".../plot.py\",\n                   \"diff\": [\"@@ ...\", \"- ...\", \"+ ...\"]\n               },\n               ...\n           ]\n       }\n   }\n   ```",
            ],
        )
        if parent_block and not parent_embedded:
            doc, parent_embedded = self._embed_code_block(doc, "**父节点", parent_block)

        if child_block and not child_embedded:
            doc, child_embedded = self._embed_code_block(doc, "**子节点", child_block)

        doc = doc.replace("{父节点信息 / 子节点信息：帮助你理解树上已有的修改；\n  {父节点信息：{修改的具体内容和 path} 和 reason}\n  {子节点信息们：{修改的具体内容和 path} 和 reason}}", "")

        sections: List[str] = []
        if doc:
            sections.append(doc.strip())

        if parent_block and not parent_embedded:
            sections.append(parent_block)

        if child_block and not child_embedded:
            sections.append(child_block)

        context = self._format_context(node)
        if context:
            sections.append(context)

        caption_text = json.dumps(node.caption, ensure_ascii=False, indent=2)
        sections.append("当前 caption_output.json：\n" + _format_code_block("json", caption_text))

        plot_section = self._format_plot_helpers(node)
        if plot_section:
            sections.append(plot_section)

        image_section = self._format_plot_images(node)
        if image_section:
            sections.append(image_section)

        background = self._format_background()
        if background:
            sections.append(background)

        prompt_text = "\n\n".join(sections).strip()
        node.prompt_history.append(prompt_text)
        node.latest_prompt = prompt_text
        return prompt_text

    def _format_context(self, node: NodeState) -> str:
        trail: List[str] = []
        cursor: Optional[NodeState] = node
        while cursor is not None:
            trail.append(cursor.node_id)
            cursor = cursor.parent
        trail_text = " → ".join(reversed(trail))

        lines = [f"树路径：{trail_text}"]

        if node.reason:
            lines.append(f"当前节点理由：{node.reason}")

        payload = node.response_payload
        if payload:
            if payload.get("caption_change"):
                lines.append(f"最近 caption 修改项：{len(payload['caption_change'])}")
            if payload.get("plot_diffs"):
                lines.append(f"最近 plot diff 数量：{len(payload['plot_diffs'])}")

        if len(lines) == 1:
            return lines[0]

        return "\n".join(lines)

    def _format_plot_helpers(self, node: NodeState) -> str:
        if not node.plot_helpers:
            return ""

        parts: List[str] = ["当前 plot_helpers："]
        for helper in node.plot_helpers.values():
            header = f"- {helper.label}（status: {helper.status})"
            parts.append(header)
            if helper.error:
                parts.append(f"  error: {helper.error}")
            parts.append(_format_code_block("python", helper.source))
        return "\n".join(parts)

    def _format_plot_images(self, node: NodeState) -> str:
        images = self._collect_images(node)
        if not images:
            return ""
        parts: List[str] = ["当前 plot 图像（base64 data URL）："]
        for image in images:
            parts.append(f"- {image.label}")
            parts.append(_format_code_block("text", image.data_url))
        return "\n".join(parts)

    def _format_parent_info(self, node: NodeState) -> str:
        if node.parent is None:
            return "父节点信息：\nnull"

        payload = node.response_payload or {}
        section: Dict[str, Any] = {
            "node_id": node.parent.node_id,
            "diff_summary": self._build_diff_summary(payload),
        }
        reason = payload.get("reason") or node.reason
        if reason:
            section["reason"] = reason
        summary_json = json.dumps(section, ensure_ascii=False, indent=2)
        return "父节点信息：\n" + _format_code_block("json", summary_json)

    def _format_child_info(self, node: NodeState) -> str:
        if not node.children:
            return "子节点信息：\n[]"

        entries: List[Dict[str, Any]] = []
        for child in node.children:
            payload = child.response_payload or {}
            entry: Dict[str, Any] = {
                "node_id": child.node_id,
                "diff_summary": self._build_diff_summary(payload),
            }
            reason = payload.get("reason") or child.reason
            if reason:
                entry["reason"] = reason
            status = payload.get("status")
            if status:
                entry["status"] = status
            entries.append(entry)

        summary_json = json.dumps(entries, ensure_ascii=False, indent=2)
        return "子节点信息：\n" + _format_code_block("json", summary_json)

    def _format_background(self) -> str:
        fragments: List[str] = []
        if self.background.caption_text:
            fragments.append(
                "caption.txt 原文：\n" + _format_code_block("text", self.background.caption_text)
            )
        if self.background.agent_template:
            fragments.append(
                "caption agent 模板：\n" + _format_code_block("jinja", self.background.agent_template)
            )
        if self.background.csv_preview:
            fragments.append(
                "CSV 预览：\n" + _format_code_block("text", self.background.csv_preview)
            )
        return "\n\n".join(fragments)

    def _collect_images(self, node: NodeState) -> List[PlotImage]:
        """
        Gather plot artefact images for the active node.
        """
        bundle = self._ensure_dataset_bundle(node.dataset_id)
        return list(bundle.images.values())

    def _build_diff_summary(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {"caption": [], "plot": []}
        caption_changes = payload.get("caption_change")
        if isinstance(caption_changes, list):
            summary["caption"] = self._render_caption_diff(caption_changes)
        plot_diffs = payload.get("plot_diffs")
        if isinstance(plot_diffs, list):
            rendered_plots: List[Dict[str, Any]] = []
            for diff_item in plot_diffs:
                path = diff_item.get("path")
                if not isinstance(path, str):
                    continue
                diff_lines = _ensure_lines(diff_item.get("diff", []))
                rendered_plots.append({"path": path, "diff": diff_lines})
            summary["plot"] = rendered_plots
        return summary

    def _render_caption_diff(self, changes: List[Dict[str, Any]]) -> List[str]:
        rendered: List[str] = []
        for change in changes:
            path = change.get("path")
            if not isinstance(path, str):
                continue
            if "new_value" in change:
                value_repr = json.dumps(change.get("new_value"), ensure_ascii=False)
                rendered.append(f"+ {path} = {value_repr}")
            elif "old_value" in change:
                value_repr = json.dumps(change.get("old_value"), ensure_ascii=False)
                rendered.append(f"- {path} = {value_repr}")
            else:
                rendered.append(path)
        return rendered

    def _embed_section(
        self,
        doc: str,
        block: str,
        placeholders: Sequence[str],
    ) -> Tuple[str, bool]:
        if not block:
            return doc, False
        for placeholder in placeholders:
            if placeholder and placeholder in doc:
                new_doc = doc.replace(placeholder, block)
                return new_doc, True
        return doc, False

    def _embed_code_block(self, doc: str, marker: str, source_block: str) -> Tuple[str, bool]:
        """
        Replace the templated code block following ``marker`` with the rendered block.
        """
        if not source_block:
            return doc, False

        idx = doc.find(marker)
        if idx == -1:
            return doc, False

        start = doc.find("```", idx)
        if start == -1:
            return doc, False

        end = doc.find("```", start + 3)
        if end == -1:
            return doc, False

        indent_start = doc.rfind("\n", idx, start)
        indent = doc[indent_start + 1:start] if indent_start != -1 else ""

        lines = source_block.splitlines()
        if lines and not lines[0].startswith("```"):
            lines = lines[1:]
        if not lines:
            return doc, False

        indented = "\n".join((indent + line if line else line) for line in lines)
        new_doc = doc[:start] + indented + doc[end + 3 :]
        return new_doc, True

    def _register_node(self, node: NodeState) -> None:
        """
        Track node by id for downstream inspection and multi-branch traversal.
        """
        per_dataset = self._node_index.setdefault(node.dataset_id, {})
        per_dataset[node.node_id] = node

    def get_nodes_by_level(self, dataset_id: Optional[str] = None) -> Dict[int, List[NodeState]]:
        """
        Collect all known nodes grouped by level.
        """
        level_map: Dict[int, List[NodeState]] = {}
        datasets = (
            [self._node_index.get(dataset_id, {})]
            if dataset_id is not None
            else self._node_index.values()
        )
        for dataset_nodes in datasets:
            for node in dataset_nodes.values():
                level_map.setdefault(node.level, []).append(node)
        return level_map

    def get_node(self, node_id: str, dataset_id: Optional[str] = None) -> Optional[NodeState]:
        """
        Retrieve a node by id if it exists.
        """
        if dataset_id is not None:
            return self._node_index.get(dataset_id, {}).get(node_id)

        matches: List[NodeState] = []
        for dataset_nodes in self._node_index.values():
            if node_id in dataset_nodes:
                matches.append(dataset_nodes[node_id])

        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"Node id '{node_id}' exists in multiple datasets; specify dataset_id.")

    # ---------------------- BFS traversal ----------------------------------- #

    def initialise(
        self,
        root_id: str = "L0-root",
        *,
        dataset_id: Optional[str] = None,
        dataset_path: Optional[Path] = None,
    ) -> None:
        """Seed the queue with the root node."""
        if dataset_id is None:
            dataset_id = self.default_dataset_id

        bundle = self._ensure_dataset_bundle(
            dataset_id,
            dataset_path if dataset_path is not None else self._resolve_dataset_path(dataset_id),
        )
        root_state = NodeState(
            node_id=root_id,
            dataset_id=dataset_id,
            caption=self._clone_bundle_caption(bundle),
            plot_helpers=self._clone_bundle_helpers(bundle),
        )
        self._queue.clear()
        self._queue.append(root_state)
        self._active_images: List[PlotImage] = []
        self._node_index = {}
        self._register_node(root_state)

    def enqueue_dataset_root(
        self,
        dataset_id: str,
        *,
        root_id: Optional[str] = None,
        dataset_path: Optional[Path] = None,
    ) -> NodeState:
        """Add a dataset-specific root node to the queue without resetting existing state."""
        if root_id is None:
            root_id = f"L0-{dataset_id}"

        if dataset_id in self._node_index and root_id in self._node_index[dataset_id]:
            raise ValueError(f"Node '{root_id}' already exists for dataset '{dataset_id}'.")

        bundle = self._ensure_dataset_bundle(
            dataset_id,
            dataset_path if dataset_path is not None else self._resolve_dataset_path(dataset_id),
        )
        state = NodeState(
            node_id=root_id,
            dataset_id=dataset_id,
            caption=self._clone_bundle_caption(bundle),
            plot_helpers=self._clone_bundle_helpers(bundle),
        )
        self._queue.append(state)
        self._register_node(state)
        return state

    def next_prompt(self) -> Optional[str]:
        """
        Pop the next node from the queue and return its prompt.
        """
        if not self._queue:
            return None
        self._active_node = self._queue.popleft()
        # Collect images relevant to this node for downstream API calls.
        self._active_images = self._collect_images(self._active_node)
        return self.build_prompt(self._active_node)

    def submit_response(self, response: Dict[str, Any]) -> Optional[NodeState]:
        """
        Apply the model response to the active node and enqueue the child.
        """
        if not hasattr(self, "_active_node") or self._active_node is None:
            raise RuntimeError("No active node. Call next_prompt() before submit_response().")

        node = self._active_node
        diff = DiffResult(response)
        node.response_payload = diff.raw
        node.response_history.append(diff.raw)
        child = self._apply_diff(node, diff)
        self._active_node = None
        if child:
            self._queue.append(child)
        return child

    def get_active_images(self) -> List[Dict[str, str]]:
        """
        Return a serialisable view of active images for API consumption.
        """
        images: List[Dict[str, str]] = []
        for image in getattr(self, "_active_images", []):
            images.append({"label": image.label, "data_url": image.data_url})
        return images

    def run(self, max_rounds: int = 10) -> None:
        """
        Convenience loop when ``llm_api`` is supplied.
        """
        if self.llm_api is None:
            raise RuntimeError("llm_api is not configured; use next_prompt()/submit_response() instead.")

        rounds = 0
        while rounds < max_rounds:
            prompt = self.next_prompt()
            if prompt is None:
                break
            result = self.llm_api(prompt)
            self.submit_response(result)
            rounds += 1

    # ---------------------- diff application -------------------------------- #

    def _apply_diff(self, parent: NodeState, diff: DiffResult) -> Optional[NodeState]:
        """
        Create a child node by applying the diff onto the parent's artefacts.
        """
        target_node = diff.target_node
        if not target_node:
            parent.reason = diff.reason or parent.reason
            parent.response_payload = diff.raw
            return None

        child_caption = deepcopy(parent.caption)
        for change in diff.caption_changes:
            path = change.get("path")
            if not isinstance(path, str):
                raise TypeError("caption_change entries must carry a string 'path'.")
            new_value = change.get("new_value")
            _set_deep_value(child_caption, path, new_value)

        child_helpers = {}
        for key, helper in parent.plot_helpers.items():
            child_helpers[key] = helper.copy_with_source(helper.source)

        for patch in diff.plot_diffs:
            path = patch.get("path")
            diff_payload = patch.get("diff")
            if not isinstance(path, str):
                raise TypeError("Each plot diff must contain a 'path' string.")
            helper = child_helpers.get(path)
            if helper is None:
                resolved_path = self._resolve_helper_path(parent.dataset_id, path)
                helper = PlotHelper(label=path, source="", path=resolved_path)
            new_source = _apply_unified_diff(helper.source, _ensure_lines(diff_payload))
            child_helpers[path] = helper.copy_with_source(new_source)

        child = NodeState(
            node_id=target_node,
            dataset_id=parent.dataset_id,
            caption=child_caption,
            plot_helpers=child_helpers,
            parent=parent,
            reason=diff.reason,
            response_payload=diff.raw,
        )
        parent.children.append(child)
        self._register_node(child)
        return child


# --------------------------------------------------------------------------- #
# Convenience factory
# --------------------------------------------------------------------------- #


def create_default_manager(
    project_root: Path,
    llm_api: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> PCTreeManager:
    """
    Helper to build a manager, seed the queue with the default root,
    and return the ready-to-use instance.
    """
    manager = PCTreeManager(project_root=project_root, llm_api=llm_api)
    dataset_paths = sorted(
        [
            path
            for path in project_root.iterdir()
            if path.is_dir() and path.name.startswith("testdata")
        ],
        key=lambda path: (0 if path.name == "testdata" else 1, path.name),
    )

    if dataset_paths:
        primary_path = dataset_paths[0]
        primary_id = primary_path.name
        manager.default_dataset_id = primary_id
        manager.initialise(dataset_id=primary_id, dataset_path=primary_path)
        for extra_path in dataset_paths[1:]:
            manager.enqueue_dataset_root(
                extra_path.name,
                dataset_path=extra_path,
            )
    else:
        manager.initialise()
    return manager


def create_manager_with_llm(
    project_root: Path,
    *,
    env_path: Path,
    **llm_kwargs: Any,
) -> PCTreeManager:
    """
    Helper that wires ``llm_api`` using :mod:`llm_api.make_json_caller`.
    """
    from llm_api import make_json_caller

    llm = make_json_caller(env_path=env_path, **llm_kwargs)
    return create_default_manager(project_root=project_root, llm_api=llm)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    manager = create_default_manager(root)
    prompt = manager.next_prompt()
    import sys

    if prompt is not None:
        sys.stdout.buffer.write(prompt.encode("utf-8"))
