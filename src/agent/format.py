"""State data to prompt-text formatters for the legal workflow.

所有把 state 中的结构化数据渲染成提示词文本的逻辑集中在这里：
agents.py 只负责组装 agent，workflow.py 只负责编排节点。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.agent.case_detail import Factor


def filter_judgment_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """把一条检索到的裁判文书裁剪成需要展示和引用的字段。"""
    metadata = record.get("metadata") or {}
    tags = metadata.get("tags") or []
    return {
        "案例编号": record.get("id") or "",
        "案件名称": metadata.get("case_name") or "",
        "案由": metadata.get("cause") or "",
        "裁判结果": metadata.get("judgment_result") or "",
        "标签": "、".join(str(tag) for tag in tags) if isinstance(tags, list) else str(tags),
        "案情摘要": record.get("document") or "",
    }


def format_retrieval_factors(factors: dict[str, Factor]) -> str:
    """Render confirmed factor answers for the retrieval-profile prompt."""
    blocks: list[str] = []
    for keyword, factor in factors.items():
        answer = str(factor.get("answer") or "").strip()
        if not answer:
            continue

        lines = [f"### {keyword}"]
        description = str(factor.get("description") or "").strip()
        if description:
            lines.append(f"- 要素说明：{description}")
        lines.append(f"- 已知回答：{answer}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) or "（暂无已收集的要素回答）"