"""Shared helpers for handling LangChain messages in agent nodes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage


def message_text(content: Any) -> str:
    """Flatten a message content value into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            item
            if isinstance(item, str)
            else item.get("text", "")
            if isinstance(item, dict)
            else ""
            for item in content
        ]
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def latest_ai_message(messages: list[AnyMessage] | None) -> AIMessage | None:
    """Return the latest final AI message: no tool calls and non-empty text."""
    for message in reversed(messages or []):
        if isinstance(message, AIMessage) and not message.tool_calls:
            if message_text(message.content):
                return message
    return None


def latest_ai_text(messages: list[AnyMessage] | None) -> str | None:
    """Return the text of the latest final AI message."""
    reply = latest_ai_message(messages)
    return message_text(reply.content) if reply is not None else None


def normalize_string_list(
    values: Sequence[Any],
    *,
    allowed_values: set[str] | None = None,
    excluded_values: set[str] | None = None,
    max_count: int | None = None,
) -> list[str]:
    """Strip, deduplicate, filter, and truncate a sequence of strings."""
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_value in values:
        value = str(raw_value or "").strip()
        if not value or value in seen:
            continue
        if allowed_values is not None and value not in allowed_values:
            continue
        if excluded_values is not None and value in excluded_values:
            continue
        if max_count is not None and len(normalized) >= max_count:
            break
        seen.add(value)
        normalized.append(value)
    return normalized
