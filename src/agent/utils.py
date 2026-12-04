"""Shared helpers for handling LangChain messages in agent nodes."""

from __future__ import annotations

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
