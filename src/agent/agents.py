"""Scenario-specific agent factories for the legal consultation workflow."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallRequest, wrap_tool_call
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agent.case_detail import Factor, Intent
from src.agent.format import format_retrieval_factors
from src.agent.prompts import (
    CAUSE_ANALYSIS_SYSTEM_PROMPT,
    CASE_ANALYSIS_SYSTEM_PROMPT,
    CASE_RETRIEVAL_PROFILE_SYSTEM_PROMPT,
    CASE_SEARCH_RESULT_SYSTEM_PROMPT,
    COMPREHENSIVE_ANALYSIS_SYSTEM_PROMPT,
    CORE_FACTOR_ASK_SYSTEM_PROMPT,
    CORE_FACTOR_SYSTEM_PROMPT,
    DEFAULT_CHAT_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    LAW_QUERY_SYSTEM_PROMPT,
)
from src.agent.schemas import (
    CaseRetrievalProfile,
    build_cause_analysis_schema,
    build_core_factor_schema,
)
from src.config import config
from src.llm import LLMScenario, get_chat_model
from src.logger import get_logger
from src.retriever.crime_db_retriever import crime_db_retriever


logger = get_logger(__name__)

class IntentDecision(BaseModel):
    intent: Intent


@lru_cache(maxsize=1)
def get_intent_agent():
    """Return the structured-output agent used for intent recognition."""
    return create_agent(
        model=get_chat_model(LLMScenario.INTENT),
        system_prompt=INTENT_SYSTEM_PROMPT,
        response_format=ToolStrategy(schema=IntentDecision),
        name="intent_agent",
    )


@lru_cache(maxsize=1)
def get_default_chat_agent():
    """Return the tool-free agent used for ordinary conversation."""
    return create_agent(
        model=get_chat_model(LLMScenario.DEFAULT),
        tools=[],
        system_prompt=DEFAULT_CHAT_SYSTEM_PROMPT,
        name="default_chat_agent",
    )


def _format_supported_causes(crimes: Sequence[dict[str, Any]]) -> str:
    """Render supported causes and their constituent factors for the prompt."""
    blocks: list[str] = []
    for crime in crimes:
        name = crime.get("name") or ""
        article = crime.get("article") or ""
        header = f"### {name}（{article}）" if article else f"### {name}"
        lines = [header]
        constitution = (crime.get("constitution") or "").strip()
        non_constitution = (crime.get("non_constitution") or "").strip()
        if constitution:
            lines.append(f"- 构成：{constitution}")
        if non_constitution:
            lines.append(f"- 不构成：{non_constitution}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


@lru_cache(maxsize=1)
def get_cause_analysis_agent():
    """Return the structured-output agent used for cause recognition."""
    crimes = crime_db_retriever.get_all_crime()
    system_prompt = CAUSE_ANALYSIS_SYSTEM_PROMPT.format(
        supported_causes=_format_supported_causes(crimes)
    )
    return create_agent(
        model=get_chat_model(LLMScenario.CAUSE_ANALYSIS),
        system_prompt=system_prompt,
        response_format=ToolStrategy(
            schema=build_cause_analysis_schema(
                [crime["name"] for crime in crimes]
            )
        ),
        name="cause_analysis_agent",
    )


def _format_core_factors(factors: Sequence[tuple[str, str]]) -> str:
    """Render the core-factor names and explanations for the prompt."""
    blocks: list[str] = []
    for keyword, question in factors:
        lines = [f"### {keyword}"]
        question = (question or "").strip()
        if question:
            lines.append(f"- 解释：{question}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _format_partial_core_factors(
    factors: Sequence[tuple[str, str, str, str]],
) -> str:
    """Render partially answered factors with their answers and open points."""
    blocks: list[str] = []
    for keyword, question, answer, reason in factors:
        lines = [f"### {keyword}"]
        question = (question or "").strip()
        answer = (answer or "").strip()
        reason = (reason or "").strip()
        if question:
            lines.append(f"- 解释：{question}")
        lines.append(f"- 当前已收集到的回答：{answer or '暂无明确回答'}")
        if reason:
            lines.append(f"- 上一轮询问进展和「尚不明确之处」：{reason}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def get_core_factor_agent(
    cause_name: str,
    missing_factors: tuple[tuple[str, str], ...],
    partial_factors: tuple[tuple[str, str, str, str], ...],
):
    """Return the agent that marks each core factor's status."""
    needed_keywords = []
    for f in missing_factors:
        needed_keywords.append(f[0])
    for f in partial_factors:
        needed_keywords.append(f[0])

    system_prompt = CORE_FACTOR_SYSTEM_PROMPT.format(
        cause_name=cause_name,
        missing_factors=_format_core_factors(missing_factors) or "（无）",
        partial_factors=_format_partial_core_factors(partial_factors) or "（无）",
    )
    return create_agent(
        model=get_chat_model(LLMScenario.EXTRACT_CORE_FACTORS),
        system_prompt=system_prompt,
        response_format=ToolStrategy(
            schema=build_core_factor_schema(needed_keywords)
        ),
        name="core_factor_agent",
    )


def get_core_factor_ask_agent(
    cause_name: str,
    missing_factors: tuple[tuple[str, str], ...],
    partial_factors: tuple[tuple[str, str, str, str], ...],
):
    """Return the agent that asks the user for the still-missing factors.

    Not cached: the factor descriptions embed the partial answers known so far,
    so the prompt changes on every turn.
    """
    system_prompt = CORE_FACTOR_ASK_SYSTEM_PROMPT.format(
        cause_name=cause_name,
        missing_factors=_format_core_factors(missing_factors) or "（无）",
        partial_factors=_format_partial_core_factors(partial_factors) or "（无）",
    )
    return create_agent(
        model=get_chat_model(LLMScenario.ASK_MISSING_FACTORS),
        tools=[],
        system_prompt=system_prompt,
        name="core_factor_ask_agent",
    )


def get_case_retrieval_profile_agent(
    cause_name: str,
    preset_tags: Sequence[str],
    factors: dict[str, Factor],
):
    """Build the structured agent that creates semantic and tag queries."""
    system_prompt = CASE_RETRIEVAL_PROFILE_SYSTEM_PROMPT.format(
        cause_name=cause_name,
        factors=format_retrieval_factors(factors),
        preset_tags="、".join(preset_tags) or "（本罪名未配置预设标签）",
        min_tag_count=config.MIN_TAG_COUNT,
        max_tag_count=config.MAX_TAG_COUNT,
        max_custom_tag_count=config.MAX_CUSTOM_TAG_COUNT,
        min_tag_length=config.MIN_TAG_LENGTH,
        max_tag_length=config.MAX_TAG_LENGTH,
    )
    return create_agent(
        model=get_chat_model(LLMScenario.BUILD_CASE_RETRIEVAL_PROFILE),
        system_prompt=system_prompt,
        response_format=ToolStrategy(schema=CaseRetrievalProfile),
        name="case_retrieval_profile_agent",
    )


def get_law_query_agent(tools: Sequence[Any] = ()):
    """Build an agent that may only receive law-query tools."""
    middleware = []
    try:
        from src.debug.debug_middleware import print_tool_call_args
        middleware.append(print_tool_call_args)
    except ImportError:
        pass

    return create_agent(
        model=get_chat_model(LLMScenario.LAW_QUERY),
        tools=list(tools),
        system_prompt=LAW_QUERY_SYSTEM_PROMPT,
        name="law_query_agent",
        middleware=middleware,
    )


def get_case_search_result_agent():
    """Return the tool-free agent that presents retrieved similar cases."""
    return create_agent(
        model=get_chat_model(LLMScenario.CASE_SEARCH),
        system_prompt=CASE_SEARCH_RESULT_SYSTEM_PROMPT,
        name="case_search_result_agent",
    )


def get_comprehensive_analysis_agent(
    cause_name: str,
    factors: dict[str, Factor],
    similar_cases: Sequence[dict[str, Any]],
    tools: Sequence[Any] = (),
):
    """Build the agent that combines factors, statutes, and cases into an analysis."""
    system_prompt = COMPREHENSIVE_ANALYSIS_SYSTEM_PROMPT.format(
        cause_name=cause_name or "未确定",
        factors=format_retrieval_factors(factors),
        similar_cases=json.dumps(similar_cases, ensure_ascii=False, indent=2)
        if similar_cases
        else "（未检索到类案）",
    )
    return create_agent(
        model=get_chat_model(LLMScenario.CASE_ANALYSIS),
        tools=list(tools),
        system_prompt=system_prompt,
        name="comprehensive_analysis_agent",
    )


def get_case_analysis_agent(tools: Sequence[Any] = ()):
    """Build an agent that may receive law and case retrieval tools."""
    return create_agent(
        model=get_chat_model(LLMScenario.CASE_ANALYSIS),
        tools=list(tools),
        system_prompt=CASE_ANALYSIS_SYSTEM_PROMPT,
        name="case_analysis_agent",
    )
