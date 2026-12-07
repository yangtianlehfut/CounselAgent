"""LangGraph workflow for the legal consultation agent.

Case analysis and case search share a case-detail completion subgraph. The
adapter around that subgraph passes only the conversation messages and
recognized intent, keeping the parent's other state private. Ordinary
conversation uses a tool-free chat agent and bypasses all legal workflows.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Annotated, Any, Sequence, TypedDict, List

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from src.agent.agents import (
    IntentDecision,
    get_case_retrieval_profile_agent,
    get_case_search_result_agent,
    get_comprehensive_analysis_agent,
    get_default_chat_agent,
    get_intent_agent,
    get_law_query_agent,
)
from src.agent.case_detail import CaseDetailStatus, Intent, Factor
from src.agent.prompts import LEGAL_AI_DISCLAIMER, UNSUPPORTED_CAUSE_NOTICE
from src.agent.tools import LAW_QUERY_TOOLS
from src.agent.format import filter_judgment_record
from src.agent.utils import latest_ai_message, normalize_string_list
from src.config import config
from src.logger import get_logger
from src.retriever.judgment_db_retriever import judgment_db_retriever, JudgmentRecord
from src.retriever.crime_db_retriever import crime_db_retriever


logger = get_logger(__name__)


class AgentState(TypedDict, total=False):
    """Shared state passed between workflow nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    rewritten_query: str
    tags: list[str]
    intent: Intent

    case_detail_status: CaseDetailStatus
    cause_name: str
    cause_supported: bool
    factors: dict[str, Factor]
    similar_cases: list[dict[str, Any]]

NodeHandler = Callable[..., dict[str, Any]]


def recognize_intent_node(state: AgentState) -> dict[str, Any]:
    """Recognize the legal workflow or ordinary conversation."""
    logger.debug("recognize_intent_node called")
    agent = get_intent_agent()
    result = agent.invoke({"messages": state.get("messages", [])})
    if isinstance(result, dict):
        decision = result.get("structured_response")
        if isinstance(decision, IntentDecision):
            logger.info("Intent recognized: %s", decision.intent)
            return {"intent": decision.intent}
    logger.warning(
        "Intent agent returned an unexpected result; falling back to default"
    )
    return {"intent": "default"}


def _unsupported_cause_note(state: AgentState) -> str | None:
    """Return the user-facing note for an unsupported cause of action."""
    if state.get("cause_supported") is not False:
        return None
    if state.get("intent") not in {"case_search", "case_analysis"}:
        return None
    cause_name = (state.get("cause_name") or "").strip() or "无法确定的案由"
    return UNSUPPORTED_CAUSE_NOTICE.format(cause_name=cause_name)


def default_chat_node(state: AgentState) -> dict[str, Any]:
    """Reply through a tool-free agent without using any workflow branch."""
    messages = list(state.get("messages", []))
    result = get_default_chat_agent().invoke({"messages": messages})

    result_messages = result.get("messages", [])
    new_messages = result_messages[len(messages) :]
    return {
        "messages": new_messages,
    }


def law_query_node(state: AgentState) -> dict[str, Any]:
    """Answer a law query using an agent restricted to law-search tools."""
    messages = state.get("messages", [])
    result = get_law_query_agent(tools=LAW_QUERY_TOOLS).invoke(
        {"messages": messages}
    )

    result_messages = result.get("messages", [])
    new_messages = result_messages[len(messages) :]
    if not new_messages:
        raise RuntimeError("Law query agent returned no new messages")

    logger.info("Law query agent response generated")
    return {"messages": new_messages}


def case_search_node(state: AgentState) -> dict[str, Any]:
    """Retrieve similar cases and store the filtered records in state."""
    query = state.get("rewritten_query") or ""
    tags = state.get("tags") or []
    cause_name = state.get("cause_name") or ""

    logger.debug(f"Case search hybrid with query: {query}\n tags: {tags}")
    judgments: List[JudgmentRecord] = judgment_db_retriever.query_judgments_hybrid(
        query, cause_name, tags
    )
    logger.debug("Judgments retrieved %s", judgments)

    similar_cases = [filter_judgment_record(record) for record in judgments]
    logger.info("Case search retrieved %s judgments", len(similar_cases))
    return {"similar_cases": similar_cases}


def case_search_result_node(state: AgentState) -> dict[str, Any]:
    """Present the retrieved similar cases as a user-facing answer."""
    similar_cases = state.get("similar_cases") or []
    results_json = json.dumps(similar_cases, ensure_ascii=False, indent=2)

    messages = list(state.get("messages", []))
    messages.append(
        HumanMessage(
            content=(
                "【检索数据】以下是从类案库检索到的候选类案（JSON），"
                "不是用户陈述。请整理成直接给用户阅读的类案检索结果：\n"
                f"{results_json}\n【检索数据结束】"
            )
        )
    )
    result = get_case_search_result_agent().invoke({"messages": messages})

    result_messages = result.get("messages", [])
    new_messages = result_messages[len(messages) :]
    if not new_messages:
        raise RuntimeError("Case search result agent returned no new messages")

    logger.info("Case search result generated for %s judgments", len(similar_cases))
    return {"messages": new_messages}


def comprehensive_analysis_node(state: AgentState) -> dict[str, Any]:
    """Combine statutes, precedents, facts, and answers into an analysis."""
    cause_name = state.get("cause_name") or ""
    factors = state.get("factors") or {}
    similar_cases = state.get("similar_cases") or []

    logger.debug(
        "Comprehensive analysis with cause=%s, factors=%s, similar_cases=%s",
        cause_name,
        list(factors),
        len(similar_cases),
    )
    messages = list(state.get("messages", []))
    result = get_comprehensive_analysis_agent(
        cause_name,
        factors,
        similar_cases,
        tools=LAW_QUERY_TOOLS,
    ).invoke({"messages": messages})

    result_messages = result.get("messages", [])
    new_messages = result_messages[len(messages) :]
    if not new_messages:
        raise RuntimeError("Comprehensive analysis agent returned no new messages")

    logger.info("Comprehensive analysis generated")
    return {"messages": new_messages}


def output_node(state: AgentState) -> dict[str, Any]:
    messages = state.get("messages", [])
    msg = latest_ai_message(messages)

    tail_content = ""
    note = _unsupported_cause_note(state)

    if note:
        tail_content += f"\n\n{note}"
    tail_content += f"\n\n---{LEGAL_AI_DISCLAIMER}"

    if msg:
        msg.content += tail_content
    logger.info("Final response generated")
    return {"messages": messages}


def _route_by_intent(state: AgentState) -> str:
    intent = state.get("intent")
    if intent == "default":
        destination = "default_chat"
    elif intent == "law_query":
        destination = "law_query"
    elif intent in {"case_search", "case_analysis"}:
        destination = "case_detail"
    else:
        destination = "default_chat"

    logger.info("Routing intent %s to node %s", intent, destination)
    return destination


def _route_after_case_detail(state: AgentState) -> str:
    """Resume the feature that invoked the shared detail subgraph."""
    if state.get("cause_supported") is False:
        logger.info(
            "Cause of action %r is unsupported; fall back to default chat",
            state.get("cause_name"),
        )
        return "default_chat"

    return "build_case_retrieval_profile"


def _route_after_case_search(state: AgentState) -> str:
    """Present retrieved cases or continue into the analysis with them."""
    if state.get("intent") == "case_search":
        return "case_search_result"
    return "comprehensive_analysis"


@lru_cache(maxsize=1)
def _case_detail_graph():
    from src.agent.case_detail import build_case_detail_subgraph
    return build_case_detail_subgraph()

def complete_case_details_node(
    state: AgentState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Run the stateful case-detail subgraph and expose only its public result."""
    logger.debug("complete_case_details_node called")
    messages = state.get("messages", [])
    intent: Intent = state.get("intent", "case_analysis")

    result = _case_detail_graph().invoke(
        {
            "messages": messages,
            "intent": intent,
        },
        config=config,
    )

    factors = result.get("factors")
    logger.debug("collected factors: \n %s", json.dumps(factors, ensure_ascii=False, indent=2))

    cause_supported = result.get("cause_supported")

    return {
        "cause_name": str(result.get("cause_name") or ""),
        "cause_supported": cause_supported,
        "factors": factors,
    }

def _merge_retrieval_tags(
    preset_tags: Sequence[Any],
    custom_tags: Sequence[Any],
) -> list[str]:
    """Merge tags while prioritising presets and enforcing the total limit."""
    merged = normalize_string_list(
        preset_tags,
        max_count=config.MAX_TAG_COUNT,
    )
    remaining_slots = min(
        config.MAX_CUSTOM_TAG_COUNT,
        config.MAX_TAG_COUNT - len(merged),
    )
    if remaining_slots > 0:
        merged.extend(
            normalize_string_list(
                custom_tags,
                excluded_values=set(merged),
                max_count=remaining_slots,
            )
        )
    return merged


def build_case_retrieval_profile_node(state: AgentState) -> dict[str, Any]:
    """Build the semantic query and tag filters for similar-case retrieval."""
    cause_name = (state.get("cause_name") or "").strip()
    if not cause_name:
        raise ValueError("Cannot build a retrieval profile without a cause name")

    configured_tags = crime_db_retriever.get_tags(cause_name)
    allowed_tags = set(configured_tags)
    factors = state.get("factors") or {}
    messages = list(state.get("messages", []))

    result = get_case_retrieval_profile_agent(
        cause_name,
        configured_tags,
        factors,
    ).invoke({"messages": messages})
    decision = result.get("structured_response") if isinstance(result, dict) else None
    if not isinstance(decision, BaseModel):
        raise RuntimeError(
            "Case retrieval profile agent returned an unexpected result"
        )

    decision_data = decision.model_dump()
    rewritten_query = str(decision_data.get("rewritten_query") or "").strip()
    if not rewritten_query:
        raise RuntimeError("Case retrieval profile agent returned an empty query")

    raw_preset_tags = decision_data.get("preset_tags") or []
    raw_custom_tags = decision_data.get("custom_tags") or []
    preset_tags = normalize_string_list(
        raw_preset_tags,
        allowed_values=allowed_tags,
    )
    custom_tags = normalize_string_list(
        raw_custom_tags,
        excluded_values=allowed_tags | set(preset_tags),
        max_count=config.MAX_CUSTOM_TAG_COUNT,
    )
    tags = _merge_retrieval_tags(preset_tags, custom_tags)

    logger.debug(
        f"Case retrieval profile built: \n cause={cause_name} \n tags={tags} \n rewritten_query={rewritten_query}"
    )
    return {
        "rewritten_query": rewritten_query,
        "tags": tags,
    }


def build_graph(
    checkpointer: Any = None,
    node_overrides: Mapping[str, NodeHandler] | None = None,
):
    """Build and compile the legal consultation state graph.

    ``node_overrides`` is a build-time dependency injection hook used by tests
    and the debug entry point. Production nodes contain no mock logic.
    """
    workflow = StateGraph(AgentState)

    node_handlers: dict[str, NodeHandler] = {
        "recognize_intent": recognize_intent_node,
        "default_chat": default_chat_node,
        "law_query": law_query_node,
        "case_detail": complete_case_details_node,
        "build_case_retrieval_profile": build_case_retrieval_profile_node,
        "case_search": case_search_node,
        "case_search_result": case_search_result_node,
        "comprehensive_analysis": comprehensive_analysis_node,
        "output": output_node,
    }
    if node_overrides:
        node_handlers.update(node_overrides)

    for name, handler in node_handlers.items():
        workflow.add_node(name, handler)

    workflow.add_edge(START, "recognize_intent")

    workflow.add_conditional_edges(
        "recognize_intent",
        _route_by_intent,
        ["default_chat", "law_query", "case_detail"],
    )

    workflow.add_conditional_edges(
        "case_detail",
        _route_after_case_detail,
        ["default_chat", "build_case_retrieval_profile"],
    )
    workflow.add_edge("build_case_retrieval_profile", "case_search")

    workflow.add_conditional_edges(
        "case_search",
        _route_after_case_search,
        ["comprehensive_analysis", "case_search_result"],
    )

    workflow.add_edge("default_chat", "output")
    workflow.add_edge("law_query", "output")
    workflow.add_edge("case_search_result", "output")
    workflow.add_edge("comprehensive_analysis", "output")
    workflow.add_edge("output", END)

    return workflow.compile(checkpointer=checkpointer)


