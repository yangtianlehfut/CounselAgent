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
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.agent.agents import (
    IntentDecision,
    get_default_chat_agent,
    get_intent_agent,
    get_law_query_agent,
)
from src.agent.case_detail import (
    CaseDetailStatus,
    Intent
)
from src.agent.prompts import LEGAL_AI_DISCLAIMER, UNSUPPORTED_CAUSE_NOTICE
from src.agent.tools import LAW_QUERY_TOOLS
from src.agent.utils import latest_ai_message
from src.logger import get_logger


logger = get_logger(__name__)


class AgentState(TypedDict, total=False):
    """Shared state passed between workflow nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    intent: Intent

    case_detail_status: CaseDetailStatus
    cause_name: str
    cause_supported: bool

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
    """Answer a case query using an agent restricted to case-search tools."""
    # TODO: Bind a model that can call only the case-search tool. It may answer
    # directly without a tool call, then populate state["case_results"] or a
    # direct response. Never expose law-search tools in this branch.
    return {}


def comprehensive_analysis_node(state: AgentState) -> dict[str, Any]:
    """Combine statutes, precedents, facts, and answers into an analysis."""
    # TODO: Bind a model with both law-search and case-search tools, produce a
    # grounded legal analysis, and populate state["synthesis"].
    return {}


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
    status: CaseDetailStatus|None = state.get("case_detail_status")
    if state.get("cause_supported") is False:
        logger.info(
            "Cause of action %r is unsupported; fall back to default chat",
            state.get("cause_name"),
        )
        return "default_chat"

    # TODO use case detail
    if status == "max_round":
        logger.info("Case details incomplete; reach max round")
        return "output"

    if status == "ready":
        logger.info("Case details complete")
        return "output"

    if state.get("intent") == "case_search":
        return "case_search"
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

    status = result.get("case_detail_status")
    factors = result.get("factors")
    logger.debug("collected factors: \n %s", json.dumps(factors, ensure_ascii=False, indent=2))

    cause_supported = result.get("cause_supported")

    update: dict[str, Any] = {
        "case_detail_status": status,
        "cause_name": str(result.get("cause_name") or ""),
        "cause_supported": cause_supported,
    }

    result_messages = result.get("messages", messages)
    new_messages = result_messages[len(messages) :]
    if new_messages:
        update["messages"] = new_messages

    return update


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
        "case_search": case_search_node,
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

    workflow.add_conditional_edges("case_detail", _route_after_case_detail)

    workflow.add_edge("default_chat", "output")
    workflow.add_edge("law_query", "output")
    workflow.add_edge("case_search", "output")
    workflow.add_edge("comprehensive_analysis", "output")
    workflow.add_edge("output", END)

    return workflow.compile(checkpointer=checkpointer)


