"""Case-detail completion subgraph for the legal consultation agent."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict, cast, get_args

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from pydantic import BaseModel

from src.agent.schemas import FactorStatus
from src.agent.utils import latest_ai_message, message_text
from src.config import config
from src.logger import get_logger
from src.retriever.crime_db_retriever import CrimeNotFoundError, crime_db_retriever


logger = get_logger(__name__)

Intent = Literal["default", "law_query", "case_search", "case_analysis"]
CaseDetailStatus = Literal["collecting", "ready", "max_round"]

class Factor(TypedDict):
    """Dynamic answer state for one configured core factor.

    status 语义：
    - missing：尚未收集到任何信息
    - partial：只收集到部分线索
    - complete：该要素已问清
    - deferred：缺失的信息要等将来才能知道，当前无法收集完整
    """
    description: str
    answer: str
    reason: str
    status: FactorStatus

class CaseDetailState(TypedDict, total=False):
    """State owned by the case-detail subgraph.

    The parent adapter supplies the conversation and intent. Internal fields are
    persisted by the subgraph checkpointer and are not stored in the parent.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    intent: Intent
    cause_name: str
    cause_supported: bool
    factors: dict[str, Factor]
    clarify_round: int
    clarification_question: str
    case_detail_status: CaseDetailStatus

def cause_analysis_node(state: CaseDetailState) -> dict[str, Any]:
    """Determine the legal cause of action."""
    # Imported lazily to avoid a circular import: agents imports Intent from
    # this module at module load time.
    from src.agent.agents import get_cause_analysis_agent
    from src.agent.schemas import OTHER_CAUSE_OF_ACTION

    logger.debug("sub graph: cause_analysis_node called")
    messages = list(state.get("messages", []))
    if not messages:
        logger.warning("Cause-of-action node received no messages")
        return {}

    crime_names = [crime["name"] for crime in crime_db_retriever.get_all_crime()]
    result = get_cause_analysis_agent().invoke({"messages": messages})

    decision = result.get("structured_response") if isinstance(result, dict) else None
    if not isinstance(decision, BaseModel):
        logger.warning(
            "Cause-of-action agent returned an unexpected result: %r", result
        )
        return {}
    decision_data = decision.model_dump()

    recognized = str(decision_data.get("cause_name") or "").strip()
    most_likely_cause = str(decision_data.get("most_likely_cause") or "").strip()
    reason = str(decision_data.get("reason") or "")
    cause_name = (
        most_likely_cause if recognized == OTHER_CAUSE_OF_ACTION else recognized
    )

    reset_status = {
        "factors": {},
        "clarify_round": 0,
        "clarification_question": "",
        "case_detail_status": "collecting",
    }

    if cause_name in crime_names:
        logger.info(
            "Cause of action recognized: %s (reason: %s)",
            cause_name,
            reason,
        )
        return {
            "cause_name": cause_name,
            "cause_supported": True,
            **reset_status,
        }

    logger.info(
        "Cause of action unsupported; recognized=%r, most likely=%r (reason: %s)",
        recognized,
        cause_name,
        reason,
    )
    return {
        "cause_name": cause_name,
        "cause_supported": False,
        **reset_status,
    }


def _load_core_factor_pairs(cause_name: str) -> tuple[tuple[str, str], ...]:
    """Return ``(keyword, description)`` pairs configured for the cause."""
    try:
        factors = crime_db_retriever.get_core_factors(cause_name)
    except CrimeNotFoundError:
        logger.warning("No core factors configured for cause: %s", cause_name)
        return ()
    return tuple(
        (factor["keyword"], factor.get("question") or "")
        for factor in factors
        if factor.get("keyword")
    )


def _build_default_factor_states(
    factor_pairs: tuple[tuple[str, str], ...],
) -> dict[str, Factor]:
    """Build the initial state for every configured factor."""
    return {
        keyword: {
            "description": description,
            "answer": "",
            "reason": "",
            "status": "missing",
        }
        for keyword, description in factor_pairs
    }


_FACTOR_STATUSES = frozenset(get_args(FactorStatus))


def _normalize_factor_status(raw_status: Any, answer: str) -> FactorStatus:
    """Coerce the model-reported status into a valid factor status.

    没有答案时不允许标记为 complete/partial（视为 missing）；deferred 表示
    该信息只能等将来才知道，允许没有答案也保持 deferred。
    """
    status = str(raw_status or "").strip()
    if status not in _FACTOR_STATUSES:
        status = "missing"
    if status in {"complete", "partial"} and not answer:
        status = "missing"
    return cast(FactorStatus, status)


def get_core_factors_node(state: CaseDetailState) -> dict[str, Any]:
    """Collect what the user has already answered for each core factor.

    尚未收集到信息的要素状态为 ``missing``（默认状态）；已提到部分线索的
    标记为 ``partial``；已问清的为 ``complete``；需要等将来才能知道、
    当前无法收集的为 ``deferred``。
    """
    # Imported lazily for the same reason as ``cause_analysis_node``.
    from src.agent.agents import get_core_factor_agent
    logger.debug("sub graph: get_core_factors_node called")

    cause_name = (state.get("cause_name") or "").strip()
    if not cause_name:
        logger.warning("Core-factor node received no cause of action")
        return {}

    factors = dict(
        state.get("factors") or _build_default_factor_states(_load_core_factor_pairs(cause_name))
    )

    missing_factor_pairs = tuple(
        (k, v["description"]) for k, v in factors.items() if v["status"] == "missing"
    )
    partial_factor_pairs = tuple(
        (k, v["description"], v["answer"], v["reason"])
        for k, v in factors.items()
        if v["status"] == "partial"
    )

    messages = list(state.get("messages", []))

    result = get_core_factor_agent(
        cause_name, missing_factor_pairs, partial_factor_pairs
    ).invoke({"messages": messages})

    decision = result.get("structured_response") if isinstance(result, dict) else None
    if isinstance(decision, BaseModel):
        decision_data = decision.model_dump()
        new_factors = decision_data.get("factors", [])
        if not isinstance(new_factors, list):
            logger.warning(
                "Core-factor agent returned invalid factors; "
                "keeping previous factor states: %r",
                decision_data,
            )
            new_factors = []
        for item in new_factors:
            if not isinstance(item, dict):
                continue

            keyword = str(item.get("keyword") or "").strip()
            answer = str(item.get("answer") or "").strip()
            status = _normalize_factor_status(item.get("status"), answer)
            reason = str(item.get("reason") or "")
            logger.debug(
                "New Core factor %r: answer=%r status=%s reason=%r",
                keyword,
                answer,
                status,
                reason,
            )

            if keyword in factors:
                if status == "missing":
                    continue
                f: Factor = factors[keyword]
                f["answer"] = answer
                f["reason"] = reason
                f["status"] = status
    else:
        logger.warning(
            "Core-factor agent returned an unexpected result; "
            "keeping previous factor states: %r",
            result,
        )

    for item in factors.values():
        if item["status"] in {"missing", "partial"}:
            logger.debug(f">>> {item}")

    missing_factor_pairs = tuple(
        (k, v["description"])
        for k, v in factors.items()
        if v["status"] == "missing"
    )
    partial_factor_pairs = tuple(
        (k, v["description"], v["answer"], v["reason"])
        for k, v in factors.items()
        if v["status"] == "partial"
    )

    if not missing_factor_pairs and not partial_factor_pairs:
        return {"factors": factors, "case_detail_status": "ready", "clarify_round": 0}

    clarify_round = int(state.get("clarify_round") or 0)
    if clarify_round >= config.MAX_CLARIFY_ROUNDS:
        logger.warning("Reached max clarify_round limit")
        return {"factors": factors, "case_detail_status": "max_round", "clarify_round": 0}

    ask_limit = max(1, config.ASK_FACTORS_NUMS_EACH_ROUND)
    missing_factor_pairs = missing_factor_pairs[:ask_limit]
    partial_factor_pairs = partial_factor_pairs[
        : max(0, ask_limit - len(missing_factor_pairs))
    ]

    question = _get_ask_question(cause_name, missing_factor_pairs, partial_factor_pairs, messages)
    messages.append(AIMessage(content=question))

    return {
        "factors": factors,
        "clarification_question": question,
        "case_detail_status": "collecting",
        "messages": messages,
    }


def _get_ask_question(
    cause_name: str, missing_factor_pairs, partial_factor_pairs, messages
) -> str:
    from src.agent.agents import get_core_factor_ask_agent

    result = get_core_factor_ask_agent(
        cause_name, missing_factor_pairs, partial_factor_pairs
    ).invoke({"messages": messages})
    reply = latest_ai_message(result.get("messages", []))

    return message_text(reply.content if reply else "请再详细描述一下事情经过")


def ask_missing_factors_node(state: CaseDetailState) -> dict[str, Any]:
    logger.debug("sub graph: ask_missing_factors_node called")

    question = (state.get("clarification_question") or "").strip()
    ask_round = int(state.get("clarify_round") or 0)

    logger.debug(f"ask round: {ask_round}")
    answer = interrupt(question)

    return {
        "clarify_round": ask_round + 1,
        "messages": [HumanMessage(content=answer)],
    }


def _route_after_cause_analysis(state: CaseDetailState) -> str:
    """Stop the subgraph when the cause of action is not supported."""
    if state.get("cause_supported"):
        return "get_core_factors"
    logger.info("Unsupported cause of action; skip the remaining subgraph nodes")
    return END


def _route_after_get_core_factors(state: CaseDetailState) -> str:
    status = state.get("case_detail_status")

    return "ask_missing_factors" if status == "collecting" else END


def build_case_detail_subgraph():
    """Build the reusable case-detail completion subgraph."""
    workflow = StateGraph(CaseDetailState)

    workflow.add_node("cause_analysis", cause_analysis_node)
    workflow.add_node("get_core_factors", get_core_factors_node)
    workflow.add_node("ask_missing_factors", ask_missing_factors_node)

    workflow.add_edge(START, "cause_analysis")
    workflow.add_conditional_edges(
        "cause_analysis",
        _route_after_cause_analysis,
        ["get_core_factors", END],
    )
    workflow.add_conditional_edges(
        "get_core_factors",
        _route_after_get_core_factors,
        ["ask_missing_factors", END],
    )

    workflow.add_edge("ask_missing_factors", "get_core_factors")

    return workflow.compile()
