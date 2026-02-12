"""langgraph pipeline。"""

from __future__ import annotations

import logging
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import BaseAgentClient

logger = logging.getLogger(__name__)


class PipelineState(TypedDict):
    user_prompt: str
    clarified_requirement: str
    checklist: list[str]
    demo_doc: str
    issues: list[str]
    c_judgement: str
    c_reason: str
    final_doc: str


def build_pipeline(agent_client: BaseAgentClient):
    """构建单轮 ABC 流程图。

    说明:
    - 这里不做自动循环。
    - 是否进入下一轮 ABC 由 CLI 的人工决策控制。
    """
    graph = StateGraph(PipelineState)

    def agent_a_draft(state: PipelineState) -> dict:
        logger.info(
            "node_start agent_a_draft | issues_count=%s",
            len(state["issues"]),
        )
        draft = agent_client.draft_doc(
            user_prompt=state["user_prompt"],
            clarified_requirement=state["clarified_requirement"],
            issues=state["issues"],
            c_reason=state["c_reason"],
        )
        logger.info("node_end agent_a_draft | demo_doc_len=%s", len(draft))
        return {"demo_doc": draft}

    def agent_b_review(state: PipelineState) -> dict:
        logger.info(
            "node_start agent_b_review | checklist_count=%s",
            len(state["checklist"]),
        )
        issues = agent_client.review_doc(
            user_prompt=state["user_prompt"],
            demo_doc=state["demo_doc"],
            checklist=state["checklist"],
            c_reason=state["c_reason"],
        )
        logger.info("node_end agent_b_review | issues_count=%s", len(issues))
        return {"issues": issues}

    def agent_c_judge(state: PipelineState) -> dict:
        logger.info(
            "node_start agent_c_judge | issues_count=%s",
            len(state["issues"]),
        )
        judgement, reason = agent_client.judge_issues(
            user_prompt=state["user_prompt"],
            demo_doc=state["demo_doc"],
            issues=state["issues"],
        )
        logger.info(
            "node_end agent_c_judge | c_judgement=%s reason_len=%s",
            judgement,
            len(reason),
        )
        return {
            "c_judgement": judgement,
            "c_reason": reason,
        }

    graph.add_node("agent_a_draft", agent_a_draft)
    graph.add_node("agent_b_review", agent_b_review)
    graph.add_node("agent_c_judge", agent_c_judge)

    graph.add_edge(START, "agent_a_draft")
    graph.add_edge("agent_a_draft", "agent_b_review")
    graph.add_edge("agent_b_review", "agent_c_judge")
    graph.add_edge("agent_c_judge", END)

    return graph.compile()
