"""deepagent 角色封装。"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.sqlite import SqliteSaver

from .config import AppConfig
from .errors import AppError, ErrorCode
from .pre_agent import PromptPlan, default_prompt_plan
from .permissions import (
    AGENT_A_ALLOWED_TOOLS,
    AGENT_BC_ALLOWED_TOOLS,
    ToolPermissionMiddleware,
    ToolPermissionPolicy,
)

SseCallback = Callable[[str, dict[str, Any]], None]


def _agent_a_system_prompt(plan: PromptPlan) -> str:
    return (
        "你是 Agent A。"
        f"你的角色定位: {plan.agent_a_prompt}。"
        "请根据用户目标生成首版与迭代版文本成品。"
    )


def _agent_b_system_prompt(plan: PromptPlan) -> str:
    return (
        "你是 Agent B，禁止写文件。"
        f"你的角色定位: {plan.agent_b_prompt}。"
        "你必须按 checklist 挑刺。"
        "请只输出 JSON: {\"issues\": [\"...\"]}。"
    )


def _agent_c_system_prompt(plan: PromptPlan) -> str:
    return (
        "你是 Agent C，禁止写文件。"
        f"你的角色定位: {plan.agent_c_prompt}。"
        "你负责评估 Agent B 的问题是否合理。"
        "请只输出 JSON: {\"judgement\": \"reasonable|unreasonable\", \"reason\": \"...\"}。"
    )


def _build_clarify_prompt(plan: PromptPlan, user_prompt: str, feedback: str) -> str:
    return (
        "请做需求理解与澄清。"
        f"\n目标内容类型: {plan.content_goal}"
        f"\n输出要求: {plan.output_requirements}"
        "\n输出格式: 1) 需求摘要 2) 关键要点 3) 边界与异常 4) 待确认问题。"
        f"\n用户需求: {user_prompt}"
        f"\n用户反馈: {feedback or '无'}"
    )


def _build_draft_prompt(
    plan: PromptPlan,
    user_prompt: str,
    clarified_requirement: str,
    issues: list[str],
    c_reason: str,
) -> str:
    return (
        f"请输出目标内容成品，目标类型: {plan.content_goal}。"
        f"\n输出要求: {plan.output_requirements}"
        "\n请使用 Markdown 输出，并保证结构清晰、可审阅。"
        f"\n用户需求: {user_prompt}"
        f"\n需求确认: {clarified_requirement}"
        f"\n待修复问题: {issues if issues else '无'}"
        f"\nAgent C 判定意见: {c_reason or '无'}"
    )


def _build_review_prompt(
    plan: PromptPlan,
    user_prompt: str,
    demo_doc: str,
    checklist: list[str],
    c_reason: str,
) -> str:
    return (
        "请从校验视角审查当前内容并返回问题列表。"
        f"\n目标内容类型: {plan.content_goal}"
        f"\n校验角色: {plan.agent_b_prompt}"
        "\n请只输出 JSON: {\"issues\": [\"...\"]}。"
        f"\n用户需求: {user_prompt}"
        f"\n当前内容:\n{demo_doc}"
        f"\n校验清单: {checklist}"
        f"\nAgent C 反馈(若有): {c_reason or '无'}"
    )


def _build_judge_prompt(plan: PromptPlan, user_prompt: str, demo_doc: str, issues: list[str]) -> str:
    return (
        "请评估 Agent B 提出的问题是否合理并返回 JSON。"
        f"\n目标内容类型: {plan.content_goal}"
        f"\n判定角色: {plan.agent_c_prompt}"
        "\n请只输出 JSON: {\"judgement\": \"reasonable|unreasonable\", \"reason\": \"...\"}。"
        f"\n用户需求: {user_prompt}"
        f"\n当前内容:\n{demo_doc}"
        f"\n问题清单: {issues}"
    )


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _extract_last_text(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", "")
        if msg_type in {"ai", "assistant"}:
            return _content_to_text(getattr(msg, "content", ""))
        if isinstance(msg, dict) and msg.get("role") in {"ai", "assistant"}:
            return _content_to_text(msg.get("content", ""))
    return ""


def _safe_json(raw_text: str) -> dict[str, Any]:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return {}


class BaseAgentClient:
    def clarify_requirement(self, user_prompt: str, feedback: str) -> str:
        raise NotImplementedError

    def draft_doc(self, user_prompt: str, clarified_requirement: str, issues: list[str], c_reason: str) -> str:
        raise NotImplementedError

    def review_doc(self, user_prompt: str, demo_doc: str, checklist: list[str], c_reason: str) -> list[str]:
        raise NotImplementedError

    def judge_issues(self, user_prompt: str, demo_doc: str, issues: list[str]) -> tuple[str, str]:
        raise NotImplementedError


@dataclass(slots=True)
class MockAgentClient(BaseAgentClient):
    """本地离线兜底，方便做 MVP 验证。"""

    prompt_plan: PromptPlan

    def clarify_requirement(self, user_prompt: str, feedback: str) -> str:
        if feedback.strip():
            return f"目标内容: {self.prompt_plan.content_goal}\n需求摘要: {user_prompt}\n补充反馈: {feedback}"
        return f"目标内容: {self.prompt_plan.content_goal}\n需求摘要: {user_prompt}"

    def draft_doc(self, user_prompt: str, clarified_requirement: str, issues: list[str], c_reason: str) -> str:
        fix_part = "\n".join(f"- 已修复: {issue}" for issue in issues) if issues else "- 首版草稿"
        c_reason_part = f"\n- C 判定意见: {c_reason}" if c_reason else ""
        return (
            f"# {self.prompt_plan.content_goal} - 成品草案\n"
            f"## 原始需求\n{user_prompt}\n"
            f"## 澄清结果\n{clarified_requirement}\n"
            f"## 输出要求\n{self.prompt_plan.output_requirements}\n"
            "## 当前版本内容\n- 核心内容草案\n- 关键细节占位\n"
            "## 变更记录\n"
            f"{fix_part}{c_reason_part}\n"
        )

    def review_doc(self, user_prompt: str, demo_doc: str, checklist: list[str], c_reason: str) -> list[str]:
        issues: list[str] = []
        for item in checklist:
            if item and item not in demo_doc:
                issues.append(f"未满足检查项: {item}")
        if user_prompt.strip() and user_prompt.strip() not in demo_doc:
            issues.append("文档没有准确覆盖用户原始需求")
        return issues

    def judge_issues(self, user_prompt: str, demo_doc: str, issues: list[str]) -> tuple[str, str]:
        if issues:
            return "reasonable", "问题合理，应回到 Agent A 修改文档"
        return "reasonable", "B 无异议，可产出最终文档"


@dataclass(slots=True)
class DeepAgentClient(BaseAgentClient):
    """三个 deepagent 角色。

    这里全部走同步 `invoke`，避免把异步对象跨线程传递导致 event loop 绑定问题。
    """

    agent_a: Any
    agent_b: Any
    agent_c: Any
    prompt_plan: PromptPlan
    thread_id_a: str
    thread_id_b: str
    thread_id_c: str
    checkpoint_conn: sqlite3.Connection
    sse_callback: SseCallback | None = None

    @classmethod
    def build(
        cls,
        config: AppConfig,
        workspace_root: Path,
        prompt_plan: PromptPlan,
        sse_callback: SseCallback | None = None,
    ) -> "DeepAgentClient":
        backend = FilesystemBackend(root_dir=workspace_root, virtual_mode=False)
        llm = _build_langchain_model(config)
        checkpoint_dir = workspace_root / "doc" / ".checkpoint"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_conn = sqlite3.connect(checkpoint_dir / "agent_memory.sqlite", check_same_thread=False)
        checkpointer = SqliteSaver(checkpoint_conn)

        a_prompt = _agent_a_system_prompt(prompt_plan)
        b_prompt = _agent_b_system_prompt(prompt_plan)
        c_prompt = _agent_c_system_prompt(prompt_plan)
        thread_id_a = "agent_a_thread"
        thread_id_b = "agent_b_thread"
        thread_id_c = "agent_c_thread"

        agent_a = create_deep_agent(
            model=llm,
            system_prompt=a_prompt,
            backend=backend,
            checkpointer=checkpointer,
            middleware=[ToolPermissionMiddleware(ToolPermissionPolicy(AGENT_A_ALLOWED_TOOLS))],
        )
        agent_b = create_deep_agent(
            model=llm,
            system_prompt=b_prompt,
            backend=backend,
            checkpointer=checkpointer,
            middleware=[ToolPermissionMiddleware(ToolPermissionPolicy(AGENT_BC_ALLOWED_TOOLS))],
        )
        agent_c = create_deep_agent(
            model=llm,
            system_prompt=c_prompt,
            backend=backend,
            checkpointer=checkpointer,
            middleware=[ToolPermissionMiddleware(ToolPermissionPolicy(AGENT_BC_ALLOWED_TOOLS))],
        )

        if sse_callback is not None:
            sse_callback("agent_permissions", {"agent": "agent_a", "tools": sorted(AGENT_A_ALLOWED_TOOLS)})
            sse_callback("agent_permissions", {"agent": "agent_b", "tools": sorted(AGENT_BC_ALLOWED_TOOLS)})
            sse_callback("agent_permissions", {"agent": "agent_c", "tools": sorted(AGENT_BC_ALLOWED_TOOLS)})
            sse_callback("agent_thread", {"agent": "agent_a", "thread_id": thread_id_a})
            sse_callback("agent_thread", {"agent": "agent_b", "thread_id": thread_id_b})
            sse_callback("agent_thread", {"agent": "agent_c", "thread_id": thread_id_c})

        return cls(
            agent_a=agent_a,
            agent_b=agent_b,
            agent_c=agent_c,
            prompt_plan=prompt_plan,
            thread_id_a=thread_id_a,
            thread_id_b=thread_id_b,
            thread_id_c=thread_id_c,
            checkpoint_conn=checkpoint_conn,
            sse_callback=sse_callback,
        )

    def _emit_sse(self, event: str, data: dict[str, Any]) -> None:
        if self.sse_callback is not None:
            self.sse_callback(event, data)

    def _thread_id_for(self, agent_name: str) -> str:
        if agent_name == "agent_a":
            return self.thread_id_a
        if agent_name == "agent_b":
            return self.thread_id_b
        return self.thread_id_c

    def _invoke_text(self, agent: Any, prompt: str, agent_name: str) -> str:
        self._emit_sse("agent_start", {"agent": agent_name})
        chunks: list[str] = []
        invoke_payload = {"messages": [{"role": "user", "content": prompt}]}
        invoke_config = {"configurable": {"thread_id": self._thread_id_for(agent_name)}}
        try:
            try:
                for stream_item in agent.stream(
                    invoke_payload,
                    stream_mode="messages",
                    config=invoke_config,
                ):
                    if not isinstance(stream_item, tuple) or len(stream_item) != 2:
                        continue
                    message_chunk, _metadata = stream_item
                    if isinstance(message_chunk, dict):
                        chunk_text = _content_to_text(message_chunk.get("content", ""))
                    else:
                        chunk_text = _content_to_text(getattr(message_chunk, "content", ""))
                    if chunk_text:
                        chunks.append(chunk_text)
                        self._emit_sse(
                            "agent_output_chunk",
                            {"agent": agent_name, "text": chunk_text},
                        )
            except Exception as stream_exc:  # noqa: BLE001
                self._emit_sse(
                    "agent_stream_fallback",
                    {"agent": agent_name, "reason": str(stream_exc)},
                )
                chunks = []

            text = "".join(chunks).strip()
            if not text:
                # 兼容某些模型不返回 chunk 的场景，回退到普通 invoke。
                result = agent.invoke(invoke_payload, config=invoke_config)
                text = _extract_last_text(result)
                if text:
                    self._emit_sse("agent_output_chunk", {"agent": agent_name, "text": text})
            self._emit_sse("agent_end", {"agent": agent_name, "chars": len(text)})
            return text
        except Exception as exc:  # noqa: BLE001
            self._emit_sse("agent_error", {"agent": agent_name, "error": str(exc)})
            raise AppError(ErrorCode.LLM_CALL_FAILED, str(exc)) from exc

    def clarify_requirement(self, user_prompt: str, feedback: str) -> str:
        prompt = _build_clarify_prompt(plan=self.prompt_plan, user_prompt=user_prompt, feedback=feedback)
        return self._invoke_text(self.agent_a, prompt, "agent_a")

    def draft_doc(self, user_prompt: str, clarified_requirement: str, issues: list[str], c_reason: str) -> str:
        prompt = _build_draft_prompt(
            plan=self.prompt_plan,
            user_prompt=user_prompt,
            clarified_requirement=clarified_requirement,
            issues=issues,
            c_reason=c_reason,
        )
        return self._invoke_text(self.agent_a, prompt, "agent_a")

    def review_doc(self, user_prompt: str, demo_doc: str, checklist: list[str], c_reason: str) -> list[str]:
        prompt = _build_review_prompt(
            plan=self.prompt_plan,
            user_prompt=user_prompt,
            demo_doc=demo_doc,
            checklist=checklist,
            c_reason=c_reason,
        )
        parsed = _safe_json(self._invoke_text(self.agent_b, prompt, "agent_b"))
        issues = parsed.get("issues", [])
        if isinstance(issues, list):
            return [str(item) for item in issues]
        return ["Agent B 输出格式不合法"]

    def judge_issues(self, user_prompt: str, demo_doc: str, issues: list[str]) -> tuple[str, str]:
        prompt = _build_judge_prompt(plan=self.prompt_plan, user_prompt=user_prompt, demo_doc=demo_doc, issues=issues)
        parsed = _safe_json(self._invoke_text(self.agent_c, prompt, "agent_c"))
        judgement = str(parsed.get("judgement", "unreasonable")).lower()
        reason = str(parsed.get("reason", "未给出理由"))
        if judgement not in {"reasonable", "unreasonable"}:
            return "unreasonable", "Agent C judgement 字段不合法"
        return judgement, reason


def build_agent_client(
    config: AppConfig,
    workspace_root: Path,
    prompt_plan: PromptPlan | None = None,
    sse_callback: SseCallback | None = None,
) -> BaseAgentClient:
    resolved_plan = prompt_plan or default_prompt_plan("通用文本内容生成")
    if config.pipeline.use_mock:
        return MockAgentClient(prompt_plan=resolved_plan)
    return DeepAgentClient.build(
        config=config,
        workspace_root=workspace_root,
        prompt_plan=resolved_plan,
        sse_callback=sse_callback,
    )


def _build_langchain_model(config: AppConfig) -> Any:
    kwargs: dict[str, Any] = {
        "temperature": config.llm.temperature,
        "streaming": True,
    }
    if config.llm.api_key:
        kwargs["api_key"] = config.llm.api_key
    if config.llm.base_url:
        kwargs["base_url"] = config.llm.base_url
    return init_chat_model(
        model=config.llm.resolved_model_name,
        model_provider=config.llm.resolved_provider,
        **kwargs,
    )
