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
from .permissions import (
    AGENT_A_ALLOWED_TOOLS,
    AGENT_BC_ALLOWED_TOOLS,
    ToolPermissionMiddleware,
    ToolPermissionPolicy,
)

SseCallback = Callable[[str, dict[str, Any]], None]


def _agent_a_system_prompt() -> str:
    return (
        "你是 Agent A，职责是需求拆解与《可执行开发文档》编写，不是编码实现。"
        "你可以读取和修改文件用于文档迭代，但最终输出必须是需求开发文档，不得输出前端页面源码。"
    )


def _agent_b_system_prompt() -> str:
    return (
        "你是 Agent B，职责是文档校验与挑战，禁止写文件。"
        "你必须按 checklist 挑刺，并识别文档是否错误地输出了实现代码。"
        "请只输出 JSON: {\"issues\": [\"...\"]}。"
    )


def _agent_c_system_prompt() -> str:
    return (
        "你是 Agent C，职责是评估 Agent B 的问题是否合理，禁止写文件。"
        "请只输出 JSON: {\"judgement\": \"reasonable|unreasonable\", \"reason\": \"...\"}。"
    )


def _build_clarify_prompt(user_prompt: str, feedback: str) -> str:
    return (
        "请只做需求理解与澄清，不要做实现方案，不要生成页面源码。"
        "\n硬性约束: 禁止输出任何 HTML/CSS/JS/代码实现。"
        "\n输出格式: 1) 需求摘要 2) 关键功能点 3) 边界与异常 4) 待确认问题。"
        f"\n用户需求: {user_prompt}"
        f"\n用户反馈: {feedback or '无'}"
    )


def _build_draft_prompt(
    user_prompt: str,
    clarified_requirement: str,
    issues: list[str],
    c_reason: str,
) -> str:
    return (
        "请仅输出《可执行开发文档》，不要输出实现代码。"
        "\n硬性约束: 禁止输出 HTML/CSS/JS/代码块/具体源码。"
        "\n文档必须包含以下 Markdown 标题:"
        "\n## 需求背景与目标"
        "\n## 功能点描述"
        "\n## 异常场景覆盖"
        "\n## 业务逻辑设计"
        "\n## 开发任务拆解"
        "\n## 验收标准"
        "\n## 风险与待确认项"
        f"\n用户需求: {user_prompt}"
        f"\n需求确认: {clarified_requirement}"
        f"\n待修复问题: {issues if issues else '无'}"
        f"\nAgent C 判定意见: {c_reason or '无'}"
    )


def _build_review_prompt(
    user_prompt: str,
    demo_doc: str,
    checklist: list[str],
    c_reason: str,
) -> str:
    return (
        "请从校验视角审查文档并返回问题列表。"
        "\n如果发现文档里出现 HTML/CSS/JS/代码实现，必须判定为严重问题并写入 issues。"
        "\n请只输出 JSON: {\"issues\": [\"...\"]}。"
        f"\n用户需求: {user_prompt}"
        f"\nDemo文档:\n{demo_doc}"
        f"\n校验清单: {checklist}"
        f"\nAgent C 反馈(若有): {c_reason or '无'}"
    )


def _build_judge_prompt(user_prompt: str, demo_doc: str, issues: list[str]) -> str:
    return (
        "请评估 Agent B 提出的问题是否合理并返回 JSON。"
        "\n请只输出 JSON: {\"judgement\": \"reasonable|unreasonable\", \"reason\": \"...\"}。"
        f"\n用户需求: {user_prompt}"
        f"\nDemo文档:\n{demo_doc}"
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


class MockAgentClient(BaseAgentClient):
    """本地离线兜底，方便做 MVP 验证。"""

    def clarify_requirement(self, user_prompt: str, feedback: str) -> str:
        if feedback.strip():
            return f"需求摘要: {user_prompt}\n补充反馈: {feedback}"
        return f"需求摘要: {user_prompt}"

    def draft_doc(self, user_prompt: str, clarified_requirement: str, issues: list[str], c_reason: str) -> str:
        fix_part = "\n".join(f"- 已修复: {issue}" for issue in issues) if issues else "- 首版草稿"
        c_reason_part = f"\n- C 判定意见: {c_reason}" if c_reason else ""
        return (
            "# 可执行文档 Demo\n"
            f"## 原始需求\n{user_prompt}\n"
            f"## 澄清结果\n{clarified_requirement}\n"
            "## 功能点\n- 核心流程\n- 异常处理\n"
            "## 变更\n"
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
        sse_callback: SseCallback | None = None,
    ) -> "DeepAgentClient":
        backend = FilesystemBackend(root_dir=workspace_root, virtual_mode=False)
        llm = _build_langchain_model(config)
        checkpoint_dir = workspace_root / "doc" / ".checkpoint"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_conn = sqlite3.connect(checkpoint_dir / "agent_memory.sqlite", check_same_thread=False)
        checkpointer = SqliteSaver(checkpoint_conn)

        a_prompt = _agent_a_system_prompt()
        b_prompt = _agent_b_system_prompt()
        c_prompt = _agent_c_system_prompt()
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
        prompt = _build_clarify_prompt(user_prompt=user_prompt, feedback=feedback)
        return self._invoke_text(self.agent_a, prompt, "agent_a")

    def draft_doc(self, user_prompt: str, clarified_requirement: str, issues: list[str], c_reason: str) -> str:
        prompt = _build_draft_prompt(
            user_prompt=user_prompt,
            clarified_requirement=clarified_requirement,
            issues=issues,
            c_reason=c_reason,
        )
        return self._invoke_text(self.agent_a, prompt, "agent_a")

    def review_doc(self, user_prompt: str, demo_doc: str, checklist: list[str], c_reason: str) -> list[str]:
        prompt = _build_review_prompt(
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
        prompt = _build_judge_prompt(user_prompt=user_prompt, demo_doc=demo_doc, issues=issues)
        parsed = _safe_json(self._invoke_text(self.agent_c, prompt, "agent_c"))
        judgement = str(parsed.get("judgement", "unreasonable")).lower()
        reason = str(parsed.get("reason", "未给出理由"))
        if judgement not in {"reasonable", "unreasonable"}:
            return "unreasonable", "Agent C judgement 字段不合法"
        return judgement, reason


def build_agent_client(
    config: AppConfig,
    workspace_root: Path,
    sse_callback: SseCallback | None = None,
) -> BaseAgentClient:
    if config.pipeline.use_mock:
        return MockAgentClient()
    return DeepAgentClient.build(config=config, workspace_root=workspace_root, sse_callback=sse_callback)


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
