"""Pre-Agent: 根据用户需求生成 A/B/C 角色 Prompt。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from langchain.chat_models import init_chat_model

from .config import AppConfig

SseCallback = Callable[[str, dict[str, Any]], None]


@dataclass(slots=True)
class PromptPlan:
    """Pre-Agent 产出的角色 Prompt 方案。"""

    content_goal: str
    agent_a_prompt: str
    agent_b_prompt: str
    agent_c_prompt: str
    output_requirements: str

    def to_markdown(self) -> str:
        return (
            "# 临时 Prompt 方案\n"
            f"## 目标内容\n{self.content_goal}\n\n"
            f"## Agent A Prompt\n{self.agent_a_prompt}\n\n"
            f"## Agent B Prompt\n{self.agent_b_prompt}\n\n"
            f"## Agent C Prompt\n{self.agent_c_prompt}\n\n"
            f"## 输出要求\n{self.output_requirements}\n"
        )


def default_prompt_plan(user_prompt: str) -> PromptPlan:
    return PromptPlan(
        content_goal=user_prompt,
        agent_a_prompt="负责生成目标文本的首版与修订版，输出结构清晰、可执行。",
        agent_b_prompt="负责提出针对性问题和挑战，关注完整性、逻辑性和可落地性。",
        agent_c_prompt="负责判断 Agent B 问题是否合理，给出判定与理由。",
        output_requirements="输出 Markdown 文本成品，不输出无关实现过程。",
    )


class BasePreAgentPlanner:
    def plan(self, user_prompt: str, feedback: str) -> PromptPlan:
        raise NotImplementedError


class MockPreAgentPlanner(BasePreAgentPlanner):
    def plan(self, user_prompt: str, feedback: str) -> PromptPlan:
        plan = default_prompt_plan(user_prompt)
        if feedback.strip():
            plan.output_requirements = f"{plan.output_requirements} 用户补充: {feedback}"
        return plan


class LlmPreAgentPlanner(BasePreAgentPlanner):
    def __init__(self, llm: Any, sse_callback: SseCallback | None = None) -> None:
        self.llm = llm
        self.sse_callback = sse_callback

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.sse_callback is not None:
            self.sse_callback(event, data)

    def _extract_json(self, raw_text: str) -> dict[str, Any]:
        raw_text = raw_text.strip()
        if not raw_text:
            return {}
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            start = raw_text.find("{")
            end = raw_text.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(raw_text[start : end + 1])
                except json.JSONDecodeError:
                    return {}
            return {}

    def plan(self, user_prompt: str, feedback: str) -> PromptPlan:
        prompt = (
            "你是 Pre-Agent，需要为 A/B/C 三个 Agent 生成角色 Prompt。\n"
            "目标：支持任意文本内容生成（例如开发文档、文案、脚本）。\n"
            "请结合用户需求和反馈输出 JSON，字段必须包含：\n"
            "content_goal, agent_a_prompt, agent_b_prompt, agent_c_prompt, output_requirements。\n"
            "不要输出多余字段。\n"
            f"用户需求: {user_prompt}\n"
            f"用户反馈: {feedback or '无'}\n"
        )
        self._emit("pre_agent_start", {})
        chunks: list[str] = []
        try:
            try:
                for chunk in self.llm.stream(prompt):
                    text = getattr(chunk, "content", "")
                    if isinstance(text, str) and text:
                        chunks.append(text)
                        self._emit("pre_agent_output_chunk", {"text": text})
            except Exception as stream_exc:  # noqa: BLE001
                self._emit("pre_agent_stream_fallback", {"reason": str(stream_exc)})
                chunks = []

            text = "".join(chunks).strip()
            if not text:
                result = self.llm.invoke(prompt)
                text = str(getattr(result, "content", ""))
                if text:
                    self._emit("pre_agent_output_chunk", {"text": text})

            parsed = self._extract_json(text)
            if not parsed:
                plan = default_prompt_plan(user_prompt)
            else:
                plan = PromptPlan(
                    content_goal=str(parsed.get("content_goal", user_prompt)),
                    agent_a_prompt=str(parsed.get("agent_a_prompt", default_prompt_plan(user_prompt).agent_a_prompt)),
                    agent_b_prompt=str(parsed.get("agent_b_prompt", default_prompt_plan(user_prompt).agent_b_prompt)),
                    agent_c_prompt=str(parsed.get("agent_c_prompt", default_prompt_plan(user_prompt).agent_c_prompt)),
                    output_requirements=str(
                        parsed.get("output_requirements", default_prompt_plan(user_prompt).output_requirements)
                    ),
                )
            self._emit("pre_agent_end", {"content_goal": plan.content_goal})
            return plan
        except Exception as exc:  # noqa: BLE001
            self._emit("pre_agent_error", {"error": str(exc)})
            return default_prompt_plan(user_prompt)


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


def build_pre_agent_planner(config: AppConfig, sse_callback: SseCallback | None = None) -> BasePreAgentPlanner:
    if config.pipeline.use_mock:
        return MockPreAgentPlanner()
    llm = _build_langchain_model(config)
    return LlmPreAgentPlanner(llm=llm, sse_callback=sse_callback)
