"""工具权限控制。"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ModelResponse


@dataclass(slots=True)
class ToolPermissionPolicy:
    """工具白名单策略。"""

    allowed_tools: set[str]

    def filter_tool_names(self, tool_names: Iterable[str]) -> list[str]:
        return [name for name in tool_names if name in self.allowed_tools]

    def filter_tools(self, tools: Iterable[Any]) -> list[Any]:
        filtered: list[Any] = []
        for tool in tools:
            name = getattr(tool, "name", None)
            if name is None and isinstance(tool, dict):
                name = tool.get("name")
            if isinstance(name, str) and name in self.allowed_tools:
                filtered.append(tool)
        return filtered


class ToolPermissionMiddleware(AgentMiddleware):
    """在模型调用前过滤工具，避免越权。"""

    def __init__(self, policy: ToolPermissionPolicy) -> None:
        self.policy = policy

    def wrap_model_call(self, request: ModelRequest, handler):
        filtered_tools = self.policy.filter_tools(request.tools)
        return handler(request.override(tools=filtered_tools))


AGENT_A_ALLOWED_TOOLS = {
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "glob",
    "grep",
    "execute",
    "write_todos",
    "task",
}

AGENT_BC_ALLOWED_TOOLS = {"ls", "read_file", "glob", "grep"}
