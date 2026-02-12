"""配置加载。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import AppError, ErrorCode


@dataclass(slots=True)
class LLMConfig:
    model: str
    model_provider: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.1

    @property
    def full_model_name(self) -> str:
        """返回 deepagents 可识别的 provider:model 格式。"""
        if ":" in self.model:
            return self.model
        if self.model_provider:
            return f"{self.model_provider}:{self.model}"
        # qwen 常见是 OpenAI 兼容接口，这里做默认兜底，避免 provider 推断失败。
        if self.model.lower().startswith("qwen"):
            return f"openai:{self.model}"
        return self.model

    @property
    def resolved_provider(self) -> str | None:
        if ":" in self.model:
            return self.model.split(":", 1)[0]
        if self.model_provider:
            return self.model_provider
        if self.model.lower().startswith("qwen"):
            return "openai"
        return None

    @property
    def resolved_model_name(self) -> str:
        if ":" in self.model:
            return self.model.split(":", 1)[1]
        return self.model


@dataclass(slots=True)
class PipelineConfig:
    use_mock: bool = True
    checklist: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.checklist is None:
            self.checklist = [
                "功能点描述完整",
                "异常场景覆盖",
                "业务逻辑设计合理",
                "可执行步骤清晰",
            ]


@dataclass(slots=True)
class WorkspaceConfig:
    root: str = "."


@dataclass(slots=True)
class AppConfig:
    llm: LLMConfig
    pipeline: PipelineConfig
    workspace: WorkspaceConfig


def _require_dict(raw: Any, name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise AppError(ErrorCode.CONFIG_INVALID, f"{name} 必须是对象")
    return raw


def _optional_dict(raw: Any, name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    return _require_dict(raw, name)


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise AppError(ErrorCode.CONFIG_INVALID, f"配置文件不存在: {config_path}")

    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    data = _require_dict(data, "root")

    llm_raw = _require_dict(data.get("llm", {}), "llm")
    pipeline_raw = _optional_dict(data.get("pipeline", {}), "pipeline")
    workspace_raw = _optional_dict(data.get("workspace", {}), "workspace")

    model = llm_raw.get("model")
    if not isinstance(model, str) or not model.strip():
        raise AppError(ErrorCode.CONFIG_INVALID, "llm.model 不能为空")

    llm = LLMConfig(
        model=model,
        model_provider=str(llm_raw["model_provider"]) if llm_raw.get("model_provider") else None,
        base_url=str(llm_raw["base_url"]) if llm_raw.get("base_url") else None,
        api_key=str(llm_raw["api_key"]) if llm_raw.get("api_key") else None,
        temperature=float(llm_raw.get("temperature", 0.1)),
    )
    pipeline = PipelineConfig(
        use_mock=bool(pipeline_raw.get("use_mock", True)),
        checklist=[str(item) for item in pipeline_raw.get("checklist", [])]
        if isinstance(pipeline_raw.get("checklist", []), list)
        else None,
    )
    workspace = WorkspaceConfig(root=str(workspace_raw.get("root", ".")))

    return AppConfig(llm=llm, pipeline=pipeline, workspace=workspace)
