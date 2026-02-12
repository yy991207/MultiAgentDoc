"""统一错误定义。"""

from dataclasses import dataclass
from enum import Enum


class ErrorCode(str, Enum):
    """标准化错误码，便于排查问题来源。"""

    CONFIG_INVALID = "CONFIG_INVALID"
    LLM_CALL_FAILED = "LLM_CALL_FAILED"
    PIPELINE_FAILED = "PIPELINE_FAILED"


@dataclass(slots=True)
class AppError(Exception):
    """业务异常，统一携带 code 和 message。"""

    code: ErrorCode
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"
