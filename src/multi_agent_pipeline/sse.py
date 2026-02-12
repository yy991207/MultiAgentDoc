"""SSE 输出工具。"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, TextIO


@dataclass(slots=True)
class SsePrinter:
    """把事件按 SSE 格式输出到标准输出。"""

    enabled: bool = True
    output: TextIO | None = None

    def emit(self, event: str, data: dict[str, Any]) -> None:
        if not self.enabled:
            return
        output = self.output or sys.stdout
        payload = json.dumps(data, ensure_ascii=False)
        output.write(f"event: {event}\n")
        output.write(f"data: {payload}\n\n")
        output.flush()
