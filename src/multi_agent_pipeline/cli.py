"""CLI 入口。"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from .agents import build_agent_client
from .config import load_config
from .errors import AppError, ErrorCode
from .pipeline import build_pipeline
from .pre_agent import PromptPlan, build_pre_agent_planner
from .sse import SsePrinter

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多智能体协作文档流程 MVP")
    parser.add_argument("--prompt", required=False, help="用户需求")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--log-level", default="INFO", help="日志级别: DEBUG/INFO/WARNING/ERROR")
    parser.add_argument("--no-sse", action="store_true", help="关闭 SSE 流式输出")
    return parser.parse_args()


def _setup_logging(log_level: str) -> None:
    level_name = log_level.upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )


def _print_step_progress(step_index: int, node_name: str, node_update: dict[str, Any]) -> None:
    update_keys = ",".join(node_update.keys()) if node_update else "-"
    print(f"[进度] step={step_index} node={node_name} updates={update_keys}")


def _confirm_requirement(agent_client, user_prompt: str) -> str:
    feedback = ""
    for _ in range(5):
        summary = agent_client.clarify_requirement(user_prompt=user_prompt, feedback=feedback)
        print("\n[Agent A 需求理解]\n")
        print(summary)

        answer = input("\n需求是否理解准确？(y/n): ").strip().lower()
        if answer == "y":
            return summary
        feedback = input("请输入补充说明: ").strip()

    return summary


def _ask_yes_no(question: str, default_no: bool = True) -> bool:
    raw = input(question).strip().lower()
    if raw == "y":
        return True
    if raw == "n":
        return False
    return not default_no if raw == "" else False


def _save_final_doc(workspace_root: Path, content: str) -> Path:
    doc_dir = workspace_root / "doc"
    doc_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_path = doc_dir / f"最终开发文档-{timestamp}.md"
    output_path.write_text(content, encoding="utf-8")
    return output_path


def _save_temp_prompt_doc(workspace_root: Path, content: str) -> Path:
    temp_dir = workspace_root / "doc" / ".tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_path = temp_dir / f"pre-agent-prompts-{timestamp}.md"
    output_path.write_text(content, encoding="utf-8")
    return output_path


def _cleanup_temp_prompt_doc(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.exists():
            path.unlink()
        if path.parent.exists() and not any(path.parent.iterdir()):
            path.parent.rmdir()
    except Exception as exc:  # noqa: BLE001
        logger.warning("cleanup_temp_prompt_doc_failed | error=%s path=%s", exc, path)


def _confirm_pre_agent_plan(pre_agent, user_prompt: str, workspace_root: Path) -> tuple[PromptPlan, Path]:
    feedback = ""
    temp_doc_path: Path | None = None
    final_plan: PromptPlan | None = None
    for _ in range(5):
        plan = pre_agent.plan(user_prompt=user_prompt, feedback=feedback)
        temp_doc_content = plan.to_markdown()
        if temp_doc_path is None:
            temp_doc_path = _save_temp_prompt_doc(workspace_root, temp_doc_content)
        else:
            temp_doc_path.write_text(temp_doc_content, encoding="utf-8")
        print("\n[Pre-Agent 方案预览]\n")
        print(f"目标内容: {plan.content_goal}")
        print(f"Agent A 角色: {plan.agent_a_prompt}")
        print(f"Agent B 角色: {plan.agent_b_prompt}")
        print(f"Agent C 角色: {plan.agent_c_prompt}")
        print(f"输出要求: {plan.output_requirements}")
        print(f"临时文件: {temp_doc_path}")
        if _ask_yes_no("\nPre-Agent 方案是否可用？(y/n): "):
            final_plan = plan
            break
        feedback = input("请输入你对 Pre-Agent 的补充要求: ").strip()

    if final_plan is None:
        final_plan = plan
    if temp_doc_path is None:
        temp_doc_path = _save_temp_prompt_doc(workspace_root, final_plan.to_markdown())
    return final_plan, temp_doc_path


def main() -> int:
    args = _parse_args()
    temp_prompt_doc_path: Path | None = None

    try:
        _setup_logging(args.log_level)
        config = load_config(args.config)
        workspace_root = Path(config.workspace.root)
        sse_printer = SsePrinter(enabled=not args.no_sse)

        user_prompt = args.prompt or input("请输入需求: ").strip()
        pre_agent = build_pre_agent_planner(config=config, sse_callback=sse_printer.emit)
        prompt_plan, temp_prompt_doc_path = _confirm_pre_agent_plan(
            pre_agent=pre_agent,
            user_prompt=user_prompt,
            workspace_root=workspace_root,
        )
        agent_client = build_agent_client(
            config=config,
            workspace_root=workspace_root,
            prompt_plan=prompt_plan,
            sse_callback=sse_printer.emit,
        )
        clarified_requirement = _confirm_requirement(agent_client, user_prompt)

        graph = build_pipeline(agent_client=agent_client)
        state_snapshot = {
            "user_prompt": user_prompt,
            "clarified_requirement": clarified_requirement,
            "checklist": config.pipeline.checklist,
            "demo_doc": "",
            "issues": [],
            "c_judgement": "unreasonable",
            "c_reason": "",
            "final_doc": "",
        }
        logger.info("pipeline_start | checklist_count=%s", len(config.pipeline.checklist))

        round_index = 1
        while True:
            logger.info("round_start | round=%s", round_index)
            print(f"\n[轮次 {round_index} 开始]\n")

            for step_index, event in enumerate(graph.stream(state_snapshot, stream_mode="updates"), start=1):
                for node_name, node_update in event.items():
                    if isinstance(node_update, dict):
                        state_snapshot.update(node_update)
                        _print_step_progress(step_index, node_name, node_update)
                        logger.info(
                            "pipeline_update | round=%s step=%s node=%s update_keys=%s",
                            round_index,
                            step_index,
                            node_name,
                            list(node_update.keys()),
                        )

            print("\n[Agent A 当前文档]\n")
            print(state_snapshot.get("demo_doc", ""))
            print("\n[Agent B 问题列表]\n")
            issues = state_snapshot.get("issues", [])
            if issues:
                for idx, issue in enumerate(issues, start=1):
                    print(f"{idx}. {issue}")
            else:
                print("无")

            print("\n[Agent C 判定]\n")
            print(f"judgement={state_snapshot.get('c_judgement', '')}")
            print(f"reason={state_snapshot.get('c_reason', '')}")

            if _ask_yes_no("\n是否直接定稿？(y/n): "):
                state_snapshot["final_doc"] = state_snapshot.get("demo_doc", "")
                break

            if not _ask_yes_no("是否进入新一轮 ABC 流程？(y/n): "):
                state_snapshot["final_doc"] = state_snapshot.get("demo_doc", "")
                break

            round_index += 1

        print("\n[最终输出]\n")
        print(state_snapshot.get("final_doc", ""))
        saved_path = _save_final_doc(
            workspace_root=workspace_root,
            content=state_snapshot.get("final_doc", ""),
        )
        print("\n[文档已保存]\n")
        print(saved_path)
        print("\n[判定说明]\n")
        print(state_snapshot.get("c_reason", ""))
        return 0
    except AppError as exc:
        print(f"失败: {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"失败: [{ErrorCode.PIPELINE_FAILED}] {exc}")
        return 3
    finally:
        _cleanup_temp_prompt_doc(temp_prompt_doc_path)


if __name__ == "__main__":
    raise SystemExit(main())
