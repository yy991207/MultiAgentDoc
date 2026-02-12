# MultiAgentDoc

基于 `LangGraph + DeepAgent` 的多智能体需求开发文档流程工具。

## 运行环境

```bash
conda activate deepagent
```

## 启动

```bash
PYTHONPATH=src python -m multi_agent_pipeline.cli --prompt "你的需求" --config config.yaml
```

流程为单轮 `A -> B -> C`，每轮结束由人工决定：
- 是否直接定稿
- 是否继续下一轮 ABC
