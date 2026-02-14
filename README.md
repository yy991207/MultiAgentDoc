# MultiAgentDoc

基于 `LangGraph + DeepAgent` 的多智能体需求开发文档工具。  
项目目标是输出“可执行开发文档”，而不是直接生成业务代码。

## 1. 环境创建与安装

### 1.1 创建 conda 环境

```bash
conda create -n deepagent python=3.11 -y
conda activate deepagent
```

### 1.2 安装依赖

在项目根目录执行：

```bash
pip install -e .
```

如果你不使用 `-e`，也可以直接：

```bash
pip install deepagents>=0.3.6 langgraph>=1.0.6 pyyaml>=6.0.3
```

## 2. 配置文件

仓库中提供了示例配置：`config.example.yaml`。

### 2.1 复制示例配置

```bash
cp config.example.yaml config.yaml
```

### 2.2 修改配置

重点字段：
- `llm.model`：模型名（例如 `qwen3-max-2026-01-23`）
- `llm.model_provider`：提供商（例如 `openai`）
- `llm.base_url`：阿里云兼容接口地址
- `llm.api_key`：你的密钥
- `pipeline.checklist`：Agent B 的审查清单
- `pipeline.use_mock`：是否使用 mock（本地调试可开）

注意：
- `config.yaml` 已在 `.gitignore` 中，不会推送到远程仓库。
- 请不要把真实密钥写入 `config.example.yaml`。

## 3. 执行项目

在项目根目录执行：

```bash
conda activate deepagent
PYTHONPATH=src python -m multi_agent_pipeline.cli --prompt "写一个电商登录模块的需求开发文档" --config config.yaml
```

可选参数：
- `--log-level INFO`：日志级别（`DEBUG/INFO/WARNING/ERROR`）
- `--no-sse`：关闭 SSE 流式输出

## 4. 运行流程（Human in the Loop）

先执行：
1. `Pre-Agent` 根据用户需求生成 A/B/C 的临时角色 Prompt
2. 用户确认 Pre-Agent 方案（可补充反馈）
3. 进入 `A -> B -> C` 主流程

每轮固定执行主流程：
1. `Agent A` 产出/修订目标内容
2. `Agent B` 按 checklist 挑刺
3. `Agent C` 评估 B 的问题是否合理

每轮结束后由你人工决策：
- `是否直接定稿？(y/n)`
- `是否进入新一轮 ABC 流程？(y/n)`

也就是：不做自动无限循环，是否继续完全由你控制。

临时 Prompt 文档会落到 `doc/.tmp/`，流程结束自动清理。

## 5. 记忆机制（已启用）

当前已启用 `checkpoint + 固定 thread_id`，每个 Agent 的会话记忆连续：
- Agent A: `agent_a_thread`
- Agent B: `agent_b_thread`
- Agent C: `agent_c_thread`

实现方式：
- 使用 `SqliteSaver` 作为 checkpointer
- checkpoint 文件落在 `doc/.checkpoint/agent_memory.sqlite`
- 每次模型调用都绑定对应 `thread_id`

## 6. 项目结构

```text
MultiAgentDoc/
├── src/
│   └── multi_agent_pipeline/
│       ├── __init__.py
│       ├── agents.py        # A/B/C agent 封装、Prompt 约束、流式调用
│       ├── cli.py           # 命令行入口、人工审阅交互、轮次控制
│       ├── config.py        # YAML 配置加载
│       ├── errors.py        # 统一错误码
│       ├── permissions.py   # A/B/C 工具权限白名单
│       ├── pipeline.py      # 单轮 A->B->C 的 LangGraph 流程
│       ├── pre_agent.py     # Pre-Agent：按需求生成 A/B/C 临时 Prompt
│       └── sse.py           # SSE 事件输出
├── config.example.yaml      # 配置模板
├── pyproject.toml
├── README.md
└── doc/
    └── 工作记录 - 2026 年 0212.md
```

## 7. 常见问题

### 6.1 为什么会看到很多 SSE chunk 输出？
因为当前默认开启了流式输出，方便观察每个 Agent 的实时文本结果。

### 6.2 如果流式中途断开怎么办？
已内置回退机制：流式失败会自动回退到普通调用，尽量保证流程继续执行。
