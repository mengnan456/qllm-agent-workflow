# QLLM-Agent Workflow

一语成策 xie2 的独立 Agent 流程演示。用户描述人员、任务及分配成本，Agent 抽取结构化草稿、校验原文证据、追问缺项，并在用户补充后恢复执行。输出为通过校验的当前草稿，供下游业务使用。

```mermaid
flowchart LR
    A[用户描述] --> B[抽取草稿]
    B --> C[校验当前版本]
    C -->|缺少信息| D[追问与暂停]
    D -->|同一线程恢复| E[更新草稿并递增版本]
    E --> C
    C -->|通过| F[交付结构化草稿]
```

- **工具调用**：后端根据状态构建工具声明，校验模型的工具名和参数。执行节点重新检查允许动作，并通过 `tool_call_id` 配对反馈。
- **草稿版本**：收到新输入后优先更新草稿。更新后递增 `draft_revision` 并重置 `validated_revision`。两者一致且没有新输入待处理时才能交付。
- **原文证据**：示例要求成本记录引用用户原话。校验器检查人员、任务、金额与引文，提示缺项。规则覆盖有限，复杂措辞和跨轮撤销语义仍需要进一步处理。
- **暂停恢复**：LangGraph 把追问交给 `interrupt`，用相同 `thread_id` 和 `Command(resume=...)` 继续运行。默认使用进程内 checkpointer，适合演示一次完整交互。

## 快速运行

需要 Python 3.11 或更新版本。

```bash
python -m pip install -e .
qllm-workflow
```

默认使用内置输入和模型响应，运行时无需模型服务。示例先接收「甲做盘点花 5 元」，发现其余成本缺失，发出追问。回复在补齐价格时将 5 元改为 3 元，最后输出 `status=ready`、`draft_revision=2` 和 `validated_revision=2`。

## 在自己的机器上部署 Qwen

上面的快速演示使用内置响应。想体验真实的模型调用，请在自己的机器上启动推理服务。下面以 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 为例。模型可以按显存调整，服务需要支持 Chat Completions 原生工具调用。

**1. 安装推理服务。** 在带兼容 GPU 的 Linux 环境中，按 [vLLM GPU 安装指南](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) 安装 vLLM。Windows 用户可以在支持 GPU 的 WSL2 环境中执行以下命令。建议在单独的 Python 环境安装 vLLM。

**2. 启动模型。** 在第一个终端运行以下命令。首次启动会下载模型权重。端口 `8000` 可换成你机器上的可用端口。`qwen-local` 是本次启动指定的服务模型名。工具调用参数见 [vLLM 工具调用文档](https://docs.vllm.ai/en/latest/features/tool_calling/)。

```bash
vllm serve Qwen/Qwen3-4B \
  --served-model-name qwen-local \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

**3. 运行 Agent。** 等模型启动后，在同一台机器的另一个终端进入本仓库目录。这里的 `API_BASE_URL` 和 `MODEL_NAME` 都对应你刚启动的服务。如果更改了服务端口或模型名，下方也要同步修改。

```bash
python -m pip install -e .
API_BASE_URL="http://localhost:8000"
MODEL_NAME="qwen-local"
curl -fsS "${API_BASE_URL}/v1/models"
qllm-workflow --api-url "${API_BASE_URL}/v1/chat/completions" --model "$MODEL_NAME"
```

可以用 `--input` 替换第一条用户消息。请提供人员、任务和以非负整数元计的成本。演示会追问缺失的成本项。示例证据规则识别「花 5 元」「成本为 5 元」「改为 3 元」等表达。

## 源码入口

| 文件 | 职责 |
| --- | --- |
| [workflow.py](src/qllm_workflow/workflow.py) | 状态、工具执行、证据核验、暂停恢复和最终交付 |
| [model.py](src/qllm_workflow/model.py) | 工具参数、原生工具调用协议、结构化抽取和一次格式修复 |
| [demo.py](src/qllm_workflow/demo.py) | 本地命令行、可复现测试输入及真实模型调用入口 |

本仓库为公开展示重组版。它沿用 xie2 的决策、执行、反馈及草稿版本机制，并简化了支持的问题类型、路由和运行环境。
