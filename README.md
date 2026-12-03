# dlong-agent

一个用 Python 编写、自己实现 Agent loop 的轻量工具调用框架。LLM 服务商通过适配器配置，工具通过注册表动态扩展。

## 特性

- **服务商可配置**：内置 OpenAI-compatible HTTP provider，可指向 OpenAI、LiteLLM、vLLM、Ollama 网关等；也可实现 `LLMProvider` 接口接入任意服务商。
- **内置工具**：`read_file`、`write_file`、`search_files`、`shell`。
- **工具可扩展**：通过 `ToolRegistry.register()` 添加自己的 Python 函数和 JSON Schema。
- **安全边界**：文件操作限制在 workspace；shell 有超时、输出限制和精简环境变量。
- **官方 SDK**：使用 `openai` SDK 处理模型请求，Agent 框架仍由项目自己实现。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
export OPENAI_API_KEY=...
dlong-agent "查看项目结构并总结"
```

指定兼容服务商：

```bash
dlong-agent --api chat-completions --base-url http://localhost:11434/v1 --model llama3.1 "读取 README.md"
```

禁用 shell：

```bash
dlong-agent --no-shell "只分析文件，不执行命令"
```

## 作为库使用

```python
from pathlib import Path
from dlong_agent.orchestration import Agent, AgentConfig
from dlong_agent.model import OpenAICompatibleProvider
from dlong_agent.tool import Tool, ToolContext, builtin_tools

provider = OpenAICompatibleProvider(
    model="gpt-4o-mini",
    base_url="https://api.openai.com/v1",
)
tools = builtin_tools(shell_enabled=False)

def count_lines(ctx: ToolContext, args: dict) -> dict:
    path = ctx.safe_path(args["path"], must_exist=True)
    return {"lines": len(path.read_text().splitlines())}

tools.register(Tool(
    name="count_lines",
    description="Count lines in a workspace file",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
    handler=count_lines,
))
agent = Agent(provider, tools, AgentConfig(workspace=Path.cwd()))
print(agent.run("统计 README.md 行数"))
```

### 接入新的 LLM 服务商

实现：

```python
class MyProvider:
    def complete(self, messages, tools=None):
        # 返回 dlong_agent.model.LLMResponse
        ...
```

然后直接传给 `Agent`。如果希望通过名称创建，可用：

```python
from dlong_agent.model import ProviderFactory
factory = ProviderFactory()
factory.register("my-provider", lambda **kw: MyProvider(**kw))
provider = factory.create("my-provider", endpoint="...")
```

## 三层架构

项目按职责拆分为三层：

```text
模型层 model/          Claude、GPT、DeepSeek 等；只负责 token 输入输出和协议适配
工具层 tool/           文件系统、终端、数据库、MCP 等；只负责原子环境操作
编排层 orchestration/  Agent loop、记忆、上下文裁剪、权限策略、重试与任务分发
```

依赖方向严格为：`orchestration -> model + tool`。模型层不知道工具如何执行，工具层不知道模型存在，所有记忆、上下文、权限和异常恢复都放在编排层。

- `model/base.py`：模型输入输出协议
- `model/openai.py`：OpenAI SDK / 中转站适配
- `tool/builtin.py`：内置原子工具和 workspace 安全边界
- `orchestration/memory.py`：会话记忆
- `orchestration/context.py`：上下文窗口策略
- `orchestration/policy.py`：工具权限策略
- `orchestration/retry.py`：暂时性模型请求错误的有限重试；SDK 自动重试已关闭
- `orchestration/agent.py`：主编排循环和串行工具调度

当前能力与边界：
- 记忆保存在单个 Agent 实例的内存中，跨 `run()` 保留；尚未实现磁盘持久化或长期记忆淘汰。
- 上下文按消息数预算裁掉最早的完整用户轮次，保留 system 与当前任务，不拆散工具调用链。不是 token 精确裁剪；当前任务本身超限时明确报错。
- 编排层使用 `allowed_tools` 白名单，并在执行前再次检查；`shell_enabled=False` 可阻止 shell，即使模型自行生成该调用。工具层仍保留路径等执行安全检查。
- 仅暂时性模型请求错误重试（默认最多重试两次）；不会重试工具，避免重复副作用。请求重试可能产生额外模型费用。
- 失败时回滚本轮对话记忆，不撤销已经执行的文件或 shell 操作。
- 目前单 Agent 串行执行；多任务调度器、数据库与 MCP 工具尚未实现，以后分别放入编排层和工具层。
- 同一 Agent 实例不是线程安全的；并行任务应使用独立实例。
- 统一使用 `dlong_agent.model`、`dlong_agent.tool`、`dlong_agent.orchestration`；旧兼容入口已删除。

## 设计说明

Agent 每一轮向 provider 发送消息和工具 schema；如果返回 tool calls，就解析 JSON 参数、执行工具、把结构化结果放回对话，直到返回最终文本或达到 `max_turns`。框架不把工具硬编码在 loop 中，因此新增工具不需要修改 Agent。

> shell 工具可以执行当前用户权限下的命令。生产环境建议默认关闭，或在外层增加审批、命令白名单和容器隔离。

## 测试

```bash
python -m unittest discover -s tests -v
```

## LLM 模块与协议配置

Provider 实现统一位于 `src/dlong_agent/model/`：
- `base.py`：统一消息、响应和 Provider 协议。
- `openai.py`：官方 OpenAI SDK 适配，支持 Responses 和 Chat Completions。
- `factory.py`：服务商注册工厂。
- `scripted.py`：离线测试 Provider。

更新依赖后启动（不会自动启动服务）：

```bash
source .venv/bin/activate
python3 -m pip install -e .
dlong-agent --api responses --model "中转站支持的模型名称"
```

CLI 默认使用 Responses，读取 `OPENAI_BASE_URL`、`OPENAI_API_KEY`；可用 `DLONG_API`、`DLONG_MODEL` 设置默认协议和模型。base URL 不包含末尾的 `/responses` 或 `/chat/completions`。

Chat Completions 使用该接口对应的网关前缀：

```bash
dlong-agent --api chat-completions --base-url "https://your-gateway/v1" --model "模型名称"
```

库调用与 CLI 统一默认使用 Responses；也可显式指定：

```python
provider = OpenAICompatibleProvider(model="模型名称", api="responses")
```

SDK 不会自动探测或切换接口。Responses 工具调用会转换为框架统一格式，并在下一轮回传 call_id、工具输出及 reasoning 等原始输出条目。
