# dlong-agent

Python 自实现 Agent 框架：模型层处理协议与生成，工具层执行原子操作，编排层管理路由、上下文、分阶段任务与权限。使用官方 `openai` SDK，不依赖第三方 Agent 框架。

## 安装与启动

需要 Python 3.11+（使用标准库 `tomllib`）。在仓库目录安装并编辑仓库自带的 `dlong.toml`：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
export OPENAI_API_KEY="<your-openai-api-key>"   # 密钥只从环境变量读取
dlong-agent
# 可选的一次性任务；不传任务即进入交互模式
dlong-agent "总结当前项目"
```

**所有启动配置都在 dlong.toml 中。** CLI 仅保留可选任务文本、`--session <session_id>`，以及两个允许覆盖配置的参数：`--workspace` 和 `--model`；其余一律以配置文件为准。默认读取启动时当前目录下的 `dlong.toml`；也可一次性设置 `export DLONG_CONFIG=/absolute/path/dlong.toml`。相对的 `DLONG_CONFIG` 从启动目录解析，不搜索父目录、不叠加多个配置。缺失文件会报错，不会悄悄在错误工作区启动。安装包不会替用户创建配置；从其他目录运行时请复制仓库模板或指定 `DLONG_CONFIG`。

例如编辑配置后，无需反复输入 workspace / verbose 等参数：

```toml
[model]
provider = "openai"
# model = "gpt-5.5"
# base_url = "https://your-gateway/v1"
api = "responses"
no_temperature = false

[agent]
# Agent 执行参数仅放在本节
max_turns = 15
max_plan_repairs = 1
max_tool_calls = 100
[session]
workspace = "../pi"
max_context_messages = 100
# compact_tool_output_chars = 2000

[logging]
enabled = true
content = false
verbose = true
# directory = ".dlong/logs"
```

`session.workspace` 应设置为本机已存在的项目目录；上面 `../pi` 仅是示例。**显式工作区、日志目录和会话库的相对路径基于配置文件所在目录；省略 workspace 则使用启动目录**；绝对路径与 `~` 也支持。工作区必须已存在。省略 `logging.directory` 时日志仍默认写入工作区的 `.dlong/logs`，而显式目录不随 workspace 改变。会话库默认在 workspace 的 `.dlong/sessions.sqlite3`，显式 `session.session_db` 相对配置目录解析。TOML 不支持 null，可选值应删掉或注释。

旧 `agent.workspace` / `agent.session_db` / 上下文预算键不做兼容，请迁移到 `[session]`。未知配置节/键、错误类型（包括用布尔值冒充整数）、无效范围及协议组合在创建 Provider 前报错。凭据只能使用 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` 环境变量，不接受配置文件内的 `api_key`。

| 原配置参数 | TOML 配置项 |
|---|---|
| `--provider`, `--model`, `--base-url`, `--api` | `model.provider`, `model.model`, `model.base_url`, `model.api` |
| `--max-output-tokens`, `--no-temperature` | `model.max_output_tokens`, `model.no_temperature` |
| `--workspace` | `session.workspace` |
| `--max-turns`, `--max-tool-calls`, `--max-plan-repairs` | `agent.max_turns`, `agent.max_tool_calls`, `agent.max_plan_repairs` |
| `--max-context-messages`, `--compact-tool-output-chars` | `session.max_context_messages`, `session.compact_tool_output_chars` |
| `--log-dir`, `--no-file-log`, `--log-content` | `logging.directory`, `logging.enabled = false`, `logging.content = true` |
| `--verbose` | `logging.verbose` |

整数范围：`max_turns >= 1`、`max_tool_calls >= 0`、`max_plan_repairs >= 0`、`max_context_messages >= 2`、`compact_tool_output_chars >= 100`、`max_output_tokens >= 1`。默认值见模板；省略输出压缩配置即不压缩。

`base_url` 不包含末尾 `/responses` 或 `/chat/completions`。默认使用 Responses；切换协议请设置 `model.api = "chat-completions"` 和对应网关前缀。CLI 自动识别用户意图；路由、规划和执行共享同一个 Provider 实例。网关必须支持所选模型的工具调用和严格 JSON Schema。路由失败不会绕过分类执行工具。

## 架构

```python
from dlong_agent import SessionAgent, Session, SessionConfig

# 新建会话，或按 session_id 恢复历史对话
session = Session(SessionConfig(workspace=...))          # 或 Session.load(config, session_id)
agent = SessionAgent(model, session)                     # 绑定模型与会话
terminal = Terminal(agent, verbose=True)          # 终端处理输入输出
terminal.run("分析这个项目")
```

```text
model/           Provider、SDK 协议适配、结构化输出
tool/            Tool / ToolRegistry / ToolBundle、内置工具与能力声明
agent/           内核：session_agent（绑定门面）、context（投影）、router、
                 strategies、loop、executor、session、run_state
store/           用户持久化数据：SQLite 会话快照 + append-only 记录日志
utils/           公共纯函数：JSON、展示格式化、工作区校验
terminal.py      终端层：ConsoleOutput（输出端口）与 Terminal（会话驱动）
```

核心设计：

- **Session = append-only 记录日志**。快照只保存配置与运行状态，**不持久化上下文**；
  恢复时由记录日志投影重建（`agent/context.py`）。
- **上下文是投影 + 固定窗口**。`Context` 只把最近 `max_context_messages` 条消息
  （默认 10）原样传给模型；更早的历史去掉工具调用/结果后实时摘要成 summary——
  只存内存、不写记录，重启后按需重新生成。摘要输入超上限时从最旧丢弃。
- **头部固定以命中缓存**。system + 资料块 + 摘要 + 历史是字节级稳定的缓存区；
  系统时间和策略指令放尾部易变区，绝不污染前缀。裁剪只丢完整旧轮，工具配对不拆散。
- **路由一次**。每个任务先一次结构化模型调用分类（direct_chat / single_tool /
  complex_plan / clarify），按路由加载对应执行形态。
- **计划是工作记忆**。complex_plan 先一次结构化调用生成步骤（`RunState.plan`），
  执行中模型通过 `update_plan` 工具维护状态（内核校验，不占工具预算）；
  当前计划渲染在上下文尾部，随快照持久化。
- **副作用安全**。工具执行前先落 `tool_started` 记录；崩溃重启后“结果未知”的调用
  绝不自动重放，转人工核实。

```mermaid
flowchart TD
    CLI["CLI：配置与组装"] --> T["Terminal：输入输出与人工回复"]
    CLI --> A["SessionAgent：绑定 (model, session)"]
    T --> A
    A --> SE["Session：session_id / workspace / 记录日志 / 存储"]
    A --> CTX["Context：记录投影 + 资料块 + 窗口 + 实时摘要"]
    A --> R["StructuredRouter：一次模型调用路由"]
    A --> RS["RunState：当前任务的工作记忆"]
    A --> L["AgentLoop：模型与工具循环"]
    L --> E["ToolExecutor：权限校验与执行"]
    L --> M["Model：统一 Provider 接口"]
    SE --> STORE["SessionStore：SQLite 快照 + 记录日志"]
```

`Session` 持有 session_id、只读 workspace、append-only 记录日志、存储与输出端口；`SessionAgent` 绑定 (model, session)，持有路由、策略、执行循环与工具集；`RunState` 是当前任务的工作记忆——进度、预算、人工边界，随会话快照持久化。

`Context` 从记录日志投影上下文：命名资料块 + 历史摘要 + 窗口内消息，头部字节稳定以命中前缀缓存；`ToolExecutor` 是唯一的工具执行关口（权限 → 审批 → 执行）。公共入口 `dlong_agent`；扩展指南见 [编排维护指南](docs/architecture.md)。

## 按意图执行

| 意图 | 执行方式 |
|---|---|
| `direct_chat` | 无工具、流式直答，目标 temperature=0.7 |
| `clarify` | 无工具澄清，不执行环境操作 |
| `single_tool` | 选取最多 5 个候选工具；temperature=0、tool_choice=auto 做一次决策；执行本批调用；撤掉全部工具后综合回答 |
| `complex_plan` | 独立结构化规划，再根据当前步骤目标、指定工具组与必要前序产出逐步执行；连续失败触发有限重规划 |

`single_tool` 表示一轮工具决策，不再表示整个任务只能调用一个工具。默认候选选择器为可替换的词法选择，不保证语义最优；可用工具不足 3 个时不会虚构工具。

仅显式标记 `parallel_safe` 的工具允许安全批次并行；列目录/读文件/搜索可并行，写文件/Shell 默认串行。结果按调用顺序回写，不自动重试有副作用的工具。自定义工具对并行安全声明负责。

复杂计划是有序、串行执行计划，依赖只能引用前序步骤，**不是完整 DAG 并发调度器**。简单路由执行轮次最多 3、复杂路由最多 15（`agent.max_turns` 可进一步收紧）。执行轮次之外最多预留 1 次无工具综合/阶段性交付请求，单独计入 `finalizations`，所以并非所有模型请求总数严格等于轮次上限。达到执行上限后不允许继续副作用操作。模型生成的完成说明不是独立验证结果。

步骤上下文隔离不是 OS 沙箱。自定义 Python handler 仍属于受信任扩展，需自行遵守权限与预算。

## 模型配置与流式输出

编辑 `[model]` 中的 `provider`、`model`、`base_url`、`api` 与 `no_temperature`；需要 stderr 元数据时设置 `logging.verbose = true`。共享 Provider 不共享上下文：路由使用受限历史预览，规划与步骤执行分别构建输入，每个计划步骤使用独立消息历史。只向可信网关发送信息。

模型层支持 `complete(..., stream=True, temperature=..., tool_choice=..., on_delta=...)`；SDK 聚合完整响应后才解析执行工具，流式回调只保留在 Provider 调用边界。Session 在入口一次绑定 `output`，运行时通过 `emit` / `deliver` 访问它；纯文本格式化函数从 `presentation` 直接 import。模型层不打印。简单问答、澄清、单工具综合和复杂任务最终总结均支持流式展示；工具决策、规划和步骤执行的内部响应不直接展示。预算耗尽导致步骤内部已经完成最终交付时，返回的阶段性结果只对外发送一次，不额外请求模型。流式响应已输出部分文本后发生网络错误，不自动重试以免重复输出。`logging.verbose` 是元数据事件，不是流式开关。

不支持 temperature 的模型请使用 `model.no_temperature = true`，该设置统一作用于所有阶段；不会在收到 400 后盲目重试。

### Claude / Anthropic 原生 Messages API

凭据继续从环境读取：

```bash
export ANTHROPIC_API_KEY="你的密钥"
# 可选：支持 Anthropic 原生 Messages 的可信网关
export ANTHROPIC_BASE_URL="https://your-anthropic-gateway"
dlong-agent "总结当前项目"
```

运行前将配置中的整个 `[model]` 节改为（不要保留 OpenAI 的 `api` 字段）：

```toml
[model]
provider = "anthropic"
model = "claude-sonnet-4-5"
max_output_tokens = 4096
no_temperature = false
```

Anthropic 使用官方 `anthropic` SDK，默认模型 `claude-sonnet-4-5`、默认地址 `https://api.anthropic.com`、默认每次输出上限 4096 tokens。`model.max_output_tokens` 只适用于 Anthropic；过小可能使路由或规划截断。`model.api` 仅适用于 OpenAI，不能与 Anthropic 一起使用，即使值为 responses 也不行。

模型与地址一律以 dlong.toml 为准：`model.model` / `model.base_url` 省略时使用 Provider 默认值（OpenAI 为 `gpt-5.5` / `https://api.openai.com/v1`）。密钥只从 `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` 环境变量读取。Anthropic base URL 应为根地址或网关前缀，不是完整 `/v1/messages` 端点；末尾 `/v1` 会规范化，由 SDK 添加一次 `/v1/messages`。

路由、规划、执行共用同一个 Provider 实例，但上下文仍隔离。原生 `tool_use` / `tool_result` 自动转换，多个工具结果合并为同一 user 消息；完整原生助手块（含 thinking/signature）通过 `provider_items` 保留用于后续回合，不输出思考块。不要把不同 Provider 的原生历史混用。

结构化输出使用原生 `output_config.format = {type: "json_schema", schema: ...}`，不是提示词 JSON 模式。官方 SDK `transform_schema` 将 API 不支持的约束（如字符串长度、数组上限）放入 schema 描述，服务端严格约束转换后的 schema，路由/规划继续在本地验证完整限制。模型与网关必须支持此原生结构化能力；仅支持 OpenAI 兼容协议的网关不能用于此 Provider。拒绝、截断、空输出和不支持的接口直接报错，不自动降级。官方参考：[Structured outputs](https://platform.claude.com/docs/en/docs/build-with-claude/structured-outputs)、[Python SDK](https://github.com/anthropics/anthropic-sdk-python)。

库调用：`from dlong_agent.model import AnthropicProvider`，或 `ProviderFactory().create("anthropic", model="claude-sonnet-4-5", max_tokens=4096)`。SDK 自动重试关闭，由编排层统一决定重试；部分流式文本输出后不重试。

## 路由上下文与安全

Router 从 ConversationContext 取得当前问题、短历史视图和 workspace 简介，不另存一套 completed_turns。规划、步骤执行、最终汇总选择不同资料和历史，不把整个仓库、工具日志或全部 Skill 一次塞入每个请求。

workspace 在会话启动时解析一次：显式配置使用配置值，省略使用启动时 `pwd`。项目材料与工具返回属于资料，不提升为系统指令。配置中的目录不是已读取的源码，也不是操作系统沙箱。

“分析一下这个项目，这项目主要干嘛的”中的“这个项目”默认指 `session.workspace`。此类分析通常需要 `complex_plan` 先列目录、再读取相关说明和源码；仅询问项目目录可直接利用已知路径回答。路由仍由 LLM 分类，不做中文关键词硬编码，离线测试验证提示词契约和脚本化执行，不保证任意模型每次分类正确。

```bash
# 先在配置中设 session.workspace = "../pi"、logging.verbose = true
dlong-agent '分析一下这个项目，这项目主要干嘛的'
```

`session.workspace` 必须是已存在的目录，CLI 在创建 Provider 前验证，库入口 `Session` 也验证；缺失目录或文件路径抛出 `ConfigurationError`，不发送模型请求。首次回答前会先等待一次结构化路由请求；`logging.verbose` 将输出 `[route_selected] ... route=complex_plan` 等元数据，便于区分路由等待与主模型执行，不输出用户输入和工具参数。

内置环境工具共 5 个：`list_directory`、`read_file`、`write_file`、`search_files`、`shell`。`list_directory` 是只读、非递归工具，默认最多 200 个条目，`max_entries` 可设为 1–1000；超出返回 `truncated=true`。条目只含名称和类型，不跟随目录中的符号链接，也不披露链接目标；请求路径解析后必须在工作区内。目录枚举按边界停止，返回子集按名称排序，截断不代表整个目录按名称排序的前 N 项。白名单排除 `shell` 后仍可列目录并读文件完成项目分析。

严格 schema：Chat Completions 使用 `response_format.json_schema`，Responses 使用 `text.format`，均启用 `strict`；本地再次验证枚举、额外字段、重复键、拒绝与不完整输出，不降级为普通 JSON mode。

环境工具执行权限始终检查全局白名单。模型指令、意图选择和子任务都不能扩大权限。Shell 默认注册，是否允许调用统一由 `agent.allowed_tools` 控制；Shell 和写文件默认需要人工审批，审批范围由 `agent.approval_required_tools` 控制。Shell 具有宿主用户权限，并非沙箱；生产环境需额外隔离和审批。

如需禁止 Shell，可显式配置不包含 `shell` 的工具白名单（这不代表只读，`write_file` 仍可写入）：

```toml
[agent]
allowed_tools = ["list_directory", "read_file", "write_file", "search_files"]
```

## 扩展与库调用

```python
from dlong_agent.model import OpenAICompatibleProvider
from dlong_agent.orchestration import Agent, AgentConfig, Session, SessionConfig

provider = OpenAICompatibleProvider(model="模型名称")
agent = Agent(provider, AgentConfig())
session = Session(SessionConfig())
result = agent.run(session, "读取项目说明并总结")
print(result)
```

- `Session`：会话状态、工作区、上下文、输出和持久化的唯一宿主。
- `Agent`：可复用的执行能力与路由调度，不保存会话和输出状态。
- `AgentLoop`：模型轮次、上下文、重试与无工具最终交付，不包含意图和计划判断。
- `ToolsLoop`：工具批次、预算、结果回写。
- `RunContext`：每次任务独立的预算、事件、取消、状态保存与执行依赖。
- `ConversationContext` / `ContextView`：组织资料、历史、请求与完整原始记录。
- `ToolsetPolicy`：工具集与调用约束，只能收紧全局权限。
- `StrategyRegistry` / `IntentStrategy`：注册不同意图处理器，无需在循环里堆叠路由判断。

环境工具用 `ToolRegistry.register(Tool(...))` 扩展。Provider 用 `LLMProvider.complete` 协议扩展；结构化 Provider 额外实现 `complete_structured`。不支持流式选项的传统 Provider 可以继续非流式执行；不会假装已实现流式。

自定义 Router 使用 `decide(user_input, context, ...)` 获取会话视图；不再使用 HostContext 注入和独立完成轮次列表。工具权限始终由运行时过滤，Router 没有执行能力。

Agent 默认使用 StructuredRouter，库调用与 CLI 均执行四路由（direct_chat、clarify、single_tool、complex_plan），无需在 CLI 再注入工具或 Router。复杂任务统一使用结构化 planner 与串行 executor，已删除 `AgentConfig.planning`、CLI `--planning`、内置 `update_plan` 控制工具和 `TaskPlan.update()`；不会默默兼容这些旧入口。原 `actions.py` 已拆分为三个处理器。

## 上下文、人工接入与持久化

```toml
[agent]
# 默认写文件与 Shell 需要审批；空数组表示显式关闭这些调用的人工确认
approval_required_tools = ["write_file", "shell"]
review_before_completion = false
[session]
# 输入预算由调用方扣除输出预留和余量后设置；未知模型不自动猜窗口
input_token_budget = 24000
# CLI 默认使用 workspace 下的 .dlong/sessions.sqlite3
# session_db = ".dlong/sessions.sqlite3"
```

- `ConversationContext.set_block(name, text)` 插入项目资料、记忆或 Skill 信息；`ContextView` 决定本阶段选择什么。
- 原始记录保留用户问题、模型可见回复、工具调用参数、工具实际返回、人工决定和最终结论。裁剪、总结、失败恢复不删除这些记录；工具本身已截断的输出不会凭空还原。
- `input_token_budget` 包含消息与工具定义的保守估算，不是提供方精确 token 计数。旧完整交互可以整理和总结，当前目标和调用/结果配对不能被破坏。
- 总结通过 Runtime 发起无工具模型请求，并计入维护调用；Context 不隐式调用模型。
- `agent.start(session, prompt)` 返回 `RunResult`；`waiting_input` 时展示 `requests`，调用 `agent.resume(session, run_id, replies)` 继续。`HumanReply` 从 `dlong_agent.orchestration` 导入。
- `clarify` 等待需求补充，`approve` 等待具体操作批准，`review` 等待成果接受或修改。工具被禁止时，审批不能提升权限。
- `agent.run(session, prompt)` 是同步便利入口，遇到人工接入会抛出 `RunPaused`，不默认批准。
- CLI 交互模式会展示问题；重启后可输入 `dlong-agent --session <session_id> '/resume <run_id>'` 继续。非交互输入只显示待决请求，不读入一个隐式 yes。
- SQLite 会话库按 session_id 保存历史与当前运行检查点；JSONL 日志路径按 run_id 命名。会话库包含原始正文，不是脱敏日志，请保护存储目录。库调用可显式设置 `SessionConfig.session_db`；未设置时只支持当前进程内恢复。
- 外部副作用与本地保存不是一个事务。重启时工具状态未知不能自动重复执行；取消和上下文恢复不撤销已经发生的文件、Shell 或外部操作。
- Agent 可以复用以驱动不同 Session；同一 Session 受互斥保护，不支持跨 Provider 无损迁移原生历史；自动长期记忆、通用图引擎和后台多 Agent 调度暂不实现。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

测试使用离线模型/SDK/HTTP 模拟，不访问真实中转站。

## 诊断日志（JSONL）

CLI 默认会为每次任务写一份诊断日志，位置为工作区下的 `.dlong/logs/<task_id>.jsonl`（例如从 `../pi` 工作区运行时为 `../pi/.dlong/logs/...`），并在 stderr 打印路径。日志记录 UTC 时间、任务序号、路由/模型阶段、计划校验原因、步骤状态、工具调用计数和安全元数据；默认不写用户输入、模型正文、工具参数或工具输出。

在 `[logging]` 节配置 `enabled = false` 可完全关闭文件日志；`directory = "/var/tmp/dlong-logs"` 指定可信日志目录；`content = true` 显式启用有界、已脱敏正文。

`logging.content = true` 仅提供诊断便利，不能保证识别所有秘密；已配置的 API key、常见 `Bearer`/`sk-` 令牌以及敏感键名会被脱敏。每条正文记录有长度上限并带有截断标记。日志写入失败只会向 stderr 发出一次警告，不会重试模型请求、重新执行工具或替换原始错误。日志目录应由用户信任并妥善保护。

## 工具安全边界

内置工具在调用前使用官方 `jsonschema` Draft 2020-12 校验参数；schema 注册与调用都拒绝无效 schema，并且只允许文档内 `$ref`（不会联网获取远程 schema）。内置对象 schema 默认拒绝未声明属性，写入内容最多 200,000 个字符。

- `read_file` 以 `max_chars + 1` 个字符的有界读取检测截断，默认 100,000 个字符、最多 200,000 个字符。
- `search_files` 不跟随符号链接，并跳过 `.git`、`.venv`、`.dlong`；最多扫描 10,000 个目录项、1,000 个文件、每文件 200,000 字节、总计 2,000,000 字节，递归深度最多 64 层。结果最多 200 条（由 `max_results` 控制）。这些是资源上限，不是完整索引保证。
- `write_file` 先在目标同目录创建临时文件，再原子发布：默认通过硬链接避免覆盖既有文件，`overwrite=true` 使用 `os.replace`；失败会清理临时文件。
- `shell` 默认超时 15 秒、最多 30 秒；stdin 为 `DEVNULL`，环境仅保留 `PATH` 与 `LANG`，输出分别最多保留 20,000 字节。POSIX 下超时会终止整个进程组；非零退出和超时会保留有界输出及返回码。Shell 运行于宿主用户权限，**不是沙箱**。

这些边界不承诺防御对抗性文件系统 TOCTOU（例如并发替换路径）；正则表达式的 CPU 时间也未单独设限。调用失败不会撤销已经发生的文件或 Shell 副作用。

## 计划修正与可靠性交付

计划 JSON 或业务校验失败后，默认允许 Planner 修正一次，携带具体校验原因与有界的错误计划。每次修正消耗模型执行轮数；在计划合法之前不会执行工具，不会扩大允许工具集合。达到修正次数或全局轮数上限仍失败时，保留异常链并结束，不会无限尝试。

在 `[agent]` 设置 `max_plan_repairs = 1`；需定位首次无效输出时设为 `0`，并在 `[logging]` 设置 `content = true`。`verbose = true` 可查看生命周期元数据。

库配置对应 `AgentConfig(max_plan_repairs=1)`。网络临时错误重试与计划修正是不同机制，日志中的请求尝试和 `plan_validation` 的 `repair` 字段可区分。

Shell 非零退出/超时现在是明确的工具失败（`ok=false`），结构化结果仍保留返回码与输出，支持后续失败恢复；不会把任意自定义工具的 `returncode` 字段擅自判成失败。OpenAI Chat Completions 的 `length` / `content_filter` 等未完成响应会被拒绝，不能当作完整回答。

诊断信息构建异常也不会掩盖原始任务异常或重新执行操作。默认日志不写任意异常的正文，仅在已知校验点记录安全原因；`logging.content = true` 才记录有界、脱敏的异常内容。仍不保证识别所有自定义秘密。

尚未实现独立验收验证器、提供方精确 Token 计数、操作系统沙箱或外部副作用事务回滚；不要从测试通过推断已经具备。
