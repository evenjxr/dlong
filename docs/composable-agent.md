# 组件化可组合 Agent 设计

> 本文是目标架构设计，其中的 `AgentBuilder`、`AgentKernel`、`ComponentSpec` 等 API 是草案，
> 不代表当前代码已经实现；现有可用入口仍以 `README.md` 和 `docs/architecture.md` 为准。

## 1. 设计目标

dlong-agent 已经具备“模型 / 工具 / 编排”三层和一个可暂停、可恢复的运行时。本设计在此基础上把它收敛成一组边界清晰、可替换、可组合的组件，让应用可以用同一套内核构造：

- 只读项目分析 Agent；
- 需要人工审批的本地编码 Agent；
- 使用搜索或外部 API 的研究 Agent；
- “强模型执行、小模型路由”的多模型 Agent；
- 把子 Agent 包装成工具的多 Agent 组合；
- 测试中用 `ScriptedProvider` 和假工具组成的确定性 Agent。

“随意组合”指在满足契约、权限和预算约束后自由替换或叠加组件，而不是任意对象互相调用。组合必须显式、可校验、可恢复；不能因为组合而扩大权限、隐藏副作用或丢失上下文记录。

### 目标

1. **组件边界稳定**：模型、工具、路由、策略、上下文、权限、输出、存储都有小型协议，而不是都挂在 `Agent` 上。
2. **组合根唯一**：库调用和 CLI 都通过一个组装入口创建无会话状态的 Agent；Session 仍单独绑定工作区、上下文、输出和持久化。
3. **能力显式声明**：组件声明所需的协议能力、工具能力、上下文能力和副作用类型；组合时校验缺失项。
4. **策略只描述执行形态**：策略生成可序列化的执行规格，具体模型循环、工具执行、权限检查由通用 Runtime 执行。
5. **状态与组件一致**：每个有状态组件的快照带组件 ID 与版本，恢复时校验，不序列化 Provider、工具处理器、连接和输出端口。
6. **安全默认失败**：权限取交集、预算取较小值、结构化输出失败不降级为普通 JSON，缺能力直接报错。

### 非目标

- 不引入通用 DAG/图编排引擎；复杂任务仍是结构化 Planner 与顺序执行器。
- 不做自动插件发现、远程插件下载或从不可信 TOML 动态导入 Python 类。
- 不把所有函数都插件化；纯格式化函数直接 import，只有真正可替换的依赖才注入。
- 不用全局单例、全局 logger 或服务定位器；组件依赖由组合根显式传入。
- 不承诺 Python handler 的操作系统级沙箱；`shell`、网络和文件写入仍需要宿主隔离与审批。

## 2. 当前基础与差距

### 2.0 借鉴主流框架的原则

设计参考了主流 Agent 框架已经验证过的分工，但不照搬它们的外形：

| 框架 / 产品模式 | 可借鉴点 | 本设计取舍 |
|---|---|---|
| OpenAI Agents SDK | Agent、Tool、Handoff、Guardrail、Run Loop 由宿主统一驱动 | 保留“组件 + 宿主循环”和 guardrail；handoff 变成显式子 Agent 工具，不隐式转移控制权 |
| LangGraph | 显式 state schema、节点输入输出、checkpoint | 吸收“状态 schema + 可恢复检查点”；暂不引入通用图/DAG 引擎 |
| AutoGen | Actor 之间通过消息协作 | 吸收“消息/结果必须是结构化数据”；避免隐式无限对话和自动角色协商 |
| CrewAI | 角色、任务、团队配置 | 吸收“能力与职责声明”；执行仍由单一 kernel 保证顺序、预算和权限 |
| Semantic Kernel | Plugin 注册和依赖注入 | 吸收“组合根显式装配”；不做全局服务定位器和万能上下文 |

因此目标形态是一个 **组件内核（Agent Kernel）**：组件通过 `use()` 注册，内核负责驱动、校验、授权、计费、持久化；组件之间不直接互调，也不把一串参数在调用链上手工传递。

### 2.1 参数传递约束

“别参数传来传去”落实为以下硬规则：

1. **组件方法只有一个请求对象**：`invoke(request)`，返回一个响应对象，不使用一串位置参数和可变关键字。
2. **依赖在构造或绑定阶段注入一次**：模型、工具、Journal 等由组合根交给组件；运行方法不再携带服务参数。
3. **运行状态通过 `RunScope` 访问**：`RunScope` 是带 schema 的运行作用域，不是可以任意 `get()` 的服务定位器。
4. **跨阶段数据是消息**：`TaskRequest`、`RoutingResult`、`ExecutionSpec`、`ExecutionResult` 都是纯数据 envelope，带 run_id、trace_id 和组件版本。
5. **禁止随手扩展 kwargs / metadata**：只有外部适配层允许接收弱类型输入，进入内核前必须转换并校验。
6. **拆掉 God Object**：现有 `RunContext` 中“服务 + 状态 + 输出 + 策略配置”的混合职责拆成 `RunState`、`RunServices`、`PolicyView`、`BudgetView`。
7. **内部函数最多三个业务参数**：超过时必须引入 request/result dataclass 或拆分函数。

这些约束让“组合”发生在组合根，而不是发生在每个函数调用点。

### 已经具备的组件化基础

| 现有对象 | 组件角色 | 优点 |
|---|---|---|
| `LLMProvider` / `StructuredLLMProvider` | 模型端口 | Provider 可以替换，OpenAI 与 Anthropic 不泄漏到循环 |
| `ToolRegistry` / `Tool` | 工具组件 | JSON Schema、并行安全声明、工具名注册 |
| `Router` / `StructuredRouter` | 路由组件 | 只分类，不执行工具；路由输入可以是纯数据 |
| `StrategyRegistry` / `IntentStrategy` | 流程组件 | 直接问答、单批工具、复杂规划和澄清可注册 |
| `ConversationContext` / `ContextView` | 上下文组件 | 原始记录与阶段视图分离，可 fork 步骤上下文 |
| `ToolPolicy` / `ToolsetPolicy` | 权限组件 | 全局权限与意图权限取交集 |
| `OutputPort` | 展示端口 | Runtime 不依赖终端实现 |
| `Session` / `SessionStore` | 会话状态组件 | Agent 可复用，会话隔离，恢复时重新注入服务 |

### 主要差距

1. **组合知识分散**：`Agent` 仍负责构造 Router 请求、选择策略、应用策略配置、处理审阅与澄清元数据，接近一个门面加半个编排器。
2. **策略与执行耦合**：`IntentStrategy.handler` 直接调用模型循环并返回字符串，策略的执行形态和运行状态混在同一个对象中。
3. **运行状态结构硬编码**：`RunContext.snapshot()` 只知道固定字段；新组件的自定义状态没有标准存放位置和版本校验。
4. **组件契约不够显式**：Router 需要什么历史、策略需要什么 Provider 能力、工具需要什么副作用权限，主要靠调用点约定。
5. **配置与代码组装不对称**：CLI 已经是组合根，但库调用缺少同级别的 builder/validator，容易绕过校验。

因此设计重点不是推翻三层架构，而是把“可组合面”提升为一等公民，并保持现有分层依赖不变。

## 3. 总体结构

```mermaid
flowchart TD
    ROOT["CLI / 应用组合根"] --> DEF["AgentDefinition：纯数据组合规格"]
    DEF --> BUILDER["AgentBuilder：校验并冻结组合"]
    BUILDER --> KERNEL["AgentKernel：组件宿主与驱动器"]
    ROOT --> SESSION["Session：工作区、上下文、输出、持久化"]
    SESSION --> KERNEL
    KERNEL --> ROUTER["Router：RoutingRequest -> RoutingResult"]
    ROUTER --> STRATEGY["StrategyRegistry"]
    STRATEGY --> SPEC["ExecutionSpec：纯数据执行规格"]
    SPEC --> EXECUTOR["ExecutorComponent"]
    EXECUTOR --> MODEL["ModelComponent"]
    EXECUTOR --> TOOLS["ToolComponent"]
    EXECUTOR --> POLICY["PolicyGuard"]
    EXECUTOR --> CONTEXT["ContextComponent"]
    KERNEL --> STATE["RunScope + ComponentSnapshots"]
    KERNEL --> OUTPUT["OutputPort"]
    STATE --> STORE["SessionStore"]
```

组件之间没有直接连线；所有箭头都表示 `AgentKernel` 调用组件并传递 typed message：

```text
TaskRequest
  -> RoutingRequest  -> RoutingResult
  -> StrategyRequest -> ExecutionSpec
  -> ExecutionRequest -> ExecutionResult
  -> FinalizationRequest -> AgentResult
```

横切组件包括：PolicyGuard、BudgetGuard、HumanGateway、Telemetry/Journal、SessionStore。它们由 Kernel 调用，不能反向修改业务流程，也不能被业务组件绕过。

### 依赖方向

```text
CLI / 应用
  -> AgentDefinition
  -> AgentBuilder
  -> AgentKernel
     -> Router / Strategy / Executor
        -> Model / Tool / Context / Policy / Output

Session -> Context / Store / Output
AgentKernel -> Session（仅保存与取消检查）
```

约束：

- 模型层、工具层不得导入编排层。
- AgentKernel 不依赖具体组件实现，只依赖 typed contract。
- Executor 不依赖具体策略和 Router。
- Routing 只分类，不执行工具。
- Context 不依赖 Runtime、Routing、Strategies。
- 策略不直接创建新的模型循环，只产出执行规格或使用注入的通用循环。

## 4. 组件模型

组件的统一外形是“声明规格 + 单请求入口”：

```python
Request = TypeVar("Request")
Response = TypeVar("Response")

class AgentComponent(Protocol[Request, Response]):
    @property
    def spec(self) -> ComponentSpec: ...

    def invoke(self, request: Request) -> Response: ...
```

不同组件使用不同 Request / Response 类型；Kernel 通过组件 kind 和 spec 判断能把它放在哪个管线位置。`invoke()` 不接收 provider、context、journal 等额外参数。

### 4.1 `ComponentSpec`

每个可替换组件提供声明式规格，用于组合前校验和恢复前校验：

```python
@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    kind: str                      # model/tool/router/strategy/context/policy/output/storage
    version: str
    requires: frozenset[str]       # structured_output, tool_calls, streaming, ...
    provides: frozenset[str]
    capabilities: frozenset[str]   # fs.read, fs.write, shell, network, persistence, ...
    config_schema: dict | None = None
    state_schema: dict | None = None
```

`capabilities` 是权限与预算判断依据，不是沙箱保证。自定义工具必须如实声明；无法证明安全的操作应归入 `shell` 或 `network` 并默认要求审批。

### 4.2 组件生命周期

```python
class StatefulComponent(Protocol):
    @property
    def spec(self) -> ComponentSpec: ...

    def bind(self, context: ComponentContext) -> None: ...
    def snapshot(self) -> dict | None: ...
    def restore(self, state: dict) -> None: ...
```

状态不是通过参数传递，而是通过 `RunScope` 的状态槽读写：

```python
@dataclass
class RunScope:
    identity: RunIdentity
    state: StateStore
    policy: PolicyView
    budget: BudgetView
    ports: ComponentPorts
```

`StateStore` 只暴露有限方法：

```python
class StateStore(Protocol):
    def load(self, query: StateQuery) -> Mapping[str, Any]: ...
    def save(self, snapshot: ComponentSnapshot) -> None: ...
```

它不能按类型任意查询对象，也不能保存 Provider、handler、连接或输出端口。

生命周期分五个阶段：

1. **build**：组合根收集组件和配置。
2. **validate**：检查 ID、版本、契约、权限、预算和依赖闭包；失败直接报错。
3. **bind**：创建单次运行的 `ComponentContext`，注入 Provider、工具注册表、输出端口、取消信号等。
4. **run/pause/resume**：组件只读写自己的状态槽，所有持久化状态必须是 JSON 可序列化纯数据。
5. **finish**：关闭 journal、连接、流式状态；不把服务对象放进快照。

无状态组件可以实现 `spec` 并返回 `None` 快照。不要为了统一生命周期给纯函数添加对象包装。

### 4.3 `ComponentContext`

`ComponentContext` 是单次运行的作用域容器，只暴露组件被声明允许访问的端口。它是构造期/绑定期的依赖对象，不在每个业务方法之间传递：

```python
@dataclass(frozen=True)
class ComponentContext:
    identity: RunIdentity
    workspace: Path
    ports: ComponentPorts
    cancellation: CancellationPort
    config: Mapping[str, Any]
```

`ports` 不是万能 registry，而是按 spec 声明生成的只读视图，例如：

```python
@dataclass(frozen=True)
class ModelPorts:
    structured: StructuredModelPort
    chat: ChatModelPort | None

@dataclass(frozen=True)
class ExecutorPorts:
    model: ChatModelPort
    tools: ToolCatalog
    journal: JournalPort
```

不提供 `getattr(component, "session")` 这类隐式能力，也不允许组件通过 context 修改 Agent 或 Session。恢复时 Provider、工具处理器、输出和数据库连接由组合根重新注入。

## 5. 核心组件契约

### 5.1 Model

模型组件只接收 `CompleteRequest`。流式、温度、工具和结构化输出都放在 request 中，不在调用点层层传递：

```python
@dataclass(frozen=True)
class CompleteRequest:
    messages: tuple[ChatMessage, ...]
    tools: tuple[dict, ...] = ()
    temperature: float | None = None
    stream: bool = False
    max_output_tokens: int | None = None

class ChatModelComponent(Protocol):
    def invoke(self, request: CompleteRequest) -> CompleteResponse: ...

class StructuredModelComponent(Protocol):
    def invoke(self, request: StructuredRequest) -> CompleteResponse: ...

@dataclass(frozen=True)
class StructuredRequest:
    messages: tuple[ChatMessage, ...]
    schema: dict
    name: str
```

兼容期可以保留现有 `complete(messages, tools=...)` 与 `complete_structured(messages, schema, name=...)`，由适配器转换。结构化路由和结构化规划必须在组合时声明 `requires={"structured_output"}`；不支持该能力的 Provider 不能静默降级。

禁止出现：

```python
provider.complete(messages, tools, temperature, stream, max_output_tokens)
```

目标形态只有：

```python
provider.complete(CompleteRequest(...))
```

### 5.2 Tool

工具组件继续以 `ToolRegistry` 为聚合根。每个工具除了现有字段外补充风险声明：

```python
@dataclass(frozen=True)
class ToolRisk:
    capabilities: frozenset[str]   # fs.read / fs.write / shell / network / ...
    side_effect: bool
    parallel_safe: bool
    approval_scope: str | None = None
```

执行契约：

```python
class ToolComponent(Protocol):
    @property
    def spec(self) -> ComponentSpec: ...

    def definition(self) -> dict: ...
    def invoke(self, invocation: ToolInvocation) -> ToolResult: ...
```

要求：

- 参数使用 JSON Schema，本地校验后才执行 handler。
- 工具返回也应该是结构化数据，包含 `ok`、结果或错误、截断标志。
- 模型请求中的工具定义必须先经过 PolicyGuard 过滤。
- `parallel_safe=True` 只对真正无副作用且可乱序返回的工具声明。
- 同一批次先完整预检权限与审批，再执行；不允许半个批次执行后才发现另一个调用被拒绝。

### 5.3 Router

Router 是纯函数式分类组件：

```python
@dataclass(frozen=True)
class RouteRequest:
    task_id: str
    user_input: str
    messages: tuple[ChatMessage, ...]
    tools: tuple[dict, ...] = ()
    capabilities: frozenset[str] = frozenset()

@dataclass(frozen=True)
class RouteDecision:
    target: str
    strategy_id: str | None = None
    confidence: float = 1.0
    reason: str | None = None
    missing: tuple[str, ...] = ()

class Router(Protocol):
    def invoke(self, request: RouteRequest) -> RouteDecision: ...
```

兼容期可以保留 `decide(request)` 作为别名；新代码一律使用 `invoke(request)`。Router 请求由 Kernel 从 `TaskRequest` 和 Context 组件生成，不把 `ConversationContext`、Session 或工具执行器交给 Router。

规则：

- Router 不接收 executor、Session、store 或可变上下文。
- Router 只能返回组合中已注册的 target；未注册 target 由组合校验拒绝。
- Router 无法扩大工具权限；它最多把可用工具定义作为分类数据。
- 分类失败失败关闭，不允许退化为直接执行工具。

### 5.4 Strategy

策略组件描述“某类任务如何执行”，不应自己维护完整运行状态。目标接口：

```python
@dataclass(frozen=True)
class StrategyRequest:
    task: str
    decision: RouteDecision
    context_view: ContextView
    toolset: ToolsetPolicy
    budgets: BudgetSet

@dataclass(frozen=True)
class ExecutionSpec:
    mode: str                     # chat / tool_batch / planned_steps / custom
    context_view: ContextView
    toolset: ToolsetPolicy
    temperature: float | None
    stream_output: bool
    deliver_on_exhaustion: bool
    steps: tuple[StepSpec, ...] = ()
    component_state: Mapping[str, Any] = MappingProxyType({})

class Strategy(Protocol):
    spec: ComponentSpec
    def invoke(self, request: StrategyRequest) -> ExecutionSpec: ...
```

兼容期保留 `IntentStrategy.handler(runtime, user_input, decision)`，新增适配器把三个参数包装成 `StrategyRequest` 后交给新 Strategy。这样现有测试和自定义策略不必一次性迁移，但新组件不能再新增位置参数。

内置四种执行形态仍然是：

| target | 执行形态 |
|---|---|
| `direct_chat` | 无工具直答，可流式 |
| `clarify` | 无工具澄清，等待用户补充 |
| `single_tool` | 一轮工具决策，执行后综合 |
| `complex_plan` | 结构化规划 + 顺序步骤执行 |
| `default` | 通用模型循环，用于测试和自定义 Router |

### 5.5 Runtime / Executor

Runtime 是唯一允许调用模型和执行工具的组件。它消费 `ExecutionSpec`，公共入口也使用 command 对象：

```python
@dataclass(frozen=True)
class StartCommand:
    session: Session
    prompt: str

@dataclass(frozen=True)
class ResumeCommand:
    session: Session
    run_id: str
    replies: tuple[HumanReply, ...]

class AgentKernel(Protocol):
    def invoke(self, command: StartCommand | ResumeCommand) -> RunResult: ...
```

职责：

- 统一检查取消、模型轮次、工具调用数、维护请求次数和 finalization 预留。
- 构建各阶段上下文，确保工具调用与结果配对。
- 执行工具前调用 PolicyGuard。
- 在人工边界保存检查点，而不是隐式读取输入。
- 在模型流式回调边界转发公开文本；内部规划和步骤执行不公开流式。

禁止：

- Runtime 根据 route 名称写业务分支；
- Runtime 反向依赖 Agent 或具体策略；
- 策略直接绕过 Runtime 执行工具；
- 输出组件反向驱动流程。

### 5.6 Context

`ConversationContext` 继续作为原始记录宿主，`ContextView` 作为阶段选择器。目标契约：

```python
class ContextAssembler(Protocol):
    def invoke(self, request: ContextRequest) -> ContextResult
```

`ContextRequest` 包含阶段、视图、输入消息、工具定义和可选依赖交付物；`ContextResult` 包含模型消息、token 估算和原始记录引用。调用方不直接拼 `view=...`、`history=...`、`blocks=...` 参数链。

不变式：

- 原始记录只追加；裁剪、总结、失败回滚不删除原始记录。
- 工具结果、检索结果和项目资料是数据，不提升为系统指令。
- 当前目标、工具调用与结果配对不能被破坏。
- `provider_items` 保留 Provider 必需的原生块，不能随意截断。
- 每个 plan step 使用隔离 scope，只显式注入其依赖的交付物。

### 5.7 Policy

PolicyGuard 是所有执行路径的必经关口：

```python
@dataclass(frozen=True)
class PolicySet:
    allowed_tools: frozenset[str] | None
    approval_required: frozenset[str]
    denied_capabilities: frozenset[str]
    max_tool_calls: int
    max_turns: int
    max_depth: int = 1

class PolicyGuard(Protocol):
    def invoke(self, request: AuthorizationRequest) -> AuthorizationDecision
```

合成规则：

```text
effective.allowed = global.allowed ∩ strategy.allowed ∩ parent.allowed
effective.approval = global.approval ∪ strategy.approval ∪ tool.required_approval
effective.budget = min(global.budget, strategy.budget, parent.remaining_budget)
```

重要性质：

- 子组件和人工审批只能收窄或增加确认，不能扩大许可。
- 参数变化需要重新审批；批准绑定具体调用。
- 禁止的操作不能通过审批放行。
- 能力声明缺失或冲突时组合失败，而不是默认允许。

### 5.8 Output / Human / Telemetry

`OutputPort` 只承担生命周期事件和公开文本增量：

```python
class OutputPort(Protocol):
    def observe(self, event: AgentEvent) -> None: ...
    def on_delta(self, text: str) -> None: ...
```

`HumanGateway` 只产生请求和应用回复，不读取终端。`JournalPort` 只写结构化诊断事件，不承担会话恢复。三者不能合并成“万能 logger”。

## 6. 组合 API 草案

### 6.1 AgentBuilder

`AgentBuilder` 只构造无会话状态的 Agent Kernel，不创建工作区或输出。核心 API 是 `.use(component)`；`.model()`、`.tools()`、`.router()` 只是类型化 sugar，最终都会进入同一个组件集合：

```python
agent = (
    AgentBuilder()
    .use(provider)
    .use(ToolBundle(builtin_tools().only(
        "list_directory", "read_file", "search_files",
    )))
    .use(StructuredRouter(provider))
    .use(DefaultStrategies())
    .policy(PolicySet(allowed_tools={"list_directory", "read_file"}))
    .budget(BudgetSet(max_turns=12, max_tool_calls=40))
    .build()
)
```

Session 组合独立进行：

```python
session = Session(
    SessionConfig(
        workspace=Path("/path/to/project"),
        session_db=Path("/path/to/sessions.sqlite3"),
        log_dir=Path("/path/to/logs"),
    ),
    output=ConsoleOutput(verbose=True),
)
result = agent.invoke(StartCommand(session, "分析这个项目主要做什么"))
```

`build()` 时必须完成校验：

- 必须有 model；
- Router 返回的 target 必须能由 `StrategyRegistry.resolve()` 找到；
- `complex_plan` 的 model 必须声明并实现 `complete_structured`；
- 策略声明的工具组必须存在于 ToolRegistry 且在 PolicySet 允许范围内；
- 工具名、组件 ID、状态 schema 版本不得冲突；
- 预算不能小于策略要求；
- 输出和持久化路径属于 Session 配置，不在 Agent 上保存。

`build()` 返回 frozen kernel 后不能再注册组件；运行期不允许动态替换组件。兼容期可以保留 `start(session, prompt)` / `resume(session, run_id, replies)` 便利方法，但它们只是把参数包装成 `StartCommand` / `ResumeCommand` 的薄适配层。

### 6.2 常见组合示例

#### 只读项目分析

```python
agent = (
    AgentBuilder()
    .use(strong_model)
    .use(read_only_tools())
    .use(StructuredRouter(strong_model))
    .use(default_strategies())
    .policy(PolicySet(allowed_tools={"list_directory", "read_file", "search_files"}))
    .build()
)
```

特点：无写文件、无 shell；仍可使用复杂规划读取多个文件。

#### 小模型路由 + 强模型执行

```python
agent = (
    AgentBuilder()
    .use(strong_model)
    .use(StructuredRouter(small_structured_model))
    .use(local_tools())
    .use(default_strategies())
    .policy(local_policy)
    .build()
)
```

要求：两个 Provider 都满足各自阶段能力；路由历史与执行历史仍由 Context 隔离。

#### 子 Agent 作为工具

```python
research_agent = (
    AgentBuilder()
    .use(web_model)
    .use(search_tools())
    .policy(research_policy)
    .build()
)

parent_tools = ToolRegistry()
parent_tools.register(
    as_subagent_tool(
        research_agent,
        name="research_subagent",
        input_schema=RESEARCH_SCHEMA,
        output_schema=RESEARCH_RESULT_SCHEMA,
        workspace_policy="isolated",
        budget=BudgetSet(max_turns=5, max_tool_calls=10),
    )
)

parent_agent = (
    AgentBuilder()
    .use(main_model)
    .use(parent_tools)
    .policy(parent_policy)
    .build()
)
```

子 Agent 工具必须满足：

1. 每次调用创建独立 Session，不复用父 Session 的可变上下文。
2. 输入和输出是 JSON 结构化数据；父模型只能看到工具结果。
3. 子 Agent 权限与父 Agent 权限取交集，不能继承更大权限。
4. 子 Agent 使用父任务剩余预算的较小值，并受 `max_depth` 限制，默认不允许再嵌套。
5. 子 Agent 的人工请求不能直接穿透到父用户；无自动批准能力时应直接失败或返回结构化失败。
6. 父模型不能通过提示词提升子 Agent 权限。

#### 测试 Agent

```python
agent = (
    AgentBuilder()
    .use(ScriptedProvider([...]))
    .use(fake_tools())
    .use(FixedRouter("single_tool"))
    .use(default_strategies())
    .policy(PolicySet(allowed_tools={"fake"}))
    .build()
)
```

测试组合必须能不联网、不访问真实文件、不依赖终端输出。

## 7. 运行状态与恢复

### 7.1 快照结构

运行快照只保存纯数据：

```json
{
  "version": 3,
  "run_id": "...",
  "phase": "route|plan|step|finalize|waiting_input",
  "route": "complex_plan",
  "state": {"turns": 3, "tool_calls": 4, "status": "waiting_input"},
  "components": {
    "router": {"id": "structured-router", "version": "1.0", "state": null},
    "planner": {"id": "ordered-planner", "version": "1.2", "state": {"steps": []}},
    "executor": {"id": "agent-loop", "version": "1.0", "state": {"loop_state": {}}}
  },
  "pending_requests": [],
  "budgets": {},
  "policies": {}
}
```

规则：

- Provider、Tool handler、数据库连接、ConsoleOutput、cancelled 回调不进入快照。
- 每个组件状态带 `id/version`，恢复时组合中的组件 ID 必须一致。
- 版本变化必须提供显式迁移器；无迁移器时报“不支持的快照版本”，不能猜测字段。
- 会话原始记录仍由 Session 保存；Run 快照只保存执行状态。
- 外部副作用与本地保存不是事务。恢复时对执行结果未知的操作不能自动重放。

### 7.2 暂停与恢复

```text
invoke(StartCommand)
  -> bind components
  -> append user record
  -> route / execute / checkpoint
  -> waiting_input | completed | partial | failed

invoke(ResumeCommand)
  -> validate run belongs to session
  -> restore component snapshots
  -> apply complete reply batch
  -> continue original phase
```

要求：

- 回复批次必须完整对应待决请求，不能消费同一审批两次。
 Clarify 回复触发重新路由，但保留原始记录。
- Approve 回复推进原工作流，不重新执行已完成的副作用。
- Review 回复可以接受、拒绝或要求修订；修订阶段无工具。
- 空 replies 只查看待决请求；对 interrupted running 状态表示恢复执行。

## 8. 观测与预算

### 事件

统一事件带 `run_id`、`component_id`、阶段、预算和结果状态：

```text
task_start, route_selected, model_request, model_end,
planner, plan_validation, step_start, step_end,
tool_begin, tool_end, human_request, human_reply,
checkpoint, completion, failure
```

默认只记录元数据；内容日志必须显式启用，并且仍可能包含敏感信息。事件输出异常不能影响任务结果。

### 预算

`BudgetSet` 统一管理：

- model rounds；
- tool calls；
- plan repairs；
- maintenance calls；
- finalization reserve；
- nested agent depth；
- input token 估算。

预算规则：

1. 组合时取配置和策略要求的交集或最小值，不做自动放大。
2. 执行前检查，而不是执行后才发现超限。
3. 达到执行上限后禁止继续副作用操作；只允许一次无工具阶段性交付。
4. 子 Agent 消耗父任务预算。
5. 部分流式输出后发生网络错误不自动重试，避免重复输出。

## 9. 配置设计

Python builder 是权威组合方式。TOML 只提供声明式命名配置，适合 CLI：

```toml
[model]
provider = "openai"
model = "gpt-5.5"

[policy]
allowed_tools = ["list_directory", "read_file", "search_files"]
approval_required_tools = ["write_file", "shell"]

[budget]
max_turns = 15
max_tool_calls = 100
max_plan_repairs = 1

[components.router]
id = "structured-router"
version = "1.0"

[components.strategies]
ids = ["direct_chat", "clarify", "single_tool", "complex_plan"]
```

安全边界：

- TOML 只能引用已注册的内置或应用显式注册的构造器；
- 默认不根据字符串 import 任意模块；
- 自定义组件由应用在代码中注册，再由 TOML 选择；
- 未知 ID、未知版本、能力冲突、配置 schema 校验失败均在创建 Provider 前或 bind 前报错；
- 凭据仍只从环境变量读取。

## 10. 迁移计划

### Phase 0：先收敛现有契约

当前代码已经出现 `RouteRequest` / `RouteDecision.target` 方向，但部分调用和测试仍按旧的 `RouteDecision.route` 与 `decide(user_input, context, tools=...)` 约定执行。应先统一：

1. `Agent` 只构造 `RouteRequest` 并调用 `router.decide(request)`，后续统一迁移为 `router.invoke(request)`；
2. 所有内部逻辑读取 `decision.target`；
3. 自定义 Router 适配器统一新旧签名；
4. 测试中的 Mock Router 返回新 `RouteDecision`；
5. 公共导出补充 `RouteRequest` / `Router`。

这一步不引入新概念，只消除半迁移状态。

### Phase 1：增加 `AgentBuilder`

新增 composition 模块，包装现有 `Agent(..., tools=..., router=..., strategies=...)` 构造：

- 保持 `Agent` 构造函数可用；
- Builder 提供 `.use(component)`，类型化便捷方法只是 sugar；
- Builder 做前置校验、组件冲突检查和默认组件装配；
- CLI 改用 Builder，与库调用走同一组合路径；
- 增加 `ToolRegistry.only()`、`without()` 等不可变视图，方便安全组合。

### Phase 1.5：拆分 `RunContext`

把现有 `RunContext` 拆为：

```python
RunIdentity   # run_id / session_id / trace_id
RunState      # 纯数据和状态槽
RunServices   # bind 后注入的模型、工具、Journal 等端口
PolicyView    # 当前有效权限
BudgetView    # 当前有效预算
RunScope      # 绑定后的运行作用域
```

迁移方式：

- 新策略只接收 `StrategyRequest`，不接收 `RunContext`；
- 旧 handler 通过适配器转换；
- `RunScope` 不提供任意对象查询；
- 快照只来自 `RunState`，服务对象不进入快照。

### Phase 2：引入组件状态槽

把 `RunContext.snapshot()` 中固定 continuation/loop_state 迁移为：

```python
run_state.components["planner"] = ComponentSnapshot(...)
```

保留旧字段读取迁移，不一次性删除。新增组件只能使用状态槽，不能再向 `continuation["_agent"]` 塞私有键。

### Phase 3：策略产出 `ExecutionSpec`

新增 `Strategy.invoke(StrategyRequest)`，保留 `IntentStrategy.handler` 适配器：

- Runtime 根据 `ExecutionSpec.mode` 分派；
- 规划器和步骤执行器变成显式组件；
- 复杂规划仍是有序串行计划，不引入 DAG；
- 策略不再直接返回字符串作为唯一结果，而是返回最终交付数据，再由 Finalizer 输出。

### Phase 4：子 Agent 工具适配器

实现 `as_subagent_tool()`：

- 独立 Session 和输入输出 schema；
- 权限取交集、预算取较小值、深度默认 1；
- 子 Agent 人工边界转结构化失败或显式透传，不自动批准；
- 增加重复调用与权限提升测试。

### Phase 5：可选异步化

如果需要并发组件，再引入 `AsyncAgent` 端口，但不把同步核心改成隐式事件循环。并发仍只允许 `parallel_safe` 的只读工具批次；模型调用和副作用工具默认串行。

## 11. 验收测试

每个迁移阶段应包含以下测试：

1. **组合校验**
   - 缺 model、缺 strategy、未注册 route target、复杂规划缺 structured provider 均失败；
   - 错误发生在模型请求前。
2. **权限**
   - Router 和子 Agent 不能扩大权限；
   - 禁用工具不会出现在模型工具定义中；
   - 审批绑定具体调用，参数变化重新审批。
3. **上下文**
   - 原始记录在裁剪、失败回滚和恢复后仍保留；
   - 工具调用与结果不拆散；
   - step scope 不携带其他步骤完整历史。
4. **恢复**
   - waiting_input 的 clarify/approve/review 均能从原阶段继续；
   - 组件版本不匹配时拒绝恢复；
   - 快照不包含 Provider、handler、输出端口和连接。
5. **预算**
   - 轮次、工具、规划修复、finalization 和嵌套深度均计费；
   - 超限后不再执行副作用。
6. **组件替换**
   - OpenAI/Anthropic/Scripted Provider 可替换；
   - 固定 Router 和结构化 Router 可替换；
   - 自定义工具可以注册并在策略中使用。
7. **组合等价**
   - Builder 组装结果与手写 Agent 构造等价；
   - CLI 与库调用使用同一 composition root。
8. **参数边界**
   - 新组件业务方法只有一个 request 参数；
   - 公共入口使用 `StartCommand` / `ResumeCommand`；
   - 静态测试拒绝新代码中的 `**kwargs`、超长位置参数链和策略直接接收 `RunContext`。
9. **多 Agent**
   - 子 Agent 无父 Session 可变状态；
   - 子 Agent 权限与预算受父约束；
   - 子 Agent 失败不会让父任务伪造成功。

## 12. 风险与取舍

| 风险 | 取舍 |
|---|---|
| 抽象过多，维护成本上升 | 只为真正可替换依赖建立组件；纯函数直接 import，不做“万物插件” |
| “随意组合”造成权限提升 | 组合前校验，权限取交集，审批不能放行禁用能力 |
| 快照格式随组件膨胀 | 组件状态必须声明 schema 和版本；旧版本靠显式迁移 |
| 子 Agent 递归或预算失控 | 默认深度 1，预算取交集，禁止自动批准人工边界 |
| Router 或策略隐式调用服务 | 只传纯数据请求；模型与工具执行仅 Runtime 可做 |
| Request 对象变成新的 God Object | 每类请求只包含该阶段字段；禁止公共 `metadata` 扩展和未校验 kwargs |
| 配置动态加载引入代码执行 | TOML 只选择已注册构造器，不做任意 import |
| 图引擎过度设计 | 保留结构化 Planner 与顺序执行，暂不做 DAG 调度 |

## 13. 最小落地顺序

如果要开始实现，建议按以下顺序提交：

1. 修正 Router/Agent 调用契约，恢复现有测试；
2. 新增 `composition.py` 和 `AgentBuilder`，只做现有依赖组装与校验；
3. 为 `ToolRegistry` 增加只读视图和风险声明；
4. 增加 `ComponentSnapshot` 与 Run 状态槽；
5. 把 CLI 迁到 Builder；
6. 引入 `ExecutionSpec` 适配器；
7. 最后实现子 Agent 工具适配器。

每一步都保持现有 `Agent` / `Session` / `StrategyRegistry` 入口可用，避免一次性大规模重写。
