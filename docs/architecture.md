# 编排层维护指南

> 注意：本文描述上一代编排层（orchestration/）。当前代码已重构为 agent/ 内核 +
> store/ 持久化 + utils/ 纯函数的结构，以 README.md 为准。

## 四类职责

| 分类 | 负责什么 | 不负责什么 |
|---|---|---|
| Routing | 只接收 RouteRequest 纯数据（资料 + 有界文本历史 + 当前输入）并分类 | 执行工具、接触 Session/Context 对象、保存另一份会话历史 |
| Strategies | 规划、步骤、澄清、审阅与继续位置 | 另造模型循环或另一套规划机制 |
| Context | 资料、工作历史、请求构建、原始记录 | 权限判断、模型调用、隐式检索 |
| Runtime | 模型与工具循环、预算、人工暂停、检查点 | 根据路由名称决定业务流程 |

`Session` 持有 session_id、工作区、上下文、持久化与当前运行；`Agent` 只负责 provider、工具和执行策略；`RunContext` 管当前运行依赖与状态。

会话边界由 Session 定义：Agent 不保存跨会话输出或历史，所有 run/start/resume 都显式接收 Session。

## 终端入口与公共输出

- `cli.py` 只加载配置，通过 `AgentBuilder` 组合 Provider / 工具 / 策略与展示组件，再选择单次运行或交互模式。
- `composition.py` 是库与 CLI 共享的组合根：`build()` 在模型请求前校验 Provider、权限名单、路由 target 注册和结构化输出能力。
- `TerminalSession` 驱动 `start` / `resume`、REPL 与人工回复；非 TTY 只展示待决请求，不读取输入或默认批准。
- `presentation.py` 集中无副作用的格式化函数（事件、错误、日志提示、结果去重文本、人工请求），调用处直接 import，不把这些函数当参数传递。
- `ConsoleOutput` 只持有终端流、`verbose` 和流式片段状态；Session 入口一次绑定 `output=output`，不再分别传 `observer` / `on_delta`。
- 回答使用 stdout，事件、错误和日志路径使用 stderr；暂停和异常统一结束未完成的流式行。
- `RunJournal` 仍专门写结构化 JSONL 诊断日志，`SessionStore` 专门保存恢复数据，不能与终端展示合并成一个 logger。

依赖方向是 CLI → TerminalSession → Agent + Session；Agent / Runtime 只依赖小型 `OutputPort` 协议，不反向依赖终端组件。执行中直接使用 `RunContext.emit` / `deliver`，流式回调仅保留在 Provider 调用边界，用于转发文本和保护部分输出后的重试。步骤正文和待审草稿仍禁止公开流式交付。

纯转换函数应放在职责明确的模块中直接引用；只有带实例状态的依赖或真正可替换的策略才在入口注入。不建立全局输出单例或装载全部工具函数的泛化 `utils`。

## 上下文

对外只使用 `ConversationContext` 与 `ContextView`，旧的 `ConversationMemory`、`ContextManager`、`ContextPolicy` 和 `HostContext` 已淘汰，不添加兼容包装。

- `set_block` 写入有名称的动态资料；`ContextView` 声明本阶段选哪些资料、历史和指令。
- 所有模型请求通过 `build` 构建；工具定义仍作为独立 provider 参数传入，并计入输入预算。
- 工作视图可以裁剪、总结、失败恢复；原始记录只能追加，不受这些动作影响。
- `fork` 创建隔离步骤视图，但共享原始记录；不要把其他步骤全部工具历史复制给当前步骤。
- 文件正文、检索结果属于资料，不伪装为系统指令。
- `provider_items` 必须保留提供方需要的协议数据；不能随意截断原生块。
- workspace 在会话启动时确定一次。它是项目目录，不是 OS 沙箱。

输入 token 目前是保守估算，不是提供方精确计数。显式 `input_token_budget` 是可用于输入的上限，调用方应事先扣除模型输出预留与余量，未知模型不能猜上下文窗口。

总结由 Runtime 发起无工具请求，Context 只提供候选和应用摘要。必须保留目标、约束、事实结果、未完成事项与必要引用。裁剪单位为完整交互，不能留下没有结果的工具调用。原始展示记录保存工具实际返回的有界内容，不承诺保存工具层已截断的无限输出。

## 工作流与人工接入

保留四种内置意图和单一 Planner → 顺序步骤执行路径，不引入通用图引擎。

策略需要保存明确的 `continuation`；模型循环单独保存 `loop_state`。暂停不是异常失败，也不是完成状态。

- `clarify`：缺少关键需求时等待用户补充。
- `approve`：工具执行前等待具体调用的许可。
- `review`：成果需要接受或修改时等待审阅。

应用通过 `start(session, prompt)` 获取 `RunResult`，通过 `resume(session, run_id, replies)` 提交 `HumanReply`。Runtime 不直接读终端输入。`resume(session, run_id, [])` 对 waiting_input 仅返回待决请求，供 UI 展示；对中断的 running 状态则继续恢复执行。

工具先做权限检查，再做审批检查。禁止的调用无法通过人工批准放行。批准绑定本次调用与参数；参数改变需重新审批。整个工具批次先预检，有未决审批就暂停，不执行半个批次。

## 持久化与副作用

SQLite 会话库按 session_id 保存原始记录和当前运行检查点；run_id 标识这个会话内的一次执行，不可用 run_id 代替 session_id 载入另一个会话。JSONL 日志按 run_id 命名，仅用于诊断，两者不要混用。

当前使用 v2 会话快照与独立表，不读取旧版按 run_id 保存的快照，也不提供旧接口兼容。一个会话只保留当前运行对象，历史内容保留在追加记录中；不再缓存所有已结束的 Runtime。会话封套保存 Context 和运行中的回滚点，Run 快照只保存执行数据。

检查点保存纯数据：主/步骤上下文、当前阶段、计划、交付物、预算、待决请求、工具批次及结果。provider、工具注册表、连接和凭据由恢复时的 Agent 注入，不序列化。

- 人工暂停发生在操作执行前；正常恢复不重跑已完成操作。
- 工具开始前保存执行中状态，返回后保存真实结果。
- 外部副作用和本地检查点不是一个事务。重启后执行结果未知时不能自动重放。
- 文件、Shell 和外部服务的副作用不能通过恢复上下文撤销。
- 同一个任务的恢复须有互斥与重复回复检查，不能消费同一审批两次。

会话库包含原始正文，不是脱敏诊断日志。调用方应保护存储目录，只向可信模型端点发送内容。

## 依赖规则

- Agent 可以组合四类组件，策略可以调用 Context 和 Runtime。
- Runtime 不依赖具体策略、Router 或 Agent。
- Context 不依赖 Runtime、Routing 或 Strategies。
- Routing 只分类，不执行工具。
- 模型层与工具层不能反向导入编排层。
- 实现模块直接导入目标模块，包入口仅做公开导出。

## 迭代与验证

新增工具继续通过 `ToolRegistry` 注册，参数使用 JSON Schema；只有确实没有冲突的工具才声明 `parallel_safe=True`。写入、Shell 默认需要审批，不通过字符串猜测命令是否安全。

新增工具组件应同时声明 `capabilities`（fs.read / fs.write / shell / network 等能力标签）；
`side_effect` 由能力推导，只读能力之外的声明即视为有副作用。组合时优先用
`ToolBundle.only / without / merge` 构造不可变视图，而不是手工重建注册表。

新增工作流在 `strategies` 注册并复用现有循环；不要为新工具增加新路由。新增上下文来源先用普通内容块接入，不急着加继承、工厂或自动记忆服务。

```bash
.venv/bin/python -m unittest discover -s tests -v
uv run pytest -q
.venv/bin/dlong-agent --help
git diff --check
```

测试应覆盖原始记录不丢失、工具协议完整、步骤隔离、预算、批准/拒绝、暂停续跑、重复回复和进程重启。离线模拟通过不等于真实模型联调通过；真实模型测试需单独授权。
