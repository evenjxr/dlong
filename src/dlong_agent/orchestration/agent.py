from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from ..model import ChatMessage, LLMProvider
from ..tool import ToolContext, ToolRegistry
from .context import ContextManager
from .memory import ConversationMemory
from .policy import ToolPolicy
from .retry import RetryPolicy
from ..errors import AgentError

@dataclass
class AgentConfig:
    system_prompt: str = "You are a helpful coding agent. Use tools when they improve accuracy."
    max_turns: int = 12
    workspace: Path = Path(".")
    shell_enabled: bool = True
    max_context_messages: int = 100
    allowed_tools: set[str] | None = None
    model_retries: int = 2

class Agent:
    """Orchestration layer: memory, context, policy, model retries and tool dispatch."""
    def __init__(self, provider: LLMProvider, tools: ToolRegistry, config: AgentConfig | None = None) -> None:
        self.provider = provider
        self.tools = tools
        self.config = config or AgentConfig()
        if self.config.max_turns < 1:
            raise ValueError("max_turns must be positive")
        self.context = ToolContext(self.config.workspace.resolve())
        self.memory = ConversationMemory(self.config.system_prompt)
        self.context_manager = ContextManager(self.config.max_context_messages)
        allowed = self.config.allowed_tools
        if not self.config.shell_enabled:
            names = {d["function"]["name"] for d in tools.definitions()}
            allowed = (names if allowed is None else allowed) - {"shell"}
        self.policy = ToolPolicy(allowed)
        self.retry = RetryPolicy(self.config.model_retries)

    def run(self, user_input: str) -> str:
        checkpoint = self.memory.snapshot()
        try:
            return self._run(user_input)
        except BaseException:
            # Roll back conversation only, never undo or repeat tool side effects.
            self.memory.restore(checkpoint)
            raise

    def _run(self, user_input: str) -> str:
        self.memory.append(ChatMessage("user", user_input))
        for _ in range(self.config.max_turns):
            messages = self.context_manager.prepare(self.memory.snapshot())
            definitions = self.policy.filter_definitions(self.tools.definitions())
            response = self.retry.call(lambda: self.provider.complete(messages, definitions))
            assistant = response.message
            self.memory.append(assistant)
            if not assistant.tool_calls:
                return assistant.content or ""
            for call in assistant.tool_calls:
                function = call.get("function", {})
                name = function.get("name", "")
                raw_arguments = function.get("arguments", {})
                try:
                    self.policy.check(self.tools.get(name))
                    arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
                    result = self.tools.invoke(name, self.context, arguments)
                    content = json.dumps({"ok": True, "result": result}, ensure_ascii=False)
                except Exception as exc:
                    content = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
                self.memory.append(ChatMessage("tool", content, tool_call_id=call.get("id"), name=name))
        raise AgentError(f"agent exceeded max_turns={self.config.max_turns}")
