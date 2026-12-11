"""定义配置、模型请求和工具执行的框架异常。"""
class AgentError(Exception):
    """框架异常的公共基类。"""


class ConfigurationError(AgentError):
    """表示模型提供方或智能体配置无效。"""


class ToolExecutionError(AgentError):
    """表示工具无法按执行约束运行。"""


class ToolOperationError(ToolExecutionError):
    """表示操作执行失败，并保留有大小限制的诊断结果。"""
    def __init__(self, message: str, result: dict) -> None:
        """记录错误消息及操作诊断结果。"""
        super().__init__(message)
        self.result = result


class ModelRequestError(AgentError):
    """携带模型请求错误及可重试标记，由编排层决定是否重试。"""
    def __init__(self, message: str, *, retryable: bool = False) -> None:
        """记录错误消息和可重试标记。"""
        super().__init__(message)
        self.retryable = retryable
