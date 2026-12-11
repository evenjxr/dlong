"""公共纯函数与基础组件：异常、JSON、展示格式化、工作区校验。"""
from .errors import (
    AgentError, ConfigurationError, ModelRequestError,
    ToolExecutionError, ToolOperationError,
)
from .json import unique_object
from .presentation import (
    format_error, format_event, format_human_request, format_log_path, format_result,
)
from .workspace import validate_workspace, workspace_description

__all__ = [
    "AgentError", "ConfigurationError", "ModelRequestError",
    "ToolExecutionError", "ToolOperationError",
    "unique_object",
    "format_error", "format_event", "format_human_request", "format_log_path", "format_result",
    "validate_workspace", "workspace_description",
]
