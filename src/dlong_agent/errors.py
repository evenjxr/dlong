class AgentError(Exception):
    """Base exception for the framework."""


class ConfigurationError(AgentError):
    """Raised when provider or agent configuration is invalid."""


class ToolExecutionError(AgentError):
    """Raised when a tool cannot be executed safely."""


class ModelRequestError(AgentError):
    """Provider error metadata; orchestration decides whether to retry."""
    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
