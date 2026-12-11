"""为可恢复的模型请求提供有限次数的退避重试。"""
from __future__ import annotations

from ..utils.logging import get_logger

logger = get_logger("agent.retry")

from collections.abc import Callable
import time
from typing import TypeVar

from ..utils.errors import ModelRequestError

T = TypeVar("T")


class RetryPolicy:
    """仅重试暂时性模型请求错误，绝不重试工具执行。"""

    def __init__(self, retries: int = 2, delay: float = 0.5) -> None:
        if retries < 0 or delay < 0:
            raise ValueError("retry count and delay must be nonnegative")
        self.retries = retries
        self.delay = delay

    def call(self, operation: Callable[[], T]) -> T:
        """重试可恢复错误，达到上限或不可恢复时保留原异常。"""
        for attempt in range(self.retries + 1):
            try:
                return operation()
            except ModelRequestError as exc:
                if not exc.retryable or attempt == self.retries:
                    raise
                logger.warning("model request retry %d/%d: %s", attempt + 1, self.retries, exc)
                time.sleep(self.delay * 2**attempt)
        raise AssertionError("unreachable")


__all__ = ["RetryPolicy"]
