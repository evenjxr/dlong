"""为可恢复的模型请求提供有限次数的指数退避重试。"""
from collections.abc import Callable
from typing import TypeVar
import time

from ...errors import ModelRequestError

T = TypeVar("T")


class RetryPolicy:
    """仅重试暂时性模型请求错误，绝不重试工具执行。"""
    def __init__(self, retries: int = 2, delay: float = 0.5) -> None:
        """校验并保存非负的重试次数及退避基础时长。"""
        if retries < 0 or delay < 0:
            raise ValueError("retry count and delay must be nonnegative")
        self.retries = retries
        self.delay = delay

    def call(self, operation: Callable[[], T]) -> T:
        """重试可恢复的模型请求错误，达到上限或不可恢复时保留原异常。"""
        for attempt in range(self.retries + 1):
            try:
                return operation()
            except ModelRequestError as exc:
                if not exc.retryable or attempt == self.retries:
                    raise
                time.sleep(self.delay * 2 ** attempt)
        raise AssertionError("unreachable")
