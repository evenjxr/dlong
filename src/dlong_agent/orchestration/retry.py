from collections.abc import Callable
from typing import TypeVar
import time

from ..errors import ModelRequestError

T = TypeVar("T")


class RetryPolicy:
    """Retry transient model requests only; never retry tool execution."""
    def __init__(self, retries: int = 2, delay: float = 0.5) -> None:
        if retries < 0 or delay < 0:
            raise ValueError("retry count and delay must be nonnegative")
        self.retries = retries
        self.delay = delay

    def call(self, operation: Callable[[], T]) -> T:
        for attempt in range(self.retries + 1):
            try:
                return operation()
            except ModelRequestError as exc:
                if not exc.retryable or attempt == self.retries:
                    raise
                time.sleep(self.delay * 2 ** attempt)
        raise AssertionError("unreachable")
