from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from typing import ParamSpec, TypeVar

logger = logging.getLogger(__name__)

_call_depth: ContextVar[int] = ContextVar("ml_utils_call_depth", default=0)

P = ParamSpec("P")
R = TypeVar("R")


def logger_func(
    call_depth: int | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that logs function start/end timestamps and elapsed duration.

    Nested calls across any decorated functions automatically indent using a
    context-local depth counter (safe across threads and async tasks).
    """

    def decorator(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            current_depth = _call_depth.get()
            depth = (
                current_depth if call_depth is None else max(current_depth, call_depth)
            )
            indent = " " * depth
            logger.info("%s[%s] start at %s", indent, function.__name__, datetime.now())
            start = time.perf_counter()
            token = _call_depth.set(depth + 1)
            try:
                return function(*args, **kwargs)
            finally:
                _call_depth.reset(token)
                elapsed = time.perf_counter() - start
                logger.info(
                    "%s[%s] end took %.6fs at %s",
                    indent,
                    function.__name__,
                    elapsed,
                    datetime.now(),
                )

        return wrapper

    return decorator
