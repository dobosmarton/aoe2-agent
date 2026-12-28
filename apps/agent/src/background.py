"""Threads for the agent's own work, apart from those asyncio looks up names on.

asyncio resolves host names on its default threads. On 2026-12-28 the Mac stopped to
answer these lookups. They filled the default threads, and each capture and detection
waited up to 60 s behind them, though neither needs the network.
"""

from __future__ import annotations

import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, ParamSpec, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

_THREADS = 12
_pool = ThreadPoolExecutor(max_workers=_THREADS, thread_name_prefix="agent")

_P = ParamSpec("_P")
_T = TypeVar("_T")


async def in_background(work: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Run blocking `work` on the agent's own threads, as `asyncio.to_thread` does on the
    default ones."""
    context = contextvars.copy_context()
    call = partial(context.run, work, *args, **kwargs)
    return await asyncio.get_running_loop().run_in_executor(_pool, call)


__all__ = ["in_background"]
