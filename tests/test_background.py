"""The agent's own threads don't wait for name lookups."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar

from gameplay_agent.background import in_background

_GAME: ContextVar[str] = ContextVar("game", default="none")


async def _run_while_the_default_threads_hang() -> str:
    release = threading.Event()
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    lookup = asyncio.create_task(asyncio.to_thread(release.wait, 5.0))
    try:
        return await asyncio.wait_for(in_background(lambda: "captured"), timeout=1.0)
    finally:
        release.set()
        await lookup


def test_work_goes_on_while_the_default_threads_hang() -> None:
    assert asyncio.run(_run_while_the_default_threads_hang()) == "captured"


def test_work_sees_the_context_of_its_caller() -> None:
    async def read() -> str:
        _GAME.set("third")
        return await in_background(_GAME.get)

    assert asyncio.run(read()) == "third"
