"""Structured generation for business worlds."""

import asyncio
from collections.abc import Coroutine
from typing import Any


async def gather_batch[T](calls: list[Coroutine[Any, Any, T]]) -> list[T]:
    """Return results in submission order and release siblings on failure."""
    if len(calls) == 1:
        return [await calls[0]]
    jobs = [asyncio.create_task(call) for call in calls]
    try:
        return await asyncio.gather(*jobs)
    except (Exception, asyncio.CancelledError):
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        raise
