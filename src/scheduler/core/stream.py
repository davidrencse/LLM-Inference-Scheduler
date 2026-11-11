from __future__ import annotations

import asyncio
from collections import deque

from scheduler.workers.base import StreamItem

from .types import ClientTerminal


class StreamBuffer:
    def __init__(self, maxsize: int) -> None:
        self._max = maxsize
        self._items: deque[StreamItem] = deque()
        self._terminal: ClientTerminal | None = None
        self._readable, self._writable = asyncio.Event(), asyncio.Event()
        self._writable.set()

    async def put(self, item: StreamItem, timeout: float) -> bool:
        if len(self._items) >= self._max and self._terminal is None:
            self._writable.clear()
            try:
                async with asyncio.timeout(timeout):
                    await self._writable.wait()
            except TimeoutError:
                return False
        if self._terminal is None:
            self._items.append(item)
            self._readable.set()
        return True

    def finish(self, terminal: ClientTerminal) -> None:
        if self._terminal is None:
            self._terminal = terminal
            self._readable.set()
            self._writable.set()

    async def get(self) -> StreamItem | ClientTerminal:
        while True:
            if self._items:
                item = self._items.popleft()
                self._writable.set()
                return item
            if self._terminal is not None:
                return self._terminal
            self._readable.clear()
            await self._readable.wait()

    def __len__(self) -> int:
        return len(self._items)
