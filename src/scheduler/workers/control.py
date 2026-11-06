from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence


class SubprocessController:
    def __init__(
        self, command: Sequence[str], env: Mapping[str, str] | None = None, stop_timeout: float = 20.0
    ) -> None:
        self._command, self._env, self._timeout = list(command), dict(env or {}), stop_timeout
        self._process: subprocess.Popen[bytes] | None = None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process else None

    async def start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self._process = await asyncio.to_thread(self._spawn)

    def _spawn(self) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            self._command,
            env={**os.environ, **self._env},
            stdin=subprocess.DEVNULL,
            start_new_session=sys.platform != "win32",
        )

    async def stop(self) -> bool:
        if self._process is None:
            return False
        return await asyncio.to_thread(self._stop, self._process)

    def _stop(self, process: subprocess.Popen[bytes]) -> bool:
        if sys.platform == "win32":
            if process.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
            try:
                process.wait(self._timeout)
            except subprocess.TimeoutExpired:
                return False
            return True
        else:
            return self._group_gone(process, signal.SIGTERM) or self._group_gone(process, signal.SIGKILL)

    if sys.platform != "win32":

        def _group_gone(self, process: subprocess.Popen[bytes], sig: signal.Signals) -> bool:
            deadline = time.monotonic() + self._timeout
            try:
                os.killpg(process.pid, sig)
                while time.monotonic() < deadline:
                    process.poll()
                    os.killpg(process.pid, 0)
                    time.sleep(0.05)
            except ProcessLookupError:
                return True
            return False
