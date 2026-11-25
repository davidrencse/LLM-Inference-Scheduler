from __future__ import annotations

import asyncio
import datetime
import json
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

from scheduler.cache.keys import KeyScope, PrefixKeyer

Messages = Sequence[dict[str, str]]


class ChatTokenizer(Protocol):
    def encode_chat(self, messages: Messages) -> tuple[int, ...]: ...


class HFChatTokenizer:
    def __init__(self, directory: Path) -> None:
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        cfg = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
        template = cfg.get("chat_template")
        separate = directory / "chat_template.jinja"
        if separate.exists():
            template = separate.read_text(encoding="utf-8")
        if not isinstance(template, str):
            raise ValueError("the pinned tokenizer has no single chat template")

        def fail(message: str) -> None:
            raise ValueError(message)

        def to_json(value: Any, indent: int | None = None) -> str:
            return json.dumps(value, ensure_ascii=False, indent=indent)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.filters["tojson"] = to_json
        env.globals["raise_exception"] = fail
        env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
        self._template = env.from_string(template)
        self._special = {
            k: v["content"] if isinstance(v, dict) else v
            for k, v in cfg.items()
            if k in ("bos_token", "eos_token", "pad_token", "unk_token") and v is not None
        }

    def encode_chat(self, messages: Messages) -> tuple[int, ...]:
        text = self._template.render(messages=messages, add_generation_prompt=True, **self._special)
        return tuple(self._tokenizer.encode(text, add_special_tokens=False).ids)


class MockTokenizer:
    def encode_chat(self, messages: Messages) -> tuple[int, ...]:
        words = [w for m in messages for w in (f"<{m['role']}>", *m["content"].split())]
        return tuple(zlib.crc32(w.encode()) & 0xFFFF for w in (*words, "<assistant>"))


def load_tokenizer(spec: str) -> ChatTokenizer:
    return MockTokenizer() if spec == "mock" else HFChatTokenizer(Path(spec))


class AnalyzerBusy(RuntimeError):
    pass


class Analyzer:
    def __init__(self, tokenizer: ChatTokenizer, keyer: PrefixKeyer, *, threads: int, backlog: int) -> None:
        self._tokenizer, self._keyer = tokenizer, keyer
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="analyzer")
        self._free = threads + backlog

    async def analyze(
        self, messages: Messages, scope: KeyScope, max_tokens: int
    ) -> tuple[tuple[int, ...], tuple[bytes, ...]]:
        if self._free <= 0:
            raise AnalyzerBusy
        self._free -= 1

        def work() -> tuple[tuple[int, ...], tuple[bytes, ...]]:
            tokens = self._tokenizer.encode_chat(messages)
            return tokens, self._keyer.keys(tokens, scope) if len(tokens) <= max_tokens else ()

        future = asyncio.get_running_loop().run_in_executor(self._pool, work)
        future.add_done_callback(self._done)
        return await asyncio.shield(future)

    def _done(self, future: asyncio.Future[Any]) -> None:
        self._free += 1
        if not future.cancelled():
            future.exception()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
