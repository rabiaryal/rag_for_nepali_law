"""Small thread-safe TTL + LRU cache for /ask responses.

Legal answers are deterministic at temperature 0 and the corpus changes only on
re-ingestion, so identical questions can be served for free. The key includes the
experiment and prompt version, so changing either invalidates stale answers.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from typing import Any


def cache_key(
    question: str, language: str, experiment: str, prompt_version: str, extra: Any
) -> str:
    normalized = re.sub(r"\s+", " ", question.strip().lower())
    return f"{experiment}|{prompt_version}|{language}|{normalized}|{extra!r}"


class ResponseCache:
    def __init__(self, maxsize: int = 256, ttl_s: float = 3600.0) -> None:
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            stored_at, value = item
            if time.monotonic() - stored_at > self.ttl_s:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)
