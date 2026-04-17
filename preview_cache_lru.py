from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass(frozen=True)
class PreviewCacheWriteResult:
    cache_size: int
    cache_limit: int
    evicted_keys: list[tuple[str, int]]


class PreviewCacheLru:
    def __init__(self, limit: int = 32) -> None:
        self.limit = max(1, int(limit))
        self._entries: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()

    def get(self, key: tuple[str, int], default: Any = None) -> dict[str, Any] | Any:
        normalized_key = (str(key[0]), int(key[1]))
        if normalized_key not in self._entries:
            return default
        value = dict(self._entries.pop(normalized_key))
        self._entries[normalized_key] = dict(value)
        return dict(value)

    def put(self, key: tuple[str, int], payload: dict[str, Any]) -> PreviewCacheWriteResult:
        normalized_key = (str(key[0]), int(key[1]))
        if normalized_key in self._entries:
            self._entries.pop(normalized_key)
        self._entries[normalized_key] = dict(payload)
        evicted_keys: list[tuple[str, int]] = []
        while len(self._entries) > self.limit:
            oldest_key, _oldest_value = self._entries.popitem(last=False)
            evicted_keys.append(oldest_key)
        return PreviewCacheWriteResult(
            cache_size=len(self._entries),
            cache_limit=self.limit,
            evicted_keys=evicted_keys,
        )

    def __setitem__(self, key: tuple[str, int], payload: dict[str, Any]) -> None:
        self.put(key, payload)

    def pop(self, key: tuple[str, int], default: Any = None) -> dict[str, Any] | Any:
        normalized_key = (str(key[0]), int(key[1]))
        value = self._entries.pop(normalized_key, default)
        return dict(value) if isinstance(value, dict) else value

    def clear(self) -> None:
        self._entries.clear()

    def keys(self) -> Iterator[tuple[str, int]]:
        return iter(self._entries.keys())

    def __len__(self) -> int:
        return len(self._entries)
