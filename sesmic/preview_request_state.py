from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PendingSelection:
    selection_type: str
    payload: dict[str, Any]


class LatestSelectionBuffer:
    def __init__(self) -> None:
        self._pending: PendingSelection | None = None

    def push(self, selection_type: str, payload: dict[str, Any]) -> None:
        self._pending = PendingSelection(
            selection_type=str(selection_type or ""),
            payload=dict(payload),
        )

    def pop_latest(self) -> PendingSelection | None:
        latest = self._pending
        self._pending = None
        return latest
