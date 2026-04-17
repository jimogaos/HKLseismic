from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class ShellUiBridge(Protocol):
    def show_status(self, message: str) -> None: ...
    def show_info(self, title: str, message: str) -> None: ...
    def show_warning(self, title: str, message: str) -> None: ...
    def show_error(self, title: str, message: str) -> None: ...


@dataclass(frozen=True)
class ControllerDependencies:
    db: Any
    app_state_store: Any
    task_scheduler: Any
    progress_task_ui: Any
    tree_widget: Any
    graphics_panel: Any
    shell_ui: ShellUiBridge


def resolve_shell_message(message: object) -> str:
    return str(message or "").strip()
