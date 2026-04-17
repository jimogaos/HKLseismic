from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QTimer

try:
    from ui_session_state import UiSessionState, object_id_requires_deferred_restore
except ImportError:
    from ..ui_session_state import UiSessionState, object_id_requires_deferred_restore


def choose_restore_project_id(
    state: UiSessionState | None,
    *,
    available_project_ids: list[int] | tuple[int, ...],
) -> int | None:
    normalized_ids = sorted(int(project_id) for project_id in available_project_ids)
    if not normalized_ids:
        return None
    if state is not None and state.last_project_id is not None and int(state.last_project_id) in normalized_ids:
        return int(state.last_project_id)
    return int(normalized_ids[0])


def should_retry_deferred_restore(
    state: UiSessionState | None,
    *,
    load_in_progress: bool,
) -> bool:
    if load_in_progress or state is None:
        return False
    return object_id_requires_deferred_restore(state.selected_object_id)


@dataclass
class ResourceTreeController:
    main_window: object

    def setup(self) -> None:
        return None

    def restore_saved_session(self) -> None:
        self.main_window._restore_saved_ui_session_state()

    def save_current_session(self) -> None:
        self.main_window._save_current_ui_session_state()

    def retry_restore_after_tree_refresh(self) -> None:
        if self.main_window._pending_ui_session_restore is not None:
            QTimer.singleShot(0, self.main_window._restore_saved_ui_session_state)

    def select_project(self, project_id: int) -> None:
        self.main_window._select_project_in_tree(int(project_id))

    def find_tree_item(self, object_id: str):
        return self.main_window._find_tree_item_by_object_id(object_id)

    def select_first_available_project_root(self) -> None:
        self.main_window._select_first_available_project_root()
