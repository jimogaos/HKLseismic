from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Callable, Iterable

from PyQt6.QtCore import QObject, pyqtSignal


@dataclass
class WorkspaceUiState:
    current_project_id: int | None = None
    current_view_type: str = "workspace_overview"
    current_display_window: str = "main"
    selected_dataset_type: str = ""
    selected_dataset_id: int | None = None
    attribute_dataset_id: int | None = None
    current_well_name: str = ""


@dataclass
class SlicePositionState:
    dataset_payload: dict[str, object] = field(default_factory=dict)
    dataset_id: int | None = None
    inline_no: int | None = None
    crossline_no: int | None = None
    time_ms: float | None = None


@dataclass
class SyntheticUiState:
    project_id: int | None = None
    seismic_dataset_id: int | None = None
    well_name: str = ""
    dt_curve_key: str = ""
    rhob_curve_key: str = ""
    wavelet_source_mode: str = "ricker"
    saved_wavelet_id: int | None = None
    dominant_frequency_hz: float = 30.0
    wavelet_length_ms: float = 120.0
    time_shift_ms: float = 0.0
    trace_count: int = 10
    constant_density_gcc: float = 2.35
    request_payload: dict[str, object] = field(default_factory=dict)


@dataclass
class RenderUiState:
    display_window: tuple[float, float] | None = None
    section_color_project_id: int | None = None
    section_color_dataset_name: str = ""
    section_color_settings: dict[str, object] = field(default_factory=dict)


@dataclass
class AppUiState:
    workspace: WorkspaceUiState = field(default_factory=WorkspaceUiState)
    slice_position: SlicePositionState = field(default_factory=SlicePositionState)
    synthetic: SyntheticUiState = field(default_factory=SyntheticUiState)
    render: RenderUiState = field(default_factory=RenderUiState)


@dataclass(frozen=True)
class AppStateChange:
    previous_state: AppUiState
    current_state: AppUiState
    changed_paths: tuple[str, ...]


def _path_matches_prefix(path: str, prefix: str) -> bool:
    normalized_path = str(path or "").strip(".")
    normalized_prefix = str(prefix or "").strip(".")
    if not normalized_path or not normalized_prefix:
        return False
    return normalized_path == normalized_prefix or normalized_path.startswith(f"{normalized_prefix}.")


def _collect_changed_paths(prefix: str, previous_value, current_value) -> list[str]:
    if is_dataclass(previous_value) and is_dataclass(current_value):
        changed_paths: list[str] = []
        for state_field in fields(previous_value):
            child_prefix = f"{prefix}.{state_field.name}" if prefix else str(state_field.name)
            changed_paths.extend(
                _collect_changed_paths(
                    child_prefix,
                    getattr(previous_value, state_field.name),
                    getattr(current_value, state_field.name),
                )
            )
        return changed_paths
    if previous_value != current_value:
        return [prefix]
    return []


class AppStateStore(QObject):
    stateChanged = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._state = AppUiState()
        self._subscribers: list[tuple[tuple[str, ...], Callable[[AppStateChange], None]]] = []

    def state(self) -> AppUiState:
        return deepcopy(self._state)

    def subscribe(
        self,
        prefixes: Iterable[str],
        callback: Callable[[AppStateChange], None],
    ) -> Callable[[], None]:
        normalized_prefixes = tuple(
            str(prefix).strip(".")
            for prefix in prefixes
            if str(prefix or "").strip(".")
        )
        self._subscribers.append((normalized_prefixes, callback))

        def unsubscribe() -> None:
            try:
                self._subscribers.remove((normalized_prefixes, callback))
            except ValueError:
                return

        return unsubscribe

    def update_workspace(self, **updates) -> AppStateChange | None:
        return self._update_section("workspace", updates)

    def update_slice_position(self, **updates) -> AppStateChange | None:
        return self._update_section("slice_position", updates)

    def update_synthetic(self, **updates) -> AppStateChange | None:
        return self._update_section("synthetic", updates)

    def update_render(self, **updates) -> AppStateChange | None:
        return self._update_section("render", updates)

    def _update_section(self, section_name: str, updates: dict) -> AppStateChange | None:
        section_state = getattr(self._state, section_name)
        resolved_updates = {
            key: deepcopy(value)
            for key, value in updates.items()
            if hasattr(section_state, key)
        }
        if not resolved_updates:
            return None

        previous_state = deepcopy(self._state)
        next_section_state = replace(section_state, **resolved_updates)
        next_state = replace(self._state, **{section_name: next_section_state})
        changed_paths = tuple(_collect_changed_paths("", previous_state, next_state))
        if not changed_paths:
            return None

        self._state = next_state
        change = AppStateChange(
            previous_state=previous_state,
            current_state=deepcopy(self._state),
            changed_paths=changed_paths,
        )
        self.stateChanged.emit(change)
        for prefixes, callback in list(self._subscribers):
            if not prefixes:
                continue
            if any(
                _path_matches_prefix(path, prefix)
                for path in changed_paths
                for prefix in prefixes
            ):
                callback(change)
        return change
