from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import Qt


@dataclass(frozen=True)
class WellCheckSummary:
    state: Qt.CheckState
    checked_count: int
    total_count: int


def summarize_well_check_states(states: list[Qt.CheckState]) -> WellCheckSummary:
    normalized_states = [Qt.CheckState(state) for state in states]
    total_count = len(normalized_states)
    checked_count = sum(1 for state in normalized_states if state == Qt.CheckState.Checked)
    if total_count == 0 or checked_count == 0:
        resolved_state = Qt.CheckState.Unchecked
    elif checked_count >= total_count:
        resolved_state = Qt.CheckState.Checked
    else:
        resolved_state = Qt.CheckState.PartiallyChecked
    return WellCheckSummary(
        state=resolved_state,
        checked_count=checked_count,
        total_count=total_count,
    )


def should_apply_select_all_bulk_change(
    state: Qt.CheckState,
    *,
    sync_in_progress: bool,
) -> bool | None:
    if sync_in_progress:
        return None
    normalized_state = Qt.CheckState(state)
    if normalized_state == Qt.CheckState.PartiallyChecked:
        return None
    return normalized_state == Qt.CheckState.Checked
