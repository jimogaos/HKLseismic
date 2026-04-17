from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class UiSessionState:
    last_project_id: int | None = None
    selected_object_id: str = ""
    selected_payload_snapshot: dict[str, Any] = field(default_factory=dict)


def _optional_int(value: object) -> int | None:
    try:
        if value in (None, ""):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def session_state_path(workspace_root: str | os.PathLike[str]) -> Path:
    return Path(workspace_root) / "ui_session_state.json"


def build_ui_session_state(
    *,
    current_project_id: int | None,
    selected_object_id: str,
    payload: dict[str, Any] | None,
) -> UiSessionState:
    return UiSessionState(
        last_project_id=_optional_int(current_project_id),
        selected_object_id=str(selected_object_id or "").strip(),
        selected_payload_snapshot=dict(payload) if isinstance(payload, dict) else {},
    )


def save_ui_session_state(
    workspace_root: str | os.PathLike[str],
    state: UiSessionState | None,
) -> None:
    if state is None:
        return
    path = session_state_path(workspace_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_project_id": state.last_project_id,
        "selected_object_id": state.selected_object_id,
        "selected_payload_snapshot": dict(state.selected_payload_snapshot),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_ui_session_state(workspace_root: str | os.PathLike[str]) -> UiSessionState | None:
    path = session_state_path(workspace_root)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    snapshot = payload.get("selected_payload_snapshot")
    return UiSessionState(
        last_project_id=_optional_int(payload.get("last_project_id")),
        selected_object_id=str(payload.get("selected_object_id") or "").strip(),
        selected_payload_snapshot=dict(snapshot) if isinstance(snapshot, dict) else {},
    )


def object_id_requires_deferred_restore(object_id: str) -> bool:
    normalized = str(object_id or "").strip()
    return normalized.startswith("well:") or normalized.startswith("well_log_curve:") or normalized.startswith("well_trajectory_entry:")


def resolve_project_restore_target(
    *,
    last_project_id: int | None,
    available_project_ids: list[int] | tuple[int, ...],
) -> int | None:
    normalized_ids = sorted(
        {
            int(project_id)
            for project_id in available_project_ids
            if _optional_int(project_id) is not None
        }
    )
    if not normalized_ids:
        return None
    preferred_project_id = _optional_int(last_project_id)
    if preferred_project_id is not None and int(preferred_project_id) in normalized_ids:
        return int(preferred_project_id)
    return int(normalized_ids[0])


def restore_object_candidates(state: UiSessionState | None) -> list[str]:
    if state is None:
        return []
    candidates: list[str] = []
    selected_object_id = str(state.selected_object_id or "").strip()
    if selected_object_id:
        candidates.append(selected_object_id)

    snapshot = dict(state.selected_payload_snapshot or {})
    project_id = _optional_int(snapshot.get("project_id"))
    if project_id is None:
        project_id = state.last_project_id
    parent_well_key = str(snapshot.get("parent_well_key") or snapshot.get("well_key") or "").strip()

    if selected_object_id.startswith(("well_log_curve:", "well_trajectory_entry:")) and project_id is not None and parent_well_key:
        candidates.append(f"well:{int(project_id)}:{parent_well_key}")
    elif selected_object_id.startswith("well:") and project_id is not None and parent_well_key:
        candidates.append(f"well:{int(project_id)}:{parent_well_key}")

    if project_id is not None:
        candidates.append(f"project:{int(project_id)}")

    deduped: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in deduped:
            deduped.append(candidate)
    return deduped
