from __future__ import annotations

from dataclasses import dataclass


def resolve_navigation_route(payload: dict | None) -> tuple[str, object | None]:
    resolved_payload = dict(payload) if isinstance(payload, dict) else {}
    node_type = str(resolved_payload.get("node_type") or "").strip().lower()
    if node_type == "project":
        project_id = resolved_payload.get("project_id")
        return ("project", int(project_id)) if project_id is not None else ("workspace", None)
    if node_type == "category":
        project_id = resolved_payload.get("project_id")
        return ("project", int(project_id)) if project_id is not None else ("workspace", None)
    if node_type == "dataset":
        dataset_type = str(resolved_payload.get("dataset_type") or "").strip().lower()
        dataset_id = resolved_payload.get("dataset_id")
        project_id = resolved_payload.get("project_id")
        if dataset_type and dataset_id is not None:
            return ("dataset", (dataset_type, int(dataset_id), int(project_id) if project_id is not None else None))
    return ("workspace", None)


@dataclass
class WorkspaceNavigationController:
    main_window: object

    def route_payload(self, payload: dict | None) -> tuple[str, object | None]:
        return resolve_navigation_route(payload)

    def current_route(self) -> tuple[str, object | None]:
        return self.route_payload(self.main_window._current_tree_payload())
