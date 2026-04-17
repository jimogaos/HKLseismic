from __future__ import annotations


def normalize_horizon_points(points: object) -> list[dict]:
    if not isinstance(points, list):
        return []

    normalized_points: list[dict] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        try:
            z_value = float(point.get("z"))
        except Exception:
            continue

        normalized_point: dict[str, float] = {"z": float(z_value)}
        for key in ("x", "y", "inline", "crossline"):
            try:
                numeric_value = float(point.get(key))
            except Exception:
                continue
            normalized_point[key] = float(numeric_value)
        normalized_points.append(normalized_point)
    return normalized_points


def horizon_revision_token(horizon_payload: dict) -> str:
    return str((horizon_payload or {}).get("notes") or "")
