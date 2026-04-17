from __future__ import annotations

import json
import os
import shutil

import numpy as np


def _payload_get(payload: object, key: str, default=None):
    if isinstance(payload, dict):
        return payload.get(key, default)
    getter = getattr(payload, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except Exception:
            return default
    try:
        return payload[key]
    except Exception:
        return default


def _parse_notes_json(notes_json: str) -> dict:
    try:
        payload = json.loads(notes_json or "{}")
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _merge_import_notes(notes_json: str, **extra_values) -> str:
    notes_payload = _parse_notes_json(notes_json)
    notes_payload.update(extra_values)
    return json.dumps(notes_payload, ensure_ascii=False)


def _sanitize_file_component(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "seismic_dataset"


def _make_unique_directory(path: str) -> str:
    if not os.path.exists(path):
        return path
    index = 1
    while True:
        candidate = f"{path}_{index}"
        if not os.path.exists(candidate):
            return candidate
        index += 1


def _safe_float(value: object) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _normalize_well_location_records(records: object) -> list[dict]:
    if not isinstance(records, list):
        return []
    normalized_records: list[dict] = []
    for record in records:
        if isinstance(record, dict):
            normalized_records.append(dict(record))
    return normalized_records


def _write_well_location_cache_records(records: list[dict], json_path: str, npz_path: str) -> None:
    normalized_records = _normalize_well_location_records(records)
    if json_path:
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as cache_file:
            json.dump(normalized_records, cache_file, ensure_ascii=False, indent=2)

    if npz_path:
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)
        names: list[str] = []
        x_values: list[float] = []
        y_values: list[float] = []
        for record in normalized_records:
            well_name = str(record.get("well_name") or "").strip()
            x_value = _safe_float(record.get("x"))
            y_value = _safe_float(record.get("y"))
            if not well_name or x_value is None or y_value is None:
                continue
            names.append(well_name)
            x_values.append(float(x_value))
            y_values.append(float(y_value))
        np.savez_compressed(
            npz_path,
            well_name=np.asarray(names, dtype=str),
            x=np.asarray(x_values, dtype=np.float64),
            y=np.asarray(y_values, dtype=np.float64),
        )


def resolve_well_location_cache_paths(dataset_payload: dict) -> dict[str, str]:
    notes_payload = _parse_notes_json(_payload_get(dataset_payload, "notes", ""))
    dataset_dir = str(notes_payload.get("dataset_dir") or "").strip()
    json_path = str(notes_payload.get("wells_cache_json_path") or "").strip()
    npz_path = str(notes_payload.get("wells_cache_npz_path") or "").strip()
    if dataset_dir:
        if not json_path:
            json_path = os.path.join(dataset_dir, "wells.json")
        if not npz_path:
            npz_path = os.path.join(dataset_dir, "wells_xy.npz")
    return {
        "dataset_dir": dataset_dir,
        "json_path": json_path,
        "npz_path": npz_path,
    }


def resolve_horizon_cache_paths(dataset_payload: dict) -> dict[str, str]:
    notes_payload = _parse_notes_json(_payload_get(dataset_payload, "notes", ""))
    dataset_dir = str(notes_payload.get("dataset_dir") or "").strip()
    points_json_path = str(notes_payload.get("points_json_path") or "").strip()
    if dataset_dir and not points_json_path:
        points_json_path = os.path.join(dataset_dir, "horizon_points.json")
    return {
        "dataset_dir": dataset_dir,
        "points_json_path": points_json_path,
    }


def resolve_seismic_slice_cache_paths(dataset_payload: dict) -> dict[str, str]:
    notes_payload = _parse_notes_json(_payload_get(dataset_payload, "notes", ""))
    dataset_dir = str(notes_payload.get("dataset_dir") or "").strip()
    grid_npz_path = str(notes_payload.get("grid_npz_path") or "").strip()
    dataset_meta_path = str(notes_payload.get("dataset_meta_path") or "").strip()
    if dataset_dir and not grid_npz_path:
        grid_npz_path = os.path.join(dataset_dir, "slice_grid.npz")
    if dataset_dir and not dataset_meta_path:
        dataset_meta_path = os.path.join(dataset_dir, "dataset_meta.json")
    return {
        "dataset_dir": dataset_dir,
        "grid_npz_path": grid_npz_path,
        "dataset_meta_path": dataset_meta_path,
    }


def prepare_well_location_storage(workspace_root: str, project_id: int, payload: dict) -> dict:
    metadata = dict(payload)
    source_path = str(metadata.get("file_path") or "").strip()
    dataset_name = str(metadata.get("name") or "").strip() or "well_locations"

    project_dir = os.path.join(workspace_root, "well_location", f"project_{int(project_id)}")
    os.makedirs(project_dir, exist_ok=True)
    dataset_dir = _make_unique_directory(os.path.join(project_dir, _sanitize_file_component(dataset_name)))
    os.makedirs(dataset_dir, exist_ok=True)

    managed_file_path = ""
    try:
        if source_path and os.path.isfile(source_path):
            source_ext = os.path.splitext(source_path)[1] or ".txt"
            managed_file_path = os.path.join(dataset_dir, f"source{source_ext}")
            shutil.copy2(source_path, managed_file_path)

        records = _normalize_well_location_records(json.loads(metadata.get("wells_json") or "[]"))
        wells_json_path = os.path.join(dataset_dir, "wells.json")
        wells_npz_path = os.path.join(dataset_dir, "wells_xy.npz")
        _write_well_location_cache_records(records, wells_json_path, wells_npz_path)

        dataset_meta = {
            "name": dataset_name,
            "source_file_path": source_path,
            "managed_file_path": managed_file_path,
            "dataset_dir": dataset_dir,
            "wells_cache_json_path": wells_json_path,
            "wells_cache_npz_path": wells_npz_path,
            "well_count": int(metadata.get("well_count", len(records))),
        }
        with open(os.path.join(dataset_dir, "dataset_meta.json"), "w", encoding="utf-8") as meta_file:
            json.dump(dataset_meta, meta_file, ensure_ascii=False, indent=2)

        metadata["file_path"] = managed_file_path or source_path
        metadata["notes"] = _merge_import_notes(
            metadata.get("notes", ""),
            source_file_path=source_path,
            managed_file_path=managed_file_path,
            dataset_dir=dataset_dir,
            wells_cache_json_path=wells_json_path,
            wells_cache_npz_path=wells_npz_path,
            imported_by="well_location_storage",
        )
        return metadata
    except Exception:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise

