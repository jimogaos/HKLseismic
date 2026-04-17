from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

PREVIEW_SNAPSHOT_VERSION = 1
_ARRAY_TOKEN_KEY = "__preview_array__"


def snapshot_paths_for_storage_dir(storage_dir: str | os.PathLike[str]) -> tuple[Path, Path]:
    root = Path(storage_dir)
    return root / "preview_snapshot.json", root / "preview_snapshot.npz"


def _storage_dir_for_dataset(dataset_payload: dict[str, Any]) -> Path | None:
    file_path = str(dataset_payload.get("file_path") or "").strip()
    if not file_path:
        return None
    return Path(file_path).resolve().parent


def build_preview_snapshot_signature(dataset_type: str, dataset_payload: dict[str, Any]) -> dict[str, Any]:
    file_path = str(dataset_payload.get("file_path") or "").strip()
    file_mtime: float | None = None
    if file_path and os.path.exists(file_path):
        file_mtime = os.path.getmtime(file_path)
    return {
        "dataset_type": str(dataset_type or "").strip().lower(),
        "dataset_id": int(dataset_payload.get("id") or 0),
        "file_path": file_path,
        "file_mtime": file_mtime,
        "notes": str(dataset_payload.get("notes") or ""),
        "version": PREVIEW_SNAPSHOT_VERSION,
    }


def _array_archive_key(path_tokens: tuple[str, ...]) -> str:
    return "__".join(path_tokens) if path_tokens else "root"


def _serialize_snapshot_value(
    value: Any,
    *,
    arrays: dict[str, np.ndarray],
    path_tokens: tuple[str, ...],
) -> Any:
    if isinstance(value, np.ndarray):
        archive_key = _array_archive_key(path_tokens)
        arrays[archive_key] = np.asarray(value)
        return {_ARRAY_TOKEN_KEY: archive_key}
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {
            str(key): _serialize_snapshot_value(
                item,
                arrays=arrays,
                path_tokens=(*path_tokens, str(key)),
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _serialize_snapshot_value(
                item,
                arrays=arrays,
                path_tokens=(*path_tokens, str(index)),
            )
            for index, item in enumerate(value)
        ]
    return value


def _deserialize_snapshot_value(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, dict):
        array_key = value.get(_ARRAY_TOKEN_KEY)
        if isinstance(array_key, str):
            array_value = arrays.get(array_key)
            return np.asarray(array_value) if array_value is not None else None
        return {key: _deserialize_snapshot_value(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [_deserialize_snapshot_value(item, arrays) for item in value]
    return value


def store_preview_snapshot(dataset_type: str, dataset_payload: dict[str, Any], preview_payload: dict[str, Any]) -> bool:
    storage_dir = _storage_dir_for_dataset(dataset_payload)
    if storage_dir is None:
        return False
    storage_dir.mkdir(parents=True, exist_ok=True)
    meta_path, array_path = snapshot_paths_for_storage_dir(storage_dir)
    arrays: dict[str, np.ndarray] = {}
    meta_payload = {
        "snapshot_version": PREVIEW_SNAPSHOT_VERSION,
        "signature": build_preview_snapshot_signature(dataset_type, dataset_payload),
        "preview_payload": _serialize_snapshot_value(
            dict(preview_payload),
            arrays=arrays,
            path_tokens=("preview_payload",),
        ),
    }
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(array_path, **arrays)
    return True


def load_preview_snapshot(dataset_type: str, dataset_payload: dict[str, Any]) -> dict[str, Any] | None:
    storage_dir = _storage_dir_for_dataset(dataset_payload)
    if storage_dir is None:
        return None
    meta_path, array_path = snapshot_paths_for_storage_dir(storage_dir)
    if not meta_path.exists() or not array_path.exists():
        return None
    try:
        meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta_payload.get("snapshot_version") or 0) != PREVIEW_SNAPSHOT_VERSION:
            return None
        expected_signature = build_preview_snapshot_signature(dataset_type, dataset_payload)
        if meta_payload.get("signature") != expected_signature:
            return None
        with np.load(array_path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        preview_payload = _deserialize_snapshot_value(meta_payload.get("preview_payload"), arrays)
        return dict(preview_payload) if isinstance(preview_payload, dict) else None
    except Exception:
        return None
