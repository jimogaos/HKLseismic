#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
import re

import numpy as np
import segyio

from PyQt6.QtCore import QObject, QPoint, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


FIELD_OPTIONS: list[tuple[str, str]] = [
    ("x", "横坐标"),
    ("y", "纵坐标"),
    ("z", "时间/深度"),
    ("inline", "inline"),
    ("crossline", "crossline"),
    ("ignore", "取消定制"),
]
REQUIRED_FIELDS = {"x", "y", "z"}
REQUIRED_FIELD_MARKER = " \N{TRIANGULAR FLAG ON POST}"
FIELD_ALIASES = {
    "x": ("x", "xcoord", "coordx", "easting", "lon", "横坐标"),
    "y": ("y", "ycoord", "coordy", "northing", "lat", "纵坐标"),
    "z": ("z", "time", "twt", "time_ms", "depth", "时间", "深度", "time(ms)", "时间深度"),
    "inline": ("inline", "iline", "inl", "line", "line_no", "测线", "线号"),
    "crossline": ("crossline", "xline", "xln", "cdp", "trace", "道号"),
}


class SeismicHorizonImportCancelledError(RuntimeError):
    pass


def _merge_import_notes(notes_json: str, **extra_values) -> str:
    try:
        payload = json.loads(notes_json) if notes_json else {}
        if not isinstance(payload, dict):
            payload = {"raw_notes": payload}
    except Exception:
        payload = {"raw_notes": notes_json}
    payload.update(extra_values)
    return json.dumps(payload, ensure_ascii=False)


def _split_line(line: str, mode: str, other: str = "") -> list[str]:
    if mode == "tab":
        return line.split("\t")
    if mode == "comma":
        return line.split(",")
    if mode == "semicolon":
        return line.split(";")
    if mode == "other":
        return line.split(other) if other else [line]
    stripped = line.strip()
    return re.split(r"\s+", stripped) if stripped else [""]


def _safe_float(value) -> float | None:
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _safe_int(value, default: int | None = None) -> int | None:
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def _parse_notes_json(notes_json: str) -> dict:
    if not notes_json:
        return {}
    try:
        payload = json.loads(str(notes_json))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _payload_get(payload: object, key: str, default=None):
    if isinstance(payload, dict):
        return payload.get(key, default)
    keys = getattr(payload, "keys", None)
    if callable(keys):
        try:
            if key in keys():
                return payload[key]
        except Exception:
            return default
    try:
        return payload[key]
    except Exception:
        return default


def _resolve_seismic_transform_cache_path(dataset_payload: dict) -> str:
    notes_payload = _parse_notes_json(str(_payload_get(dataset_payload, "notes", "") or ""))
    cache_path = str(
        _payload_get(dataset_payload, "xy_grid_transform_path", "")
        or notes_payload.get("xy_grid_transform_path")
        or ""
    ).strip()
    if cache_path:
        return cache_path
    dataset_dir = str(
        _payload_get(dataset_payload, "dataset_dir", "")
        or notes_payload.get("dataset_dir")
        or ""
    ).strip()
    if dataset_dir:
        return os.path.join(dataset_dir, "xy_grid_transform.json")
    return ""


def _load_xy_to_grid_transform_cache(cache_path: str) -> dict | None:
    if not cache_path or not os.path.isfile(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as cache_file:
            payload = json.load(cache_file)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    try:
        inline_coef = np.asarray(payload["inline_coef"], dtype=np.float64)
        crossline_coef = np.asarray(payload["crossline_coef"], dtype=np.float64)
    except Exception:
        return None
    if inline_coef.shape != (3,) or crossline_coef.shape != (3,):
        return None
    return {
        "inline_coef": inline_coef,
        "crossline_coef": crossline_coef,
        "inline_rmse": float(payload.get("inline_rmse", 0.0)),
        "crossline_rmse": float(payload.get("crossline_rmse", 0.0)),
    }


def _write_xy_to_grid_transform_cache(cache_path: str, transform: dict) -> None:
    if not cache_path:
        return
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    payload = {
        "inline_coef": np.asarray(transform["inline_coef"], dtype=np.float64).tolist(),
        "crossline_coef": np.asarray(transform["crossline_coef"], dtype=np.float64).tolist(),
        "inline_rmse": float(transform.get("inline_rmse", 0.0)),
        "crossline_rmse": float(transform.get("crossline_rmse", 0.0)),
    }
    with open(cache_path, "w", encoding="utf-8") as cache_file:
        json.dump(payload, cache_file, ensure_ascii=False, indent=2)


def _apply_coordinate_scalar(values: np.ndarray, scalar_value: float) -> np.ndarray:
    if scalar_value == 0:
        return values
    if scalar_value > 0:
        return values * scalar_value
    return values / abs(scalar_value)


def _build_xy_to_grid_transform(dataset_payload: dict, sample_limit: int = 20000) -> dict | None:
    file_path = str(_payload_get(dataset_payload, "file_path", "") or "").strip()
    if not file_path or not os.path.isfile(file_path):
        return None

    cache_path = _resolve_seismic_transform_cache_path(dataset_payload)
    cached_transform = _load_xy_to_grid_transform_cache(cache_path)
    if cached_transform is not None:
        return cached_transform

    notes_payload = _parse_notes_json(str(_payload_get(dataset_payload, "notes", "") or ""))
    inline_field = _safe_int(notes_payload.get("inline_field"), 189)
    crossline_field = _safe_int(notes_payload.get("crossline_field"), 193)
    x_field = _safe_int(notes_payload.get("x_field"), 73)
    y_field = _safe_int(notes_payload.get("y_field"), 77)
    coord_scalar_field = _safe_int(notes_payload.get("coord_scalar_field"), 71)
    if inline_field is None or crossline_field is None or x_field is None or y_field is None:
        return None

    try:
        with segyio.open(file_path, "r", ignore_geometry=True) as segy_file:
            inline_values = np.asarray(segy_file.attributes(int(inline_field))[:], dtype=np.float64)
            crossline_values = np.asarray(segy_file.attributes(int(crossline_field))[:], dtype=np.float64)
            x_values = np.asarray(segy_file.attributes(int(x_field))[:], dtype=np.float64)
            y_values = np.asarray(segy_file.attributes(int(y_field))[:], dtype=np.float64)
            coord_scalar = (
                float(segy_file.header[0].get(int(coord_scalar_field), 1))
                if coord_scalar_field is not None
                else 1.0
            )
    except Exception:
        return None

    x_values = _apply_coordinate_scalar(x_values, coord_scalar)
    y_values = _apply_coordinate_scalar(y_values, coord_scalar)
    valid_mask = (
        np.isfinite(inline_values)
        & np.isfinite(crossline_values)
        & np.isfinite(x_values)
        & np.isfinite(y_values)
    )
    if int(np.count_nonzero(valid_mask)) < 3:
        return None

    inline_values = inline_values[valid_mask]
    crossline_values = crossline_values[valid_mask]
    x_values = x_values[valid_mask]
    y_values = y_values[valid_mask]
    if np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return None

    if inline_values.size > sample_limit:
        sample_indices = np.linspace(0, inline_values.size - 1, sample_limit, dtype=np.int64)
        inline_values = inline_values[sample_indices]
        crossline_values = crossline_values[sample_indices]
        x_values = x_values[sample_indices]
        y_values = y_values[sample_indices]

    design_matrix = np.column_stack((x_values, y_values, np.ones(x_values.size, dtype=np.float64)))
    try:
        inline_coef, *_ = np.linalg.lstsq(design_matrix, inline_values, rcond=None)
        crossline_coef, *_ = np.linalg.lstsq(design_matrix, crossline_values, rcond=None)
    except np.linalg.LinAlgError:
        return None

    inline_fit = design_matrix @ inline_coef
    crossline_fit = design_matrix @ crossline_coef
    transform = {
        "inline_coef": inline_coef.astype(np.float64),
        "crossline_coef": crossline_coef.astype(np.float64),
        "inline_rmse": float(np.sqrt(np.mean(np.square(inline_fit - inline_values)))),
        "crossline_rmse": float(np.sqrt(np.mean(np.square(crossline_fit - crossline_values)))),
    }
    if cache_path:
        try:
            _write_xy_to_grid_transform_cache(cache_path, transform)
        except Exception:
            pass
    return transform


def _dataset_grid_bounds(dataset_payload: dict) -> tuple[tuple[float, float], tuple[float, float]] | None:
    inline_min = _safe_float(_payload_get(dataset_payload, "inline_min", ""))
    inline_max = _safe_float(_payload_get(dataset_payload, "inline_max", ""))
    crossline_min = _safe_float(_payload_get(dataset_payload, "crossline_min", ""))
    crossline_max = _safe_float(_payload_get(dataset_payload, "crossline_max", ""))
    if None in (inline_min, inline_max, crossline_min, crossline_max):
        return None
    return (
        (min(float(inline_min), float(inline_max)), max(float(inline_min), float(inline_max))),
        (min(float(crossline_min), float(crossline_max)), max(float(crossline_min), float(crossline_max))),
    )


def _apply_xy_to_grid_transform(transform: dict | None, x_value: float, y_value: float) -> tuple[float, float] | None:
    if not isinstance(transform, dict):
        return None
    try:
        inline_coef = np.asarray(transform["inline_coef"], dtype=np.float64)
        crossline_coef = np.asarray(transform["crossline_coef"], dtype=np.float64)
    except Exception:
        return None
    if inline_coef.shape != (3,) or crossline_coef.shape != (3,):
        return None
    vector = np.asarray([float(x_value), float(y_value), 1.0], dtype=np.float64)
    return float(vector @ inline_coef), float(vector @ crossline_coef)


def _estimate_axis_spacing(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size < 2:
        return 1.0
    finite_values = np.unique(array[np.isfinite(array)])
    if finite_values.size < 2:
        return 1.0
    deltas = np.abs(np.diff(finite_values))
    deltas = deltas[deltas > 1.0e-6]
    if deltas.size == 0:
        return 1.0
    return float(np.median(deltas))


def _axis_edge_bounds(values: np.ndarray) -> tuple[float, float] | None:
    array = np.asarray(values, dtype=np.float64).ravel()
    finite_values = array[np.isfinite(array)]
    if finite_values.size == 0:
        return None
    if finite_values.size == 1:
        center = float(finite_values[0])
        return center - 0.5, center + 0.5

    fallback_step = float((finite_values[-1] - finite_values[0]) / max(finite_values.size - 1, 1))
    first_step = float(finite_values[1] - finite_values[0])
    last_step = float(finite_values[-1] - finite_values[-2])
    if abs(first_step) <= 1.0e-6:
        first_step = fallback_step if abs(fallback_step) > 1.0e-6 else 1.0
    if abs(last_step) <= 1.0e-6:
        last_step = fallback_step if abs(fallback_step) > 1.0e-6 else 1.0

    lower_edge = float(finite_values[0] - first_step * 0.5)
    upper_edge = float(finite_values[-1] + last_step * 0.5)
    if lower_edge <= upper_edge:
        return lower_edge, upper_edge
    return upper_edge, lower_edge


def _nearest_sorted_index(values: np.ndarray, target_value: float) -> int:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0 or not np.isfinite(target_value):
        return -1
    position = int(np.searchsorted(array, float(target_value)))
    if position <= 0:
        return 0
    if position >= int(array.size):
        return int(array.size - 1)
    previous_position = position - 1
    if abs(float(array[position]) - float(target_value)) < abs(float(array[previous_position]) - float(target_value)):
        return position
    return previous_position


def _resolve_seismic_index_dir(dataset_payload: dict) -> str:
    notes_payload = _parse_notes_json(str(_payload_get(dataset_payload, "notes", "") or ""))
    index_dir = str(
        _payload_get(dataset_payload, "index_dir", "")
        or notes_payload.get("index_dir")
        or ""
    ).strip()
    if index_dir:
        return index_dir
    dataset_dir = str(
        _payload_get(dataset_payload, "dataset_dir", "")
        or notes_payload.get("dataset_dir")
        or ""
    ).strip()
    if dataset_dir:
        return os.path.join(dataset_dir, "index")
    return ""


def _load_seismic_coverage_context(selected_seismic: dict | None) -> dict | None:
    if not isinstance(selected_seismic, dict) or not selected_seismic:
        return None

    inline_numbers = np.asarray([], dtype=np.float64)
    crossline_numbers = np.asarray([], dtype=np.float64)
    trace_mask = None
    index_dir = _resolve_seismic_index_dir(selected_seismic)
    if index_dir and os.path.isdir(index_dir):
        inline_path = os.path.join(index_dir, "inline_numbers.npy")
        crossline_path = os.path.join(index_dir, "crossline_numbers.npy")
        trace_mask_path = str(
            _payload_get(selected_seismic, "trace_mask_path", "")
            or _parse_notes_json(str(_payload_get(selected_seismic, "notes", "") or "")).get("trace_mask_path")
            or os.path.join(index_dir, "trace_mask.npy")
        ).strip()
        try:
            if os.path.isfile(inline_path):
                inline_numbers = np.asarray(np.load(inline_path), dtype=np.float64)
            if os.path.isfile(crossline_path):
                crossline_numbers = np.asarray(np.load(crossline_path), dtype=np.float64)
            if os.path.isfile(trace_mask_path):
                trace_mask = np.load(trace_mask_path, mmap_mode="r")
        except Exception:
            inline_numbers = np.asarray([], dtype=np.float64)
            crossline_numbers = np.asarray([], dtype=np.float64)
            trace_mask = None

    transform = _build_xy_to_grid_transform(selected_seismic)
    inline_bounds = _axis_edge_bounds(inline_numbers)
    crossline_bounds = _axis_edge_bounds(crossline_numbers)
    dataset_bounds = _dataset_grid_bounds(selected_seismic)
    if inline_bounds is None and dataset_bounds is not None:
        inline_bounds = dataset_bounds[0]
    if crossline_bounds is None and dataset_bounds is not None:
        crossline_bounds = dataset_bounds[1]

    return {
        "selected_seismic": dict(selected_seismic),
        "inline_numbers": inline_numbers,
        "crossline_numbers": crossline_numbers,
        "trace_mask": trace_mask,
        "transform": transform,
        "inline_spacing": _estimate_axis_spacing(inline_numbers),
        "crossline_spacing": _estimate_axis_spacing(crossline_numbers),
        "inline_bounds": inline_bounds,
        "crossline_bounds": crossline_bounds,
        "inline_rmse": float((transform or {}).get("inline_rmse", 0.0)),
        "crossline_rmse": float((transform or {}).get("crossline_rmse", 0.0)),
    }


def _point_in_seismic_coverage(point: dict, coverage_context: dict | None) -> bool:
    if not isinstance(coverage_context, dict):
        return True

    inline_value = _safe_float(point.get("inline"))
    crossline_value = _safe_float(point.get("crossline"))
    if inline_value is None or crossline_value is None:
        x_value = _safe_float(point.get("x"))
        y_value = _safe_float(point.get("y"))
        if x_value is None or y_value is None:
            return False
        mapped_point = _apply_xy_to_grid_transform(coverage_context.get("transform"), float(x_value), float(y_value))
        if mapped_point is None:
            return False
        inline_value, crossline_value = mapped_point

    inline_bounds = coverage_context.get("inline_bounds")
    crossline_bounds = coverage_context.get("crossline_bounds")
    inline_spacing = max(abs(float(coverage_context.get("inline_spacing", 1.0) or 1.0)), 1.0)
    crossline_spacing = max(abs(float(coverage_context.get("crossline_spacing", 1.0) or 1.0)), 1.0)
    inline_margin = max(inline_spacing * 0.5, abs(float(coverage_context.get("inline_rmse", 0.0) or 0.0)) * 3.0)
    crossline_margin = max(crossline_spacing * 0.5, abs(float(coverage_context.get("crossline_rmse", 0.0) or 0.0)) * 3.0)

    if isinstance(inline_bounds, tuple):
        if float(inline_value) < float(inline_bounds[0]) - inline_margin or float(inline_value) > float(inline_bounds[1]) + inline_margin:
            return False
    if isinstance(crossline_bounds, tuple):
        if float(crossline_value) < float(crossline_bounds[0]) - crossline_margin or float(crossline_value) > float(crossline_bounds[1]) + crossline_margin:
            return False

    inline_numbers = np.asarray(coverage_context.get("inline_numbers", []), dtype=np.float64)
    crossline_numbers = np.asarray(coverage_context.get("crossline_numbers", []), dtype=np.float64)
    trace_mask = coverage_context.get("trace_mask")
    if inline_numbers.size == 0 or crossline_numbers.size == 0 or trace_mask is None:
        return True

    inline_index = _nearest_sorted_index(inline_numbers, float(inline_value))
    crossline_index = _nearest_sorted_index(crossline_numbers, float(crossline_value))
    if inline_index < 0 or crossline_index < 0:
        return False

    nearest_inline = float(inline_numbers[inline_index])
    nearest_crossline = float(crossline_numbers[crossline_index])
    if abs(nearest_inline - float(inline_value)) > inline_margin:
        return False
    if abs(nearest_crossline - float(crossline_value)) > crossline_margin:
        return False

    inline_start = max(0, inline_index - 1)
    inline_end = min(int(inline_numbers.size), inline_index + 2)
    crossline_start = max(0, crossline_index - 1)
    crossline_end = min(int(crossline_numbers.size), crossline_index + 2)
    try:
        local_mask = np.asarray(trace_mask[inline_start:inline_end, crossline_start:crossline_end], dtype=np.uint8) > 0
    except Exception:
        try:
            return bool(trace_mask[inline_index, crossline_index])
        except Exception:
            return True
    return bool(np.any(local_mask))


def _norm_header(value: str) -> str:
    return "".join(char.lower() for char in str(value).strip() if char.isalnum())


def _guess_field(header_value: str) -> str | None:
    normalized = _norm_header(header_value)
    if not normalized:
        return None
    for field_key, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            if normalized == _norm_header(alias):
                return field_key
    return None


def _field_label(field_key: str) -> str:
    for option_key, option_label in FIELD_OPTIONS:
        if option_key == field_key:
            return option_label
    return field_key


def _menu_field_label(field_key: str) -> str:
    label = _field_label(field_key)
    if field_key in REQUIRED_FIELDS:
        return f"{label}{REQUIRED_FIELD_MARKER}"
    return label


def _raise_if_cancelled(cancel_callback=None) -> None:
    if cancel_callback and cancel_callback():
        raise SeismicHorizonImportCancelledError("Seismic horizon import cancelled.")


def _parse_text(file_path: str, mode: str, other: str = "", *, cancel_callback=None, progress_callback=None) -> list[list[str]]:
    rows: list[list[str]] = []
    max_columns = 0
    total_size = max(1, int(os.path.getsize(file_path) or 1))
    last_progress = -1
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as source_file:
        for line_number, raw_line in enumerate(source_file, start=1):
            _raise_if_cancelled(cancel_callback)
            row = [value.strip() for value in _split_line(raw_line.rstrip("\n\r"), mode, other)]
            rows.append(row)
            max_columns = max(max_columns, len(row))
            if progress_callback and (line_number == 1 or line_number % 2000 == 0):
                try:
                    current_size = int(source_file.tell())
                except (OSError, ValueError):
                    current_size = 0
                progress = int(max(0, min(100, (current_size / total_size) * 100.0)))
                if progress != last_progress:
                    progress_callback(progress, f"正在解析文件，已读取 {line_number} 行...")
                    last_progress = progress
    if progress_callback:
        progress_callback(100, f"解析完成，共 {len(rows)} 行。")
    return [list(row) + [""] * max(0, max_columns - len(row)) for row in rows]


def _detect_format(file_path: str, *, cancel_callback=None) -> dict:
    preview_lines: list[str] = []
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as source_file:
        for line in source_file:
            _raise_if_cancelled(cancel_callback)
            if line.strip():
                preview_lines.append(line.rstrip("\n\r"))
            if len(preview_lines) >= 20:
                break
    if not preview_lines:
        return {"delimiter_mode": "space", "other_delimiter": "", "start_row": 2, "column_mapping": {}}

    best_mode = "space"
    best_score: tuple[float, float, float, float] | None = None
    for priority, mode in enumerate(("tab", "comma", "semicolon", "space")):
        counts = [len(_split_line(line, mode, "")) for line in preview_lines]
        multi = [count for count in counts if count > 1]
        score = (
            float(len(multi)),
            float(np.median(np.asarray(multi, dtype=np.float64))) if multi else -1.0,
            float(-np.std(np.asarray(multi, dtype=np.float64))) if len(multi) > 1 else 0.0,
            float(-priority if mode != "space" else -10.0),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_mode = mode

    mapping: dict[int, str] = {}
    used: set[str] = set()
    first_row = [_value.strip() for _value in _split_line(preview_lines[0], best_mode, "")]
    for column_index, header_value in enumerate(first_row):
        guessed_field = _guess_field(header_value)
        if guessed_field and guessed_field not in used and guessed_field != "ignore":
            mapping[column_index] = guessed_field
            used.add(guessed_field)

    return {"delimiter_mode": best_mode, "other_delimiter": "", "start_row": 2 if len(preview_lines) >= 2 else 1, "column_mapping": mapping}


def _normalize_column_mapping(parsed_rows: list[list[str]], start_row: int, column_mapping: dict[int, str] | None) -> dict[int, str]:
    column_count = max((len(row) for row in parsed_rows), default=0)
    header_row = max(0, int(start_row) - 2)
    normalized_mapping: dict[int, str] = {}
    used_fields: set[str] = set()
    for column_index, field_key in sorted((column_mapping or {}).items()):
        column_index = int(column_index)
        field_key = str(field_key)
        if column_index < 0 or column_index >= column_count or field_key == "ignore" or field_key in used_fields:
            continue
        normalized_mapping[column_index] = field_key
        used_fields.add(field_key)
    for column_index in range(column_count):
        if column_index in normalized_mapping:
            continue
        header_value = parsed_rows[header_row][column_index] if header_row < len(parsed_rows) else ""
        guessed_field = _guess_field(header_value)
        if guessed_field and guessed_field not in used_fields and guessed_field != "ignore":
            normalized_mapping[column_index] = guessed_field
            used_fields.add(guessed_field)
    return normalized_mapping


def _build_horizon_metadata(
    parsed_rows: list[list[str]],
    *,
    start_row: int,
    column_mapping: dict[int, str],
    domain: str,
    time_unit: str,
    selected_seismic: dict | None,
    include_points_json: bool,
    cancel_callback=None,
    progress_callback=None,
) -> dict:
    if not parsed_rows:
        raise ValueError("当前文件没有可导入的数据。")

    inverse_mapping = {field_key: column_index for column_index, field_key in column_mapping.items()}
    missing = [field_key for field_key in REQUIRED_FIELDS if field_key not in inverse_mapping]
    if missing:
        labels = ", ".join(_field_label(field_key) for field_key in missing)
        raise ValueError(f"缺少必填字段映射：{labels}")

    coverage_context = _load_seismic_coverage_context(selected_seismic)
    using_coverage_filter = isinstance(selected_seismic, dict) and bool(selected_seismic)
    has_inline_mapping = "inline" in inverse_mapping
    has_crossline_mapping = "crossline" in inverse_mapping
    if using_coverage_filter and not (has_inline_mapping and has_crossline_mapping):
        if not isinstance((coverage_context or {}).get("transform"), dict):
            raise ValueError("所选测网缺少可用的 XY 到测网坐标变换，无法按测网覆盖范围筛选当前层位数据。")

    points: list[dict] = []
    x_values: list[float] = []
    y_values: list[float] = []
    z_values: list[float] = []
    inline_values: list[float] = []
    crossline_values: list[float] = []
    skipped_empty_count = 0
    skipped_outside_coverage_count = 0
    total_data_rows = 0
    start_index = max(0, int(start_row) - 1)
    row_total = max(1, len(parsed_rows) - start_index)
    is_time_domain = str(domain).lower() != "depth"
    use_seconds = is_time_domain and str(time_unit).lower() == "s"

    for offset, row_values in enumerate(parsed_rows[start_index:], start=1):
        _raise_if_cancelled(cancel_callback)
        total_data_rows += 1
        row_number = start_index + offset

        x_text = str(row_values[inverse_mapping["x"]]).strip() if inverse_mapping["x"] < len(row_values) else ""
        y_text = str(row_values[inverse_mapping["y"]]).strip() if inverse_mapping["y"] < len(row_values) else ""
        z_text = str(row_values[inverse_mapping["z"]]).strip() if inverse_mapping["z"] < len(row_values) else ""
        if not any((x_text, y_text, z_text)):
            skipped_empty_count += 1
            continue

        x_value = _safe_float(x_text)
        y_value = _safe_float(y_text)
        z_value = _safe_float(z_text)
        if x_value is None:
            raise ValueError(f"第 {row_number} 行横坐标无效。")
        if y_value is None:
            raise ValueError(f"第 {row_number} 行纵坐标无效。")
        if z_value is None:
            raise ValueError(f"第 {row_number} 行时间/深度无效。")
        if use_seconds:
            z_value *= 1000.0

        point = {"x": float(x_value), "y": float(y_value), "z": float(z_value)}
        inline_value = None
        crossline_value = None

        inline_column = inverse_mapping.get("inline")
        if inline_column is not None and inline_column < len(row_values):
            inline_value = _safe_float(row_values[inline_column])
            if inline_value is not None:
                point["inline"] = float(inline_value)

        crossline_column = inverse_mapping.get("crossline")
        if crossline_column is not None and crossline_column < len(row_values):
            crossline_value = _safe_float(row_values[crossline_column])
            if crossline_value is not None:
                point["crossline"] = float(crossline_value)
        if using_coverage_filter and not _point_in_seismic_coverage(point, coverage_context):
            skipped_outside_coverage_count += 1
            continue

        x_values.append(float(x_value))
        y_values.append(float(y_value))
        z_values.append(float(z_value))
        if inline_value is not None:
            inline_values.append(float(inline_value))
        if crossline_value is not None:
            crossline_values.append(float(crossline_value))

        if include_points_json:
            points.append(point)

        if progress_callback and (offset == 1 or offset % 5000 == 0):
            progress = int(max(0, min(100, (offset / row_total) * 100.0)))
            progress_callback(progress, f"正在统计导入数据，已处理 {offset} / {row_total} 行...")

    if using_coverage_filter and not x_values:
        raise ValueError("没有解析出工区测网覆盖范围内的地震层位点。")
    if not x_values:
        raise ValueError("没有解析出可导入的地震层位点。")

    primary_values = inline_values or x_values
    secondary_values = crossline_values or y_values
    grid_nx = max(1, len({round(value, 6) for value in primary_values}))
    grid_ny = max(1, len({round(value, 6) for value in secondary_values}))
    mapped_fields = {str(column): field for column, field in column_mapping.items()}

    metadata = {
        "point_count": int(len(x_values)),
        "raw_row_count": int(total_data_rows),
        "skipped_empty_row_count": int(skipped_empty_count),
        "skipped_outside_coverage_count": int(skipped_outside_coverage_count),
        "x_min": float(min(x_values)),
        "x_max": float(max(x_values)),
        "y_min": float(min(y_values)),
        "y_max": float(max(y_values)),
        "z_min": float(min(z_values)),
        "z_max": float(max(z_values)),
        "grid_nx": int(grid_nx),
        "grid_ny": int(grid_ny),
        "notes": _merge_import_notes(
            "",
            import_type="seismic_horizon",
            start_row=int(start_row),
            mapped_fields=mapped_fields,
            domain="time" if is_time_domain else "depth",
            time_unit="s" if use_seconds else "ms",
            seismic_dataset_id=int(selected_seismic.get("id")) if selected_seismic and selected_seismic.get("id") is not None else None,
            seismic_dataset_name=str(selected_seismic.get("name") or "") if selected_seismic else "",
            filtered_by_seismic_coverage=bool(using_coverage_filter),
            skipped_outside_coverage_count=int(skipped_outside_coverage_count),
            point_count=int(len(x_values)),
        ),
    }
    if include_points_json:
        metadata["points_json"] = json.dumps(points, ensure_ascii=False)
    if progress_callback:
        progress_callback(100, "地震层位统计完成。")
    return metadata


def prepare_seismic_horizon_preview(
    *,
    file_path: str,
    delimiter_mode: str = "space",
    other_delimiter: str = "",
    start_row: int = 2,
    column_mapping: dict[int, str] | None = None,
    domain: str = "time",
    time_unit: str = "ms",
    selected_seismic: dict | None = None,
    auto_detect: bool = False,
    parsed_rows: list[list[str]] | None = None,
    cancel_callback=None,
    progress_callback=None,
) -> dict:
    settings = {
        "delimiter_mode": str(delimiter_mode or "space"),
        "other_delimiter": str(other_delimiter or ""),
        "start_row": max(1, int(start_row or 2)),
        "column_mapping": {int(column_index): str(field_key) for column_index, field_key in (column_mapping or {}).items()},
    }
    if auto_detect:
        settings.update(_detect_format(file_path, cancel_callback=cancel_callback))

    if parsed_rows is None:
        if progress_callback:
            progress_callback(1, "正在读取地震层位文件...")
        parsed_rows = _parse_text(
            file_path,
            settings["delimiter_mode"],
            settings["other_delimiter"],
            cancel_callback=cancel_callback,
            progress_callback=lambda value, message: progress_callback(int(value * 0.75), message) if progress_callback else None,
        )

    normalized_mapping = _normalize_column_mapping(parsed_rows, settings["start_row"], settings["column_mapping"])
    metadata: dict | None = None
    if REQUIRED_FIELDS.issubset(set(normalized_mapping.values())):
        metadata = _build_horizon_metadata(
            parsed_rows,
            start_row=settings["start_row"],
            column_mapping=normalized_mapping,
            domain=domain,
            time_unit=time_unit,
            selected_seismic=selected_seismic,
            include_points_json=False,
            cancel_callback=cancel_callback,
            progress_callback=lambda value, message: progress_callback(75 + int(value * 0.25), message) if progress_callback else None,
        )
        metadata["notes"] = _merge_import_notes(
            metadata.get("notes", ""),
            delimiter_mode=settings["delimiter_mode"],
            other_delimiter=settings["other_delimiter"],
        )

    return {
        "parsed_rows": parsed_rows,
        "delimiter_mode": settings["delimiter_mode"],
        "other_delimiter": settings["other_delimiter"],
        "start_row": settings["start_row"],
        "column_mapping": normalized_mapping,
        "metadata": metadata,
    }


def build_seismic_horizon_import_payload_from_file(
    *,
    file_path: str,
    name: str,
    mode: str,
    delimiter_mode: str,
    other_delimiter: str,
    start_row: int,
    column_mapping: dict[int, str],
    domain: str,
    time_unit: str,
    selected_seismic: dict | None = None,
    cancel_callback=None,
    progress_callback=None,
) -> dict:
    parsed_rows = _parse_text(
        file_path,
        delimiter_mode,
        other_delimiter,
        cancel_callback=cancel_callback,
        progress_callback=lambda value, message: progress_callback(int(value * 0.45), message) if progress_callback else None,
    )
    normalized_mapping = _normalize_column_mapping(parsed_rows, start_row, column_mapping)
    metadata = _build_horizon_metadata(
        parsed_rows,
        start_row=start_row,
        column_mapping=normalized_mapping,
        domain=domain,
        time_unit=time_unit,
        selected_seismic=selected_seismic,
        include_points_json=True,
        cancel_callback=cancel_callback,
        progress_callback=lambda value, message: progress_callback(45 + int(value * 0.45), message) if progress_callback else None,
    )
    metadata["notes"] = _merge_import_notes(
        metadata.get("notes", ""),
        delimiter_mode=delimiter_mode,
        other_delimiter=other_delimiter,
    )
    if progress_callback:
        progress_callback(95, "地震层位数据解析完成。")
    return {
        "name": str(name).strip() or os.path.splitext(os.path.basename(file_path))[0],
        "file_path": file_path,
        "mode": str(mode or "append"),
        **metadata,
    }


class SeismicHorizonPreviewWorker(QObject):
    progressChanged = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(
        self,
        *,
        file_path: str,
        delimiter_mode: str,
        other_delimiter: str,
        start_row: int,
        column_mapping: dict[int, str] | None,
        domain: str,
        time_unit: str,
        selected_seismic: dict | None,
        auto_detect: bool = False,
        parsed_rows: list[list[str]] | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.file_path = file_path
        self.delimiter_mode = delimiter_mode
        self.other_delimiter = other_delimiter
        self.start_row = int(start_row)
        self.column_mapping = dict(column_mapping or {})
        self.domain = domain
        self.time_unit = time_unit
        self.selected_seismic = dict(selected_seismic) if isinstance(selected_seismic, dict) else None
        self.auto_detect = bool(auto_detect)
        self.parsed_rows = parsed_rows
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def _is_cancel_requested(self) -> bool:
        current_thread = QThread.currentThread()
        return self._cancel_requested or (current_thread is not None and current_thread.isInterruptionRequested())

    def _emit_progress(self, value: int, message: str) -> None:
        _raise_if_cancelled(self._is_cancel_requested)
        self.progressChanged.emit(int(max(0, min(100, value))), str(message))

    @pyqtSlot()
    def run(self) -> None:
        try:
            result = prepare_seismic_horizon_preview(
                file_path=self.file_path,
                delimiter_mode=self.delimiter_mode,
                other_delimiter=self.other_delimiter,
                start_row=self.start_row,
                column_mapping=self.column_mapping,
                domain=self.domain,
                time_unit=self.time_unit,
                selected_seismic=self.selected_seismic,
                auto_detect=self.auto_detect,
                parsed_rows=self.parsed_rows,
                cancel_callback=self._is_cancel_requested,
                progress_callback=self._emit_progress,
            )
            if self._is_cancel_requested():
                self.cancelled.emit()
                return
            self.finished.emit(result)
        except SeismicHorizonImportCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            if self._is_cancel_requested():
                self.cancelled.emit()
                return
            self.failed.emit(str(exc).strip() or repr(exc))


class SeismicHorizonImportDialog(QDialog):
    def __init__(
        self,
        file_path: str,
        default_name: str,
        seismic_options: list[dict] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.file_path = file_path
        self.seismic_options = list(seismic_options or [])
        self.preview_limit = 200
        self.parsed_rows: list[list[str]] = []
        self.preview_metadata: dict = {}
        self.column_mapping: dict[int, str] = {}
        self._preview_thread: QThread | None = None
        self._preview_worker: SeismicHorizonPreviewWorker | None = None
        self._controls_syncing = False
        self._closing_while_loading = False
        self._preview_ready = False

        self.setWindowTitle("数据导入")
        self.resize(1160, 760)

        root_layout = QVBoxLayout(self)

        settings_box = QGroupBox("设置")
        settings_layout = QGridLayout(settings_box)
        settings_layout.addWidget(QLabel("名称"), 0, 0)
        self.name_edit = QLineEdit(default_name)
        settings_layout.addWidget(self.name_edit, 0, 1)
        settings_layout.addWidget(QLabel("源文件"), 0, 2)
        self.file_label = QLabel(os.path.basename(file_path))
        self.file_label.setToolTip(file_path)
        settings_layout.addWidget(self.file_label, 0, 3)
        settings_layout.addWidget(QLabel("起始行"), 0, 4)
        self.start_row_spin = QSpinBox()
        self.start_row_spin.setRange(1, 100000)
        self.start_row_spin.setValue(2)
        settings_layout.addWidget(self.start_row_spin, 0, 5)
        root_layout.addWidget(settings_box)

        center_layout = QHBoxLayout()
        self.preview_table = QTableWidget()
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.cellClicked.connect(self._on_preview_cell_clicked)
        self.preview_table.horizontalHeader().setSectionsClickable(True)
        self.preview_table.horizontalHeader().sectionClicked.connect(self._on_preview_header_clicked)
        self.preview_table.horizontalHeader().setStretchLastSection(True)
        center_layout.addWidget(self.preview_table, 3)

        side_box = QGroupBox("导入说明")
        side_layout = QVBoxLayout(side_box)
        self.mapping_status = QTextEdit()
        self.mapping_status.setReadOnly(True)
        side_layout.addWidget(self.mapping_status, 1)
        center_layout.addWidget(side_box, 2)
        root_layout.addLayout(center_layout, 1)

        options_box = QGroupBox("导入控制")
        options_layout = QGridLayout(options_box)
        options_layout.addWidget(QLabel("分隔符"), 0, 0)
        self.tab_radio = QRadioButton("Tab")
        self.space_radio = QRadioButton("空格")
        self.comma_radio = QRadioButton("逗号")
        self.semicolon_radio = QRadioButton("分号")
        self.other_radio = QRadioButton("其他")
        self.other_delimiter_edit = QLineEdit()
        self.other_delimiter_edit.setMaximumWidth(90)
        self.space_radio.setChecked(True)
        options_layout.addWidget(self.tab_radio, 0, 1)
        options_layout.addWidget(self.space_radio, 0, 2)
        options_layout.addWidget(self.comma_radio, 0, 3)
        options_layout.addWidget(self.semicolon_radio, 0, 4)
        options_layout.addWidget(self.other_radio, 0, 5)
        options_layout.addWidget(self.other_delimiter_edit, 0, 6)

        self.template_edit_checkbox = QCheckBox("模板编辑")
        self.template_edit_checkbox.setChecked(False)
        options_layout.addWidget(self.template_edit_checkbox, 1, 0)

        self.overwrite_radio = QRadioButton("覆盖")
        self.new_radio = QRadioButton("新增")
        self.new_radio.setChecked(True)
        self.new_radio.setText("追加")
        options_layout.addWidget(self.overwrite_radio, 1, 1)
        options_layout.addWidget(self.new_radio, 1, 2)

        self.time_radio = QRadioButton("时间域")
        self.depth_radio = QRadioButton("深度域")
        self.time_radio.setChecked(True)
        self.seconds_checkbox = QCheckBox("秒")
        options_layout.addWidget(self.time_radio, 1, 3)
        options_layout.addWidget(self.depth_radio, 1, 4)
        options_layout.addWidget(self.seconds_checkbox, 1, 5)

        options_layout.addWidget(QLabel("测网"), 1, 6)
        self.seismic_combo = QComboBox()
        self.seismic_combo.addItem("不关联", None)
        for dataset in self.seismic_options:
            self.seismic_combo.addItem(str(dataset.get("name") or "未命名地震体"), dataset)
        options_layout.addWidget(self.seismic_combo, 1, 7)

        self.import_button = QPushButton("导入")
        self.cancel_button = QPushButton("取消")
        options_layout.addWidget(self.import_button, 1, 8)
        options_layout.addWidget(self.cancel_button, 1, 9)
        root_layout.addWidget(options_box)

        for button in (self.tab_radio, self.space_radio, self.comma_radio, self.semicolon_radio, self.other_radio):
            button.toggled.connect(self._handle_file_setting_changed)
            button.toggled.connect(self._update_other_delimiter_state)
        self.other_delimiter_edit.textChanged.connect(self._handle_file_setting_changed)
        self.start_row_spin.valueChanged.connect(self._handle_preview_setting_changed)
        self.time_radio.toggled.connect(self._update_seconds_state)
        self.depth_radio.toggled.connect(self._update_seconds_state)
        self.seconds_checkbox.toggled.connect(self._handle_preview_setting_changed)
        self.seismic_combo.currentIndexChanged.connect(lambda _index: self._handle_preview_setting_changed())
        self.name_edit.textChanged.connect(lambda _text: self._update_status())
        self.import_button.clicked.connect(self._accept_import)
        self.cancel_button.clicked.connect(self.reject)

        self._update_other_delimiter_state()
        self._update_seconds_state()
        self._set_loading_state(True, "正在后台解析地震层位文件...")
        self._update_status("正在后台解析地震层位文件，请稍候...")
        QTimer.singleShot(0, self._start_initial_preview_loading)

    def reject(self) -> None:
        if self._preview_thread is not None:
            self.close()
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._preview_thread is not None:
            self._closing_while_loading = True
            self._set_loading_state(True, "正在停止后台解析...")
            self._update_status("正在停止后台解析，请稍候...")
            if not self._cancel_preview_loading():
                self._closing_while_loading = False
                QMessageBox.warning(self, "关闭失败", "后台解析线程未能及时停止，请稍后重试。")
                event.ignore()
                return
        super().closeEvent(event)

    def _current_mode(self) -> str:
        if self.tab_radio.isChecked():
            return "tab"
        if self.comma_radio.isChecked():
            return "comma"
        if self.semicolon_radio.isChecked():
            return "semicolon"
        if self.other_radio.isChecked():
            return "other"
        return "space"

    def _selected_seismic_payload(self) -> dict | None:
        current_data = self.seismic_combo.currentData()
        return dict(current_data) if isinstance(current_data, dict) else None

    def _update_other_delimiter_state(self) -> None:
        self.other_delimiter_edit.setEnabled(self.other_radio.isChecked() and self._preview_thread is None)

    def _update_seconds_state(self) -> None:
        self.seconds_checkbox.setEnabled(self.time_radio.isChecked() and self._preview_thread is None)
        if not self.time_radio.isChecked():
            self.seconds_checkbox.setChecked(False)
        self._handle_preview_setting_changed()

    def _set_loading_state(self, loading: bool, message: str = "") -> None:
        for widget in (
            self.tab_radio,
            self.space_radio,
            self.comma_radio,
            self.semicolon_radio,
            self.other_radio,
            self.start_row_spin,
            self.time_radio,
            self.depth_radio,
            self.seismic_combo,
            self.preview_table,
            self.template_edit_checkbox,
            self.overwrite_radio,
            self.new_radio,
        ):
            widget.setEnabled(not loading)
        self.other_delimiter_edit.setEnabled(not loading and self.other_radio.isChecked())
        self.seconds_checkbox.setEnabled(not loading and self.time_radio.isChecked())
        self.import_button.setEnabled(not loading and self._preview_ready)
        self.cancel_button.setEnabled(True)
        if message:
            self.mapping_status.setPlainText(message)

    def _start_initial_preview_loading(self) -> None:
        self._start_preview_loading(load_from_file=True, auto_detect=True)

    def _start_preview_loading(self, *, load_from_file: bool, auto_detect: bool = False) -> None:
        if self._preview_thread is not None:
            return
        if self.other_radio.isChecked() and not self.other_delimiter_edit.text().strip():
            self.parsed_rows = []
            self.preview_metadata = {}
            self._preview_ready = False
            self._render_preview()
            self._update_status("自定义分隔符不能为空。")
            return

        self._preview_ready = False
        self._set_loading_state(True, "正在后台解析地震层位文件...")
        self._preview_worker = SeismicHorizonPreviewWorker(
            file_path=self.file_path,
            delimiter_mode=self._current_mode(),
            other_delimiter=self.other_delimiter_edit.text(),
            start_row=int(self.start_row_spin.value()),
            column_mapping=self.column_mapping,
            domain="time" if self.time_radio.isChecked() else "depth",
            time_unit="s" if self.time_radio.isChecked() and self.seconds_checkbox.isChecked() else "ms",
            selected_seismic=self._selected_seismic_payload(),
            auto_detect=auto_detect,
            parsed_rows=None if load_from_file else self.parsed_rows,
        )
        self._preview_thread = QThread(self)
        self._preview_worker.moveToThread(self._preview_thread)
        self._preview_thread.started.connect(self._preview_worker.run)
        self._preview_worker.progressChanged.connect(self._on_preview_progress)
        self._preview_worker.finished.connect(self._on_preview_finished)
        self._preview_worker.failed.connect(self._on_preview_failed)
        self._preview_worker.cancelled.connect(self._on_preview_cancelled)
        self._preview_worker.finished.connect(self._preview_thread.quit)
        self._preview_worker.failed.connect(self._preview_thread.quit)
        self._preview_worker.cancelled.connect(self._preview_thread.quit)
        self._preview_worker.finished.connect(self._preview_worker.deleteLater)
        self._preview_worker.failed.connect(self._preview_worker.deleteLater)
        self._preview_worker.cancelled.connect(self._preview_worker.deleteLater)
        self._preview_thread.finished.connect(self._preview_thread.deleteLater)
        self._preview_thread.finished.connect(self._cleanup_preview_thread)
        self._preview_thread.start()

    def _cleanup_preview_thread(self) -> None:
        self._preview_worker = None
        self._preview_thread = None

    def _cancel_preview_loading(self) -> bool:
        thread = self._preview_thread
        worker = self._preview_worker
        if thread is None:
            return True
        if worker is not None:
            worker.request_cancel()
        thread.requestInterruption()
        thread.quit()
        if not thread.isRunning() or thread.wait(1500):
            self._cleanup_preview_thread()
            return True
        thread.terminate()
        if thread.wait(1000):
            self._cleanup_preview_thread()
            return True
        return False

    def _on_preview_progress(self, _value: int, message: str) -> None:
        self._update_status(message)

    def _on_preview_finished(self, result: object) -> None:
        preview_result = dict(result or {})
        self._preview_ready = True
        self.parsed_rows = preview_result.get("parsed_rows", []) or []
        self.preview_metadata = dict(preview_result.get("metadata") or {})

        self._controls_syncing = True
        try:
            self.column_mapping = {int(column_index): str(field_key) for column_index, field_key in (preview_result.get("column_mapping") or {}).items()}
            delimiter_mode = str(preview_result.get("delimiter_mode", self._current_mode()) or self._current_mode())
            button_map = {
                "tab": self.tab_radio,
                "space": self.space_radio,
                "comma": self.comma_radio,
                "semicolon": self.semicolon_radio,
                "other": self.other_radio,
            }
            button_map.get(delimiter_mode, self.space_radio).setChecked(True)
            self.other_delimiter_edit.setText(str(preview_result.get("other_delimiter", "")))
            self.start_row_spin.setValue(int(preview_result.get("start_row", self.start_row_spin.value()) or self.start_row_spin.value()))
        finally:
            self._controls_syncing = False

        self._render_preview()
        self._set_loading_state(False)
        self._update_other_delimiter_state()
        self._update_status()

    def _on_preview_failed(self, message: str) -> None:
        self._preview_ready = False
        self.parsed_rows = []
        self.preview_metadata = {}
        self.column_mapping = {}
        self.preview_table.setRowCount(0)
        self.preview_table.setColumnCount(0)
        self._set_loading_state(False)
        self._update_other_delimiter_state()
        self._update_status(f"无法读取文件：\n{message}")

    def _on_preview_cancelled(self) -> None:
        if self._closing_while_loading:
            return
        self._preview_ready = False
        self._set_loading_state(False)
        self._update_other_delimiter_state()
        self._update_status("已取消后台解析。")

    def _handle_file_setting_changed(self) -> None:
        if self._controls_syncing or self._preview_thread is not None:
            return
        self._start_preview_loading(load_from_file=True, auto_detect=False)

    def _handle_preview_setting_changed(self) -> None:
        if self._controls_syncing or self._preview_thread is not None:
            self._update_status()
            return
        if not self.parsed_rows:
            self._update_status()
            return
        self._render_preview()
        self._start_preview_loading(load_from_file=False, auto_detect=False)

    def _render_preview(self) -> None:
        row_count = min(len(self.parsed_rows), self.preview_limit)
        column_count = max((len(row) for row in self.parsed_rows[:row_count]), default=0)
        header_row = max(0, int(self.start_row_spin.value()) - 2)

        self.preview_table.clear()
        self.preview_table.setRowCount(row_count)
        self.preview_table.setColumnCount(column_count)
        self.preview_table.setHorizontalHeaderLabels([str(index + 1) for index in range(column_count)])
        self.preview_table.setVerticalHeaderLabels([str(index + 1) for index in range(row_count)])

        for row_index in range(row_count):
            row_values = self.parsed_rows[row_index]
            for column_index in range(column_count):
                value = row_values[column_index] if column_index < len(row_values) else ""
                item = QTableWidgetItem(value)
                if row_index == header_row and self.column_mapping.get(column_index):
                    item.setBackground(QColor("#d9ecff"))
                    item.setForeground(QColor("#0b5394"))
                self.preview_table.setItem(row_index, column_index, item)

        for column_index in range(column_count):
            header_item = self.preview_table.horizontalHeaderItem(column_index)
            if header_item is None:
                continue
            mapped = self.column_mapping.get(column_index)
            header_item.setText(f"{column_index + 1}:{_field_label(mapped)}" if mapped else str(column_index + 1))

        self.preview_table.resizeColumnsToContents()

    def _update_status(self, message: str = "") -> None:
        if message:
            self.mapping_status.setPlainText(message)
            return

        lines = [
            f"名称：{self.name_edit.text().strip() or os.path.splitext(os.path.basename(self.file_path))[0]}",
            f"文件路径：{self.file_path}",
            f"分隔方式：{self._current_mode()}",
            f"数据起始行：{self.start_row_spin.value()}",
            f"测网：{self.seismic_combo.currentText()}",
            f"域：{'时间域' if self.time_radio.isChecked() else '深度域'}",
        ]
        if self.time_radio.isChecked():
            lines.append(f"时间单位：{'秒' if self.seconds_checkbox.isChecked() else '毫秒'}")
        lines.extend(["", "当前字段映射："])

        inverse_mapping: dict[str, int] = {}
        for column_index, field_key in sorted(self.column_mapping.items()):
            inverse_mapping[field_key] = column_index
            lines.append(f"- 第 {column_index + 1} 列 -> {_field_label(field_key)}")

        missing = [_field_label(field_key) for field_key in REQUIRED_FIELDS if field_key not in inverse_mapping]
        lines.append("")
        if missing:
            lines.append("缺少必填字段：")
            lines.extend(f"- {label}" for label in missing)
        elif self._preview_thread is not None:
            lines.append("正在后台统计导入信息...")
        elif self.preview_metadata:
            lines.extend(
                [
                    "必填字段已完整映射，可以导入。",
                    "",
                    "导入统计：",
                    f"- 原始数据行：{int(self.preview_metadata.get('raw_row_count', 0))}",
                    f"- 有效点数：{int(self.preview_metadata.get('point_count', 0))}",
                    f"- 空白行：{int(self.preview_metadata.get('skipped_empty_row_count', 0))}",
                    f"- 网格规模：{int(self.preview_metadata.get('grid_nx', 0))} x {int(self.preview_metadata.get('grid_ny', 0))}",
                    f"- 时间/深度范围：{float(self.preview_metadata.get('z_min', 0.0)):.3f} - {float(self.preview_metadata.get('z_max', 0.0)):.3f}",
                ]
            )
        elif self.parsed_rows:
            lines.append("必填字段已完整映射，正在准备统计信息...")
        else:
            lines.append("正在后台读取文件，请稍候...")

        self.mapping_status.setPlainText("\n".join(lines))

    def _show_mapping_menu(self, column: int, popup_point) -> None:
        if self._preview_thread is not None:
            return
        menu = QMenu(self)
        clear_action = menu.addAction("清除映射")
        menu.addSeparator()
        action_map = {menu.addAction(_menu_field_label(field_key)): field_key for field_key, _ in FIELD_OPTIONS}
        selected_action = menu.exec(popup_point)
        if selected_action is None:
            return
        if selected_action is clear_action:
            self.column_mapping.pop(column, None)
        else:
            selected_field = action_map.get(selected_action)
            if selected_field == "ignore":
                self.column_mapping.pop(column, None)
            elif selected_field:
                for duplicate_column in [index for index, field_key in self.column_mapping.items() if field_key == selected_field and index != column]:
                    self.column_mapping.pop(duplicate_column, None)
                self.column_mapping[column] = selected_field
        self._render_preview()
        self._handle_preview_setting_changed()

    def _on_preview_cell_clicked(self, row: int, column: int) -> None:
        if row != max(0, int(self.start_row_spin.value()) - 2):
            return
        item = self.preview_table.item(row, column)
        if item is None:
            return
        popup_point = self.preview_table.viewport().mapToGlobal(self.preview_table.visualItemRect(item).bottomLeft())
        self._show_mapping_menu(column, popup_point)

    def _on_preview_header_clicked(self, column: int) -> None:
        header = self.preview_table.horizontalHeader()
        popup_point = header.viewport().mapToGlobal(QPoint(header.sectionViewportPosition(column), header.height()))
        self._show_mapping_menu(column, popup_point)

    def get_import_payload(self) -> dict | None:
        if self._preview_thread is not None or not self._preview_ready:
            return None
        name = self.name_edit.text().strip() or os.path.splitext(os.path.basename(self.file_path))[0]
        return {
            "name": name,
            "file_path": self.file_path,
            "mode": "overwrite" if self.overwrite_radio.isChecked() else "append",
            "delimiter_mode": self._current_mode(),
            "other_delimiter": self.other_delimiter_edit.text(),
            "start_row": int(self.start_row_spin.value()),
            "column_mapping": {int(column): str(field) for column, field in self.column_mapping.items()},
            "domain": "time" if self.time_radio.isChecked() else "depth",
            "time_unit": "s" if self.time_radio.isChecked() and self.seconds_checkbox.isChecked() else "ms",
            "selected_seismic": self._selected_seismic_payload(),
            "preview_metadata": dict(self.preview_metadata),
        }

    def _accept_import(self) -> None:
        if self._preview_thread is not None:
            QMessageBox.information(self, "提示", "正在后台解析地震层位文件，请稍候后再导入。")
            return
        if self.other_radio.isChecked() and not self.other_delimiter_edit.text().strip():
            QMessageBox.warning(self, "导入失败", "自定义分隔符不能为空。")
            return
        inverse_mapping = {field_key: column_index for column_index, field_key in self.column_mapping.items()}
        missing = [_field_label(field_key) for field_key in REQUIRED_FIELDS if field_key not in inverse_mapping]
        if missing:
            QMessageBox.warning(self, "导入失败", f"缺少必填字段映射：{', '.join(missing)}")
            return
        if not self.parsed_rows:
            QMessageBox.warning(self, "导入失败", "当前没有可导入的数据。")
            return
        self.accept()
