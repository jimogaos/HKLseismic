#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import lasio
except Exception:  # pragma: no cover - optional dependency
    lasio = None

try:
    from dlisio import dlis as dlis_reader
    from dlisio import lis as lis_reader
except Exception:  # pragma: no cover - optional dependency
    dlis_reader = None
    lis_reader = None


WELL_LOG_FILE_FILTER = (
    "所有文件 (*.*);;"
    "标准las文件 (*.las *.LAS);;"
    "V3.0las文件 (*.las *.LAS);;"
    "TXT文件 (*.txt *.TXT);;"
    "WIS文件 (*.wis *.WIS);;"
    "DLIS文件 (*.dlis *.DLIS);;"
    "LIS文件 (*.lis *.LIS);;"
    "CSV文件 (*.csv *.CSV);;"
    "DAT文件 (*.dat *.DAT);;"
    "文本文件 (*.txt *.TXT)"
)

PREVIEW_LINE_LIMIT = 500
INDEX_LIKE_NAMES = {"DEPT", "DEPTH", "MD", "TVD", "TIME", "INDEX"}
MAX_EMBEDDED_SAMPLE_ELEMENTS = 32
MAX_FRAME_TOTAL_SAMPLE_ELEMENTS = 256
COMMENT_PREFIXES = ("#", "//", "--", ";")
WELL_NAME_PATTERNS = (
    re.compile(r"^\s*(?:#\s*)?(?:WELL|WELLNAME|WELL_NAME|UWI)\s*[:=]\s*(.+?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:#\s*)?(?:井号|井名)\s*[:：=]\s*(.+?)\s*$"),
)

_SHARED_LOG_FORMATS = None


class WellLogImportError(RuntimeError):
    pass


class WellLogImportCancelledError(WellLogImportError):
    pass


@dataclass
class ImportedWellLog:
    payload: dict
    matched_well_name: str
    source_path: str
    source_format: str
    detected_well_name: str


@dataclass
class PreparedWellLogImport:
    payload_template: dict
    matched_well_name: str | None
    source_path: str
    source_format: str
    detected_well_name: str
    curve_count: int
    sample_count: int
    text_options: dict[str, object] | None = None


@dataclass
class WellLogImportPreviewBatchResult:
    prepared: list[PreparedWellLogImport]
    failed_files: list[dict]


@dataclass
class WellLogImportBatchResult:
    imported: list[ImportedWellLog]
    skipped_unmatched: list[dict]
    failed_files: list[dict]


@dataclass
class WellLogTextImportOptions:
    delimiter_mode: str = "space"
    other_delimiter: str = ""
    curve_name_line: int = 2
    data_start_line: int = 3

    def validate(self) -> None:
        if self.delimiter_mode not in {"tab", "space", "comma", "semicolon", "other"}:
            raise WellLogImportError(f"不支持的文本分隔符类型：{self.delimiter_mode}")
        if self.delimiter_mode == "other" and not str(self.other_delimiter or ""):
            raise WellLogImportError("自定义分隔符不能为空。")
        if int(self.curve_name_line) < 1:
            raise WellLogImportError("曲线名所在行必须大于等于 1。")
        if int(self.data_start_line) < 1:
            raise WellLogImportError("数据起始行必须大于等于 1。")
        if int(self.data_start_line) <= int(self.curve_name_line):
            raise WellLogImportError("数据起始行必须大于曲线名所在行。")

    def to_dict(self) -> dict[str, object]:
        return {
            "delimiter_mode": str(self.delimiter_mode or "space"),
            "other_delimiter": str(self.other_delimiter or ""),
            "curve_name_line": int(self.curve_name_line),
            "data_start_line": int(self.data_start_line),
        }


def _raise_if_cancelled(cancel_callback=None) -> None:
    if cancel_callback is None:
        return
    if bool(cancel_callback()):
        raise WellLogImportCancelledError("Well log preview loading cancelled.")


def _shared_log_formats():
    global _SHARED_LOG_FORMATS
    if _SHARED_LOG_FORMATS is not None:
        return _SHARED_LOG_FORMATS

    module_path = Path(__file__).resolve().parents[2] / "file_transform" / "log_formats.py"
    if not module_path.is_file():
        raise WellLogImportError(f"未找到测井格式解析模块：{module_path}")

    spec = importlib.util.spec_from_file_location("_sesmic_shared_log_formats", str(module_path))
    if spec is None or spec.loader is None:
        raise WellLogImportError(f"无法加载测井格式解析模块：{module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _SHARED_LOG_FORMATS = module
    return module


def _normalize_well_name(value: str) -> str:
    return re.sub(r"\s+", "", str(value).strip()).upper()


def _is_number_token(token: str) -> bool:
    text = str(token).strip()
    if not text:
        return False
    try:
        float(text.replace("D", "E"))
        return True
    except Exception:
        return False


def _is_comment_line(line: str) -> bool:
    stripped = str(line).strip()
    if not stripped:
        return True
    return stripped.startswith(COMMENT_PREFIXES)


def _detect_well_name_from_text(lines: list[str], fallback: str) -> str:
    for raw_line in lines[:40]:
        for pattern in WELL_NAME_PATTERNS:
            match = pattern.match(str(raw_line).strip())
            if match:
                value = match.group(1).strip()
                if value:
                    return value
    return fallback


def _find_header_and_data_lines(lines: list[str], split_tokens) -> tuple[int | None, int | None, int | None]:
    non_empty_lines = [(index, str(line).strip()) for index, line in enumerate(lines) if str(line).strip()]
    if not non_empty_lines:
        return None, None, None

    for position, (line_index, stripped) in enumerate(non_empty_lines[:40]):
        if _is_comment_line(stripped):
            continue
        header_tokens = split_tokens(stripped)
        if len(header_tokens) < 2:
            continue
        header_alpha_count = sum(1 for token in header_tokens if any(char.isalpha() for char in token))
        if header_alpha_count < max(1, len(header_tokens) // 2):
            continue

        next_position = position + 1
        while next_position < len(non_empty_lines) and _is_comment_line(non_empty_lines[next_position][1]):
            next_position += 1
        if next_position >= len(non_empty_lines):
            break

        next_index, next_line = non_empty_lines[next_position]
        next_tokens = split_tokens(next_line)
        if len(next_tokens) < 2:
            continue
        next_numeric_count = sum(1 for token in next_tokens if _is_number_token(token))
        next_alpha_count = sum(1 for token in next_tokens if any(char.isalpha() for char in token))

        if next_numeric_count >= max(2, min(len(header_tokens), len(next_tokens)) // 2):
            return line_index, None, next_index

        if (
            len(next_tokens) == len(header_tokens)
            and next_alpha_count >= max(1, len(next_tokens) // 2)
        ):
            data_position = next_position + 1
            while data_position < len(non_empty_lines) and _is_comment_line(non_empty_lines[data_position][1]):
                data_position += 1
            if data_position >= len(non_empty_lines):
                continue
            data_index, data_line = non_empty_lines[data_position]
            data_tokens = split_tokens(data_line)
            data_numeric_count = sum(1 for token in data_tokens if _is_number_token(token))
            if data_numeric_count >= max(2, min(len(header_tokens), len(data_tokens)) // 2):
                return line_index, next_index, data_index

    first_data_index = None
    first_data_tokens: list[str] = []
    for line_index, stripped in non_empty_lines[:40]:
        if _is_comment_line(stripped):
            continue
        tokens = split_tokens(stripped)
        numeric_count = sum(1 for token in tokens if _is_number_token(token))
        if numeric_count >= max(2, len(tokens) // 2) and len(tokens) >= 2:
            first_data_index = line_index
            first_data_tokens = tokens
            break

    if first_data_index is None:
        return None, None, None
    return None, None, first_data_index


def _build_curve_names(lines: list[str], header_index: int | None, data_index: int, split_tokens, make_unique_curve_names) -> tuple[list[str], dict[str, str]]:
    if header_index is None:
        data_tokens = split_tokens(lines[data_index].strip())
        curve_names = make_unique_curve_names([f"CURVE_{index + 1}" for index in range(len(data_tokens))])
        return curve_names, {curve_name: "" for curve_name in curve_names}

    header_tokens = split_tokens(lines[header_index].strip())
    curve_names = make_unique_curve_names(header_tokens)
    units = {curve_name: "" for curve_name in curve_names}
    return curve_names, units


def _is_text_source_suffix(suffix: str) -> bool:
    return str(suffix or "").lower() in {".txt", ".csv", ".dat"}


def _normalize_delimiter_mode(value: str) -> str:
    delimiter_mode = str(value or "").strip().lower()
    return delimiter_mode if delimiter_mode in {"tab", "space", "comma", "semicolon", "other"} else "space"


def _split_text_line(
    line: str,
    delimiter_mode: str,
    other_delimiter: str = "",
    preserve_empty: bool = False,
) -> list[str]:
    raw_line = str(line).rstrip("\r\n")
    delimiter_mode = _normalize_delimiter_mode(delimiter_mode)

    if delimiter_mode == "space":
        stripped = raw_line.strip()
        if not stripped:
            return []
        return re.split(r"\s+", stripped)

    if delimiter_mode == "tab":
        parts = raw_line.split("\t")
    elif delimiter_mode == "comma":
        parts = raw_line.split(",")
    elif delimiter_mode == "semicolon":
        parts = raw_line.split(";")
    elif delimiter_mode == "other":
        if not other_delimiter:
            return [raw_line.strip()] if raw_line.strip() else []
        parts = raw_line.split(str(other_delimiter))
    else:
        stripped = raw_line.strip()
        return re.split(r"\s+", stripped) if stripped else []

    tokens = [str(part).strip() for part in parts]
    if preserve_empty:
        return tokens
    return [token for token in tokens if token]


def _detect_text_delimiter_mode(lines: list[str], suffix: str = "") -> str:
    preview_lines = [
        str(line).strip()
        for line in lines
        if str(line).strip() and not _is_comment_line(str(line))
    ][:80]
    if not preview_lines:
        return "comma" if str(suffix or "").lower() == ".csv" else "space"

    best_mode = "comma" if str(suffix or "").lower() == ".csv" else "space"
    best_score: tuple[int, int, int, int] | None = None

    for priority, delimiter_mode in enumerate(("tab", "comma", "semicolon", "space")):
        token_lists = [
            _split_text_line(line, delimiter_mode, preserve_empty=False)
            for line in preview_lines
        ]
        useful_rows = [tokens for tokens in token_lists if len(tokens) >= 2]
        if not useful_rows:
            continue
        counts = Counter(len(tokens) for tokens in useful_rows)
        most_common_count, stable_rows = counts.most_common(1)[0]
        numeric_rows = sum(
            1
            for tokens in useful_rows
            if sum(1 for token in tokens if _is_number_token(token)) >= max(2, len(tokens) // 2)
        )
        header_like_rows = sum(
            1
            for tokens in useful_rows
            if sum(1 for token in tokens if any(char.isalpha() for char in token)) >= max(1, len(tokens) // 2)
        )
        priority_score = -priority if delimiter_mode != "space" else -10
        score = (stable_rows, numeric_rows, header_like_rows, priority_score)
        if best_score is None or score > best_score:
            best_score = score
            best_mode = delimiter_mode

    return best_mode


def _detect_text_import_options(path: Path) -> WellLogTextImportOptions:
    shared = _shared_log_formats()
    text = shared.decode_text_with_fallback(path.read_bytes(), path)
    lines = text.splitlines()
    delimiter_mode = _detect_text_delimiter_mode(lines, path.suffix)
    split_for_detection = lambda line: _split_text_line(line, delimiter_mode, preserve_empty=False)
    header_index, _units_index, data_index = _find_header_and_data_lines(lines, split_for_detection)

    if header_index is not None:
        curve_name_line = header_index + 1
    elif data_index is not None and data_index > 0:
        curve_name_line = data_index
    else:
        curve_name_line = 2

    if data_index is not None:
        data_start_line = data_index + 1
    else:
        data_start_line = max(curve_name_line + 1, 3)

    if data_start_line <= curve_name_line:
        data_start_line = curve_name_line + 1

    options = WellLogTextImportOptions(
        delimiter_mode=delimiter_mode,
        other_delimiter="",
        curve_name_line=max(1, int(curve_name_line)),
        data_start_line=max(2, int(data_start_line)),
    )
    options.validate()
    return options


def _coerce_text_import_options(text_options) -> WellLogTextImportOptions | None:
    if text_options is None:
        return None
    if isinstance(text_options, WellLogTextImportOptions):
        text_options.validate()
        return text_options
    if isinstance(text_options, dict):
        options = WellLogTextImportOptions(
            delimiter_mode=_normalize_delimiter_mode(str(text_options.get("delimiter_mode", "space"))),
            other_delimiter=str(text_options.get("other_delimiter", "") or ""),
            curve_name_line=int(text_options.get("curve_name_line", 2) or 2),
            data_start_line=int(text_options.get("data_start_line", 3) or 3),
        )
        options.validate()
        return options
    raise WellLogImportError("TXT 导入参数格式无效。")


def _resolve_text_options_for_path(path: Path, text_options_by_path: dict[str, dict] | None) -> WellLogTextImportOptions | None:
    if not isinstance(text_options_by_path, dict):
        return None
    for candidate in (str(path), str(path.resolve()), str(path.absolute())):
        if candidate in text_options_by_path:
            return _coerce_text_import_options(text_options_by_path.get(candidate))
    return None


def _load_text_dataset(path: Path):
    shared = _shared_log_formats()
    text = shared.decode_text_with_fallback(path.read_bytes(), path)
    lines = text.splitlines()
    header_index, _units_index, data_index = _find_header_and_data_lines(lines, shared.split_tokens)
    if data_index is None:
        raise WellLogImportError(f"{path.name} 未识别到有效测井数据表头或数据行。")

    curve_names, units = _build_curve_names(lines, header_index, data_index, shared.split_tokens, shared.make_unique_curve_names)
    rows: list[list[float | None]] = []
    skipped_lines = 0
    for raw_line in lines[data_index:]:
        stripped = str(raw_line).strip()
        if _is_comment_line(stripped):
            continue
        tokens = shared.split_tokens(stripped)
        if not tokens:
            continue
        numeric_count = sum(1 for token in tokens if _is_number_token(token))
        if numeric_count < max(2, min(len(curve_names), len(tokens)) // 2):
            skipped_lines += 1
            if skipped_lines > 20 and rows:
                break
            continue
        row: list[float | None] = []
        try:
            for token in tokens[: len(curve_names)]:
                row.append(shared.parse_number(token, shared.DEFAULT_NULL_VALUE))
        except Exception as exc:
            if rows:
                continue
            raise WellLogImportError(f"{path.name} 文本数据解析失败：{exc}") from exc
        if len(row) < len(curve_names):
            row.extend([None] * (len(curve_names) - len(row)))
        rows.append(row)

    if not rows:
        raise WellLogImportError(f"{path.name} 未解析到有效测井数据。")

    dataset = shared.WellLogData(
        well_name=_detect_well_name_from_text(lines, path.stem),
        curves=curve_names,
        data_rows=rows,
        units=units,
        metadata={"SOURCE": path.suffix.lower().lstrip(".").upper() or "TEXT"},
        null_value=shared.DEFAULT_NULL_VALUE,
        source_path=str(path),
        source_format=path.suffix.lower().lstrip(".") or "txt",
    )
    dataset.ensure_valid()
    return dataset


def _load_las_dataset(path: Path):
    shared = _shared_log_formats()
    try:
        return shared.load_dataset(path, "las")
    except Exception as first_exc:
        if lasio is None:
            raise WellLogImportError(f"{path.name} LAS 解析失败：{first_exc}") from first_exc

        try:
            las = lasio.read(str(path), ignore_header_errors=True, autodetect_encoding=True)
        except Exception as second_exc:
            raise WellLogImportError(f"{path.name} LAS 解析失败：{second_exc}") from second_exc

        curve_names: list[str] = []
        units: dict[str, str] = {}
        rows: list[list[float | None]] = []
        normalized_names = []
        for curve in las.curves:
            mnemonic = shared.normalize_curve_name(str(curve.mnemonic or curve.original_mnemonic or "CURVE"))
            normalized_names.append(mnemonic)
            units[mnemonic] = str(curve.unit or "").strip()
        curve_names = shared.make_unique_curve_names(normalized_names)
        for original_name, normalized_name in zip(normalized_names, curve_names):
            if original_name != normalized_name and original_name in units:
                units[normalized_name] = units.pop(original_name)

        if not curve_names:
            raise WellLogImportError(f"{path.name} 未读取到曲线定义。")

        row_count = len(las.index)
        for row_index in range(row_count):
            row: list[float | None] = []
            for curve in las.curves:
                try:
                    value = curve.data[row_index]
                except Exception:
                    value = None
                if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
                    row.append(None)
                else:
                    row.append(float(value))
            rows.append(row)

        well_name = ""
        try:
            well_field = getattr(getattr(las, "well", None), "WELL", None)
            well_name = str(getattr(well_field, "value", "") or "").strip()
        except Exception:
            well_name = ""
        if not well_name:
            try:
                well_name = str(las.well["WELL"].value or "").strip()
            except Exception:
                well_name = ""
        dataset = shared.WellLogData(
            well_name=well_name or path.stem,
            curves=curve_names,
            data_rows=rows,
            units=units,
            metadata={"SOURCE": "LAS"},
            null_value=float(getattr(las, "null", -999.25) or -999.25),
            source_path=str(path),
            source_format="las",
        )
        dataset.ensure_valid()
        return dataset


def _load_wis_dataset(path: Path):
    shared = _shared_log_formats()
    try:
        return shared.load_dataset(path, "wis")
    except Exception as exc:
        raise WellLogImportError(f"{path.name} WIS 解析失败：{exc}") from exc


def _close_resource(resource) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _curve_label_base(label: str) -> str:
    text = str(label or "").strip()
    if not text:
        return ""
    text = text.split("(", 1)[0]
    text = text.split(".", 1)[0]
    return text.strip()


def _stringify_metadata_value(value) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8", errors="ignore")
        except Exception:
            value = str(value)
    return str(value or "").strip()


def _base_dtype_kind(dtype) -> str:
    try:
        normalized_dtype = np.dtype(dtype)
    except Exception:
        return ""
    subdtype = getattr(normalized_dtype, "subdtype", None)
    if subdtype:
        normalized_dtype = subdtype[0]
    return str(getattr(normalized_dtype, "kind", "") or "")


def _channel_sample_size(channel) -> int:
    dimension = list(getattr(channel, "dimension", []) or [])
    if not dimension:
        return 1
    size = 1
    for raw_axis in dimension:
        try:
            axis = int(raw_axis)
        except Exception:
            return 0
        if axis <= 0:
            return 0
        size *= axis
        if size > MAX_EMBEDDED_SAMPLE_ELEMENTS:
            return size
    return size


def _coerce_numeric_null_value(value) -> float | None:
    try:
        numeric = float(value)
    except Exception:
        return None
    return numeric if math.isfinite(numeric) else None


def _coerce_curve_scalar(value, null_value: float | None = None) -> tuple[float | None, bool]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8", errors="ignore")
        except Exception:
            value = str(value)

    if value is None:
        return None, True

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None, True
        if stripped.upper() in {"NULL", "NAN", "INF", "+INF", "-INF"}:
            return None, True
        try:
            numeric = float(stripped.replace("D", "E"))
        except Exception:
            return None, False
    else:
        try:
            numeric = float(value)
        except Exception:
            return None, False

    if not math.isfinite(numeric):
        return None, True
    if null_value is not None and math.isclose(numeric, null_value, rel_tol=0.0, abs_tol=1e-9):
        return None, True
    return numeric, True


def _flatten_curve_sample(sample) -> list:
    if isinstance(sample, np.generic):
        sample = sample.item()
    if isinstance(sample, np.ndarray):
        array = sample
    elif isinstance(sample, (list, tuple)):
        array = np.asarray(sample)
    else:
        return [sample]

    if array.ndim == 0:
        return [array.item() if hasattr(array, "item") else array]
    flat = array.reshape(-1)
    return [item.item() if isinstance(item, np.generic) else item for item in flat]


def _expand_numeric_curve_field(curve_name: str, samples, null_value: float | None = None) -> list[tuple[str, list[float | None]]]:
    column_values: list[list[float | None]] | None = None
    sample_width = 0
    saw_numeric = False

    for sample in samples:
        flattened = _flatten_curve_sample(sample)
        if not flattened:
            flattened = [None]

        current_values: list[float | None] = []
        for element in flattened:
            numeric_value, ok = _coerce_curve_scalar(element, null_value)
            if not ok:
                return []
            if numeric_value is not None:
                saw_numeric = True
            current_values.append(numeric_value)

        if column_values is None:
            sample_width = len(current_values)
            if sample_width <= 0:
                sample_width = 1
                current_values = [None]
            column_values = [[] for _ in range(sample_width)]
        elif len(current_values) != sample_width:
            return []

        for column_index, numeric_value in enumerate(current_values):
            column_values[column_index].append(numeric_value)

    if not column_values or not saw_numeric:
        return []

    base_name = str(curve_name or "CURVE").strip() or "CURVE"
    if len(column_values) == 1:
        return [(base_name, column_values[0])]
    return [
        (f"{base_name}_{column_index + 1}", values)
        for column_index, values in enumerate(column_values)
    ]


def _build_dataset_from_curve_columns(
    shared,
    path: Path,
    source_format: str,
    well_name: str,
    curve_columns: list[tuple[str, list[float | None]]],
    units: dict[str, str],
    metadata: dict[str, str] | None = None,
    null_value: float | None = None,
):
    if len(curve_columns) < 2:
        return None

    row_count = min(len(values) for _curve_name, values in curve_columns if values)
    if row_count <= 0:
        return None

    data_rows = [
        [values[row_index] if row_index < len(values) else None for _curve_name, values in curve_columns]
        for row_index in range(row_count)
    ]

    dataset = shared.WellLogData(
        well_name=str(well_name or "").strip() or path.stem,
        curves=[curve_name for curve_name, _values in curve_columns],
        data_rows=data_rows,
        units={str(curve_name): str(units.get(curve_name, "") or "").strip() for curve_name, _values in curve_columns},
        metadata=dict(metadata or {}),
        null_value=float(null_value if null_value is not None else shared.DEFAULT_NULL_VALUE),
        source_path=str(path),
        source_format=source_format,
    )
    dataset.ensure_valid()
    return dataset


def _pick_index_column(
    raw_fields: list[tuple[str, str, list[tuple[str, list[float | None]]]]],
    declared_index_name: str = "",
) -> tuple[int, int]:
    normalized_declared_index = _curve_label_base(declared_index_name).upper()
    for field_index, (field_name, _unit, expanded_columns) in enumerate(raw_fields):
        if expanded_columns and normalized_declared_index and _curve_label_base(field_name).upper() == normalized_declared_index:
            return field_index, 0
    for field_index, (field_name, _unit, expanded_columns) in enumerate(raw_fields):
        if expanded_columns and _curve_label_base(field_name).upper() in INDEX_LIKE_NAMES:
            return field_index, 0
    return 0, 0


def _dataset_score(dataset) -> tuple[int, int, int]:
    curve_count = max(len(getattr(dataset, "curves", []) or []) - 1, 0)
    sample_count = int(getattr(dataset, "sample_count", 0) or 0)
    index_name = str((getattr(dataset, "curves", []) or [""])[0] or "").strip().upper()
    has_index_like_curve = 1 if index_name in INDEX_LIKE_NAMES else 0
    return has_index_like_curve, curve_count, sample_count


def _extract_dlis_well_name(logical_file, fallback: str) -> str:
    origins = getattr(logical_file, "origins", [])
    if callable(origins):
        try:
            origins = origins()
        except Exception:
            origins = []
    for origin in origins or []:
        for attr_name in ("well_name", "well_id", "field_name", "file_id"):
            value = _stringify_metadata_value(getattr(origin, attr_name, ""))
            if value:
                return value
    return fallback


def _preflight_dlis_frame(frame) -> list[tuple[str, str]]:
    try:
        frame_dtype = frame.dtype(strict=False)
    except Exception:
        return []

    dtype_names = list(getattr(frame_dtype, "names", ()) or ())
    data_field_names = [field_name for field_name in dtype_names if str(field_name).strip().upper() != "FRAMENO"]
    channels = list(getattr(frame, "channels", []) or [])
    if not data_field_names or not channels:
        return []

    frame_fields: list[tuple[str, str]] = []
    total_sample_elements = 0
    numeric_channel_count = 0
    for field_name, channel in zip(data_field_names, channels):
        sample_size = _channel_sample_size(channel)
        if sample_size <= 0 or sample_size > MAX_EMBEDDED_SAMPLE_ELEMENTS:
            return []
        total_sample_elements += sample_size
        if total_sample_elements > MAX_FRAME_TOTAL_SAMPLE_ELEMENTS:
            return []
        if _base_dtype_kind(getattr(channel, "dtype", None)) in {"f", "i", "u"}:
            numeric_channel_count += 1
        frame_fields.append((str(field_name), _stringify_metadata_value(getattr(channel, "units", ""))))

    if numeric_channel_count < 2:
        return []
    return frame_fields


def _build_dlis_frame_dataset(path: Path, logical_file, frame):
    shared = _shared_log_formats()
    frame_fields = _preflight_dlis_frame(frame)
    if not frame_fields:
        return None

    try:
        frame_curves = frame.curves(strict=False)
    except Exception:
        return None

    raw_fields: list[tuple[str, str, list[tuple[str, list[float | None]]]]] = []
    for field_name, unit in frame_fields:
        expanded_columns = _expand_numeric_curve_field(
            _curve_label_base(field_name) or str(field_name),
            frame_curves[field_name],
            None,
        )
        if expanded_columns:
            raw_fields.append((str(field_name), unit, expanded_columns))

    if len(raw_fields) < 2:
        return None

    index_field_index, index_column_index = _pick_index_column(raw_fields, getattr(frame, "index", ""))
    _index_field_name, index_unit, index_columns = raw_fields[index_field_index]
    index_curve_name, index_values = index_columns[index_column_index]

    curve_columns = [(index_curve_name, index_values)]
    units: dict[str, str] = {}
    if index_unit:
        units[index_curve_name] = index_unit

    for field_index, (_field_name, unit, expanded_columns) in enumerate(raw_fields):
        for column_index, (curve_name, values) in enumerate(expanded_columns):
            if field_index == index_field_index and column_index == index_column_index:
                continue
            curve_columns.append((curve_name, values))
            if unit:
                units[curve_name] = unit

    metadata = {
        "SOURCE": "DLIS",
        "DLIS_INDEX": _stringify_metadata_value(getattr(frame, "index", "")),
        "DLIS_INDEX_TYPE": _stringify_metadata_value(getattr(frame, "index_type", "")),
    }
    return _build_dataset_from_curve_columns(
        shared,
        path,
        "dlis",
        _extract_dlis_well_name(logical_file, path.stem),
        curve_columns,
        units,
        metadata=metadata,
    )

def _extract_lis_well_name_from_table(table) -> str:
    dtype_names = list(getattr(getattr(table, "dtype", None), "names", ()) or ())
    if not dtype_names:
        return ""

    normalized_name_map = {str(name).strip().upper(): str(name) for name in dtype_names}
    value_field = normalized_name_map.get("VALU") or normalized_name_map.get("VALUE") or normalized_name_map.get("VAL")
    key_field = normalized_name_map.get("MNEM") or normalized_name_map.get("MNE") or normalized_name_map.get("NAME")
    if key_field and value_field:
        for row in table:
            key = _stringify_metadata_value(row[key_field]).replace(" ", "").replace("-", "").replace("_", "").upper()
            if key in {"WN", "WELL", "WELLNAME", "UWI", "WELLID"}:
                value = _stringify_metadata_value(row[value_field])
                if value:
                    return value

    for field_name in dtype_names:
        normalized_field_name = str(field_name).strip().replace(" ", "").replace("-", "").replace("_", "").upper()
        if normalized_field_name not in {"WN", "WELL", "WELLNAME", "UWI", "WELLID"}:
            continue
        for row in table:
            value = _stringify_metadata_value(row[field_name])
            if value:
                return value

    return ""


def _extract_lis_well_name(logical_file, fallback: str) -> str:
    for record_getter_name in ("wellsite_data", "job_identification"):
        record_getter = getattr(logical_file, record_getter_name, None)
        if not callable(record_getter):
            continue
        try:
            records = record_getter()
        except Exception:
            continue
        for record in records or []:
            try:
                table = record.table(simple=True)
            except Exception:
                continue
            value = _extract_lis_well_name_from_table(table)
            if value:
                return value
    return fallback


def _spec_block_unit(spec_block) -> str:
    for attr_name in ("units", "unit"):
        value = _stringify_metadata_value(getattr(spec_block, attr_name, ""))
        if value:
            return value
    return ""


def _build_lis_dataset(path: Path, logical_file, dfsr, sample_rate) -> object | None:
    shared = _shared_log_formats()
    try:
        curves = lis_reader.curves(logical_file, dfsr, sample_rate=sample_rate, strict=False)
    except Exception:
        return None

    dtype_names = list(getattr(getattr(curves, "dtype", None), "names", ()) or ())
    if len(dtype_names) < 2:
        return None

    try:
        curve_metadata = lis_reader.curves_metadata(dfsr, sample_rate=sample_rate, strict=False)
    except Exception:
        curve_metadata = {}

    raw_fields: list[tuple[str, str, list[tuple[str, list[float | None]]]]] = []
    absent_value = _coerce_numeric_null_value(getattr(dfsr, "absent_value", None))
    for field_name in dtype_names:
        if not str(field_name).strip():
            continue
        spec_block = curve_metadata.get(field_name) if isinstance(curve_metadata, dict) else None
        if spec_block is None and _curve_label_base(field_name).upper() == _curve_label_base(getattr(dfsr, "index_mnem", "")).upper():
            unit = _stringify_metadata_value(getattr(dfsr, "index_units", ""))
        else:
            unit = _spec_block_unit(spec_block)
        expanded_columns = _expand_numeric_curve_field(
            _curve_label_base(field_name) or str(field_name),
            curves[field_name],
            absent_value,
        )
        if expanded_columns:
            raw_fields.append((str(field_name), unit, expanded_columns))

    if len(raw_fields) < 2:
        return None

    index_field_index, index_column_index = _pick_index_column(raw_fields, getattr(dfsr, "index_mnem", ""))
    index_field_name, index_unit, index_columns = raw_fields[index_field_index]
    index_curve_name, index_values = index_columns[index_column_index]

    curve_columns = [(index_curve_name, index_values)]
    units: dict[str, str] = {}
    if index_unit:
        units[index_curve_name] = index_unit

    for field_index, (_field_name, unit, expanded_columns) in enumerate(raw_fields):
        for column_index, (curve_name, values) in enumerate(expanded_columns):
            if field_index == index_field_index and column_index == index_column_index:
                continue
            curve_columns.append((curve_name, values))
            if unit:
                units[curve_name] = unit

    metadata = {
        "SOURCE": "LIS",
        "LIS_INDEX": _stringify_metadata_value(getattr(dfsr, "index_mnem", "")),
        "LIS_SAMPLE_RATE": _stringify_metadata_value(sample_rate if sample_rate is not None else ""),
    }
    return _build_dataset_from_curve_columns(
        shared,
        path,
        "lis",
        _extract_lis_well_name(logical_file, path.stem),
        curve_columns,
        units,
        metadata=metadata,
        null_value=absent_value,
    )


def _load_dlis_or_lis_dataset(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".dlis":
        if dlis_reader is None:
            raise WellLogImportError(f"{path.name} 需要安装 dlisio 后才能解析 DLIS 文件。")
        physical_file = None
        try:
            physical_file = dlis_reader.load(str(path))
            candidates = [
                dataset
                for logical_file in physical_file
                for frame in (list(getattr(logical_file, "frames", []) or []))
                for dataset in [_build_dlis_frame_dataset(path, logical_file, frame)]
                if dataset is not None
            ]
        except Exception as exc:
            raise WellLogImportError(f"{path.name} DLIS 解析失败：{exc}") from exc
        finally:
            _close_resource(physical_file)

        if not candidates:
            raise WellLogImportError(f"{path.name} 未从 DLIS 文件中读取到可用曲线。")
        return max(candidates, key=_dataset_score)

    if suffix == ".lis":
        if lis_reader is None:
            raise WellLogImportError(f"{path.name} 需要安装 dlisio 后才能解析 LIS 文件。")
        physical_file = None
        try:
            physical_file = lis_reader.load(str(path))
            candidates = []
            for logical_file in physical_file:
                data_format_specs = getattr(logical_file, "data_format_specs", None)
                specs = data_format_specs() if callable(data_format_specs) else []
                for dfsr in specs or []:
                    try:
                        sample_rates = list(getattr(dfsr, "sample_rates")() or [])
                    except Exception:
                        sample_rates = []
                    if not sample_rates:
                        sample_rates = [None]
                    for sample_rate in sample_rates:
                        dataset = _build_lis_dataset(path, logical_file, dfsr, sample_rate)
                        if dataset is not None:
                            candidates.append(dataset)
        except Exception as exc:
            raise WellLogImportError(f"{path.name} LIS 解析失败：{exc}") from exc
        finally:
            _close_resource(physical_file)

        if not candidates:
            raise WellLogImportError(f"{path.name} 未从 LIS 文件中读取到可用曲线。")
        return max(candidates, key=_dataset_score)

    raise WellLogImportError(f"{path.name} 不是可解析的 DLIS/LIS 文件。")


def _load_dataset_for_file(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".las":
        return _load_las_dataset(path)
    if suffix == ".wis":
        return _load_wis_dataset(path)
    if suffix in {".txt", ".csv", ".dat"}:
        return _load_text_dataset(path)
    if suffix in {".dlis", ".lis"}:
        return _load_dlis_or_lis_dataset(path)
    raise WellLogImportError(f"{path.name} 文件类型 {suffix or '[无扩展名]'} 暂不支持。")


def _pick_depth_curve_index(curves: list[str]) -> int:
    for index, curve_name in enumerate(curves):
        if str(curve_name).strip().upper() in INDEX_LIKE_NAMES:
            return index
    return 0


def _safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except Exception:
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _extract_curve_column(dataset, column_index: int) -> list[float | None]:
    values: list[float | None] = []
    for row in dataset.data_rows:
        if column_index >= len(row):
            values.append(None)
            continue
        values.append(_safe_float(row[column_index]))
    return values


def _build_curves_payload(dataset) -> tuple[dict, float, float]:
    if not dataset.curves:
        raise WellLogImportError(f"{Path(dataset.source_path).name} 未读取到测井曲线。")

    depth_index = _pick_depth_curve_index(list(dataset.curves))
    depth_values = _extract_curve_column(dataset, depth_index)
    finite_depths = [value for value in depth_values if value is not None]
    if not finite_depths:
        raise WellLogImportError(f"{Path(dataset.source_path).name} 未识别到有效深度列。")

    payload = {
        "depth": depth_values,
        "__curve_order__": [],
        "__units__": {},
        "__source_format__": str(dataset.source_format or "").strip(),
        "__null_value__": float(getattr(dataset, "null_value", -999.25) or -999.25),
    }

    for index, curve_name in enumerate(dataset.curves):
        if index == depth_index:
            continue
        curve_values = _extract_curve_column(dataset, index)
        if not any(value is not None for value in curve_values):
            continue
        normalized_curve_name = str(curve_name).strip() or f"CURVE_{index + 1}"
        payload[normalized_curve_name] = curve_values
        payload["__curve_order__"].append(normalized_curve_name)
        unit = str(getattr(dataset, "units", {}).get(curve_name, "") or "").strip()
        if unit:
            payload["__units__"][normalized_curve_name] = unit

    if not payload["__curve_order__"]:
        raise WellLogImportError(f"{Path(dataset.source_path).name} 除深度列外未读取到有效曲线。")

    return payload, float(min(finite_depths)), float(max(finite_depths))


def _looks_like_text_preview(text: str) -> bool:
    if not text:
        return False
    sample = text[:4096]
    printable_count = 0
    for char in sample:
        if char in "\r\n\t":
            printable_count += 1
            continue
        code_point = ord(char)
        if 32 <= code_point <= 126 or 0x4E00 <= code_point <= 0x9FFF:
            printable_count += 1
    return (printable_count / max(len(sample), 1)) >= 0.85


def _truncate_preview_text(text: str, max_lines: int | None) -> tuple[str, bool]:
    if max_lines is None or max_lines <= 0:
        return text, False
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text, False
    truncated_text = "\n".join(lines[:max_lines]).rstrip("\r\n")
    return (
        truncated_text
        + "\n\n"
        + f"[快速预览] 当前仅显示前 {max_lines} 行。"
        + "\n如需查看全部内容，请点击“继续加载完整预览”。",
        True,
    )


def _format_preview_value(value: float | None, null_value: float) -> str:
    if value is None:
        return f"{null_value:g}"
    return f"{value:.6g}"


def _render_dataset_preview(dataset, max_data_rows: int | None) -> tuple[str, bool]:
    source_path = Path(str(getattr(dataset, "source_path", "") or ""))
    source_name = source_path.name or "测井文件"
    curves = [str(curve_name).strip() for curve_name in getattr(dataset, "curves", []) if str(curve_name).strip()]
    units = getattr(dataset, "units", {}) if isinstance(getattr(dataset, "units", {}), dict) else {}
    row_count = len(getattr(dataset, "data_rows", []))
    null_value = float(getattr(dataset, "null_value", -999.25) or -999.25)

    lines: list[str] = [
        source_name,
        "",
        "[结构化概览]",
        f"井号: {str(getattr(dataset, 'well_name', '') or source_path.stem or '-').strip() or '-'}",
        f"格式: {str(getattr(dataset, 'source_format', '') or '').strip().upper() or '-'}",
        f"曲线数: {len(curves)}",
        f"样本数: {row_count}",
        "",
    ]

    if curves:
        curve_descriptions = []
        for curve_name in curves[:20]:
            unit = str(units.get(curve_name, "") or "").strip()
            curve_descriptions.append(f"{curve_name} ({unit})" if unit else curve_name)
        lines.append("曲线列表:")
        lines.extend(f"- {description}" for description in curve_descriptions)
        if len(curves) > 20:
            lines.append(f"... 另有 {len(curves) - 20} 条曲线")
        lines.append("")

    if row_count:
        lines.append("数据预览:")
        header_parts = curves if curves else [f"CURVE_{index + 1}" for index in range(len(getattr(dataset, "data_rows", [])[0]))]
        lines.append("\t".join(header_parts))
        preview_rows = getattr(dataset, "data_rows", [])
        if max_data_rows is not None and max_data_rows > 0:
            preview_rows = preview_rows[:max_data_rows]
        for row in preview_rows:
            row_values = list(row) if isinstance(row, (list, tuple)) else []
            formatted = [_format_preview_value(value, null_value) for value in row_values[: len(header_parts)]]
            if len(formatted) < len(header_parts):
                formatted.extend([f"{null_value:g}"] * (len(header_parts) - len(formatted)))
            lines.append("\t".join(formatted))
        is_truncated = max_data_rows is not None and row_count > max_data_rows
        if is_truncated:
            lines.append("")
            lines.append(f"[快速预览] 当前仅显示前 {max_data_rows} 个数据样本行。")
            lines.append("如需查看全部内容，请点击“继续加载完整预览”。")
        return "\n".join(lines), bool(is_truncated)

    return "\n".join(lines), False


def _candidate_well_names(dataset, path: Path) -> list[str]:
    candidates: list[str] = []
    for value in (
        str(getattr(dataset, "well_name", "") or "").strip(),
        str(getattr(dataset, "metadata", {}).get("WELL", "") or "").strip(),
        str(getattr(dataset, "metadata", {}).get("UWI", "") or "").strip(),
        path.stem.strip(),
    ):
        if value:
            candidates.append(value)
    unique_candidates: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        normalized = _normalize_well_name(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique_candidates.append(value)
    return unique_candidates


def _match_well_name(dataset, path: Path, project_well_lookup: dict[str, str]) -> tuple[str | None, str]:
    candidates = _candidate_well_names(dataset, path)
    for value in candidates:
        normalized = _normalize_well_name(value)
        if normalized in project_well_lookup:
            return project_well_lookup[normalized], value
    return None, candidates[0] if candidates else path.stem


def prepare_well_log_files(
    file_paths: list[str],
    project_well_lookup: dict[str, str],
    progress_callback=None,
    cancel_callback=None,
) -> WellLogImportPreviewBatchResult:
    prepared: list[PreparedWellLogImport] = []
    failed_files: list[dict] = []
    total_files = max(len(file_paths), 1)

    for index, file_path in enumerate(file_paths, start=1):
        _raise_if_cancelled(cancel_callback)
        path = Path(file_path)
        if progress_callback is not None:
            base_progress = int(((index - 1) / total_files) * 100)
            progress_callback(base_progress, f"正在读取测井文件 {index}/{total_files}: {path.name}")
        try:
            dataset = _load_dataset_for_file(path)
            _raise_if_cancelled(cancel_callback)
            matched_well_name, detected_well_name = _match_well_name(dataset, path, project_well_lookup)
            curves_payload, depth_top, depth_bottom = _build_curves_payload(dataset)
            prepared.append(
                PreparedWellLogImport(
                    payload_template={
                        "name": path.stem,
                        "file_path": str(path),
                        "depth_top": float(depth_top),
                        "depth_bottom": float(depth_bottom),
                        "curves_json": json.dumps(curves_payload, ensure_ascii=False),
                    },
                    matched_well_name=matched_well_name,
                    source_path=str(path),
                    source_format=str(getattr(dataset, "source_format", "") or "").strip(),
                    detected_well_name=detected_well_name,
                    curve_count=len(curves_payload.get("__curve_order__", [])),
                    sample_count=len(curves_payload.get("depth", [])),
                )
            )
        except WellLogImportCancelledError:
            raise
        except Exception as exc:
            failed_files.append(
                {
                    "file_path": str(path),
                    "reason": str(exc).strip() or repr(exc),
                }
            )
        finally:
            if progress_callback is not None:
                progress = int((index / total_files) * 100)
                progress_callback(progress, f"已完成 {index}/{total_files}: {path.name}")

    return WellLogImportPreviewBatchResult(
        prepared=prepared,
        failed_files=failed_files,
    )


def build_imported_well_log(prepared_item: PreparedWellLogImport, matched_well_name: str) -> ImportedWellLog:
    resolved_well_name = str(matched_well_name or "").strip()
    if not resolved_well_name:
        raise WellLogImportError("????????????????")

    notes = json.dumps(
        {
            "source_file_path": str(prepared_item.source_path),
            "source_format": str(prepared_item.source_format or "").strip(),
            "detected_well_name": str(prepared_item.detected_well_name or "").strip(),
            "matched_well_name": resolved_well_name,
            "curve_count": int(prepared_item.curve_count),
            "sample_count": int(prepared_item.sample_count),
        },
        ensure_ascii=False,
    )
    payload = dict(prepared_item.payload_template)
    if not payload.get("curves_json"):
        dataset = _load_dataset_for_file(Path(str(prepared_item.source_path)), text_options=prepared_item.text_options)
        curves_payload, depth_top, depth_bottom = _build_curves_payload(dataset)
        payload["depth_top"] = float(depth_top)
        payload["depth_bottom"] = float(depth_bottom)
        payload["curves_json"] = json.dumps(curves_payload, ensure_ascii=False)
    payload["well_name"] = resolved_well_name
    payload["notes"] = notes
    return ImportedWellLog(
        payload=payload,
        matched_well_name=resolved_well_name,
        source_path=str(prepared_item.source_path),
        source_format=str(prepared_item.source_format or "").strip(),
        detected_well_name=str(prepared_item.detected_well_name or "").strip(),
    )

def build_well_log_preview(file_path: str, load_full_preview: bool = False) -> dict:
    path = Path(str(file_path))
    max_lines = None if load_full_preview else PREVIEW_LINE_LIMIT
    preview_notice = ""

    try:
        shared = _shared_log_formats()
        decoded_text = shared.decode_text_with_fallback(path.read_bytes(), path)
    except Exception:
        decoded_text = ""

    if decoded_text and _looks_like_text_preview(decoded_text):
        preview_text, is_truncated = _truncate_preview_text(decoded_text, max_lines)
        if is_truncated and max_lines is not None:
            preview_notice = f"当前仅显示前 {max_lines} 行，点击“继续加载完整预览”查看全文。"
        return {
            "preview_text": preview_text,
            "is_truncated": is_truncated,
            "preview_notice": preview_notice,
        }

    dataset = _load_dataset_for_file(path)
    preview_text, is_truncated = _render_dataset_preview(dataset, max_lines)
    if is_truncated and max_lines is not None:
        preview_notice = f"当前仅显示前 {max_lines} 个数据样本行，点击“继续加载完整预览”查看全部数据。"
    return {
        "preview_text": preview_text,
        "is_truncated": is_truncated,
        "preview_notice": preview_notice,
    }


def import_well_log_files(file_paths: list[str], project_well_lookup: dict[str, str]) -> WellLogImportBatchResult:
    preview_result = prepare_well_log_files(file_paths, project_well_lookup)
    imported: list[ImportedWellLog] = []
    skipped_unmatched: list[dict] = []
    for prepared_item in preview_result.prepared:
        if not prepared_item.matched_well_name:
            skipped_unmatched.append(
                {
                    "file_path": str(prepared_item.source_path),
                    "detected_well_name": str(prepared_item.detected_well_name or "").strip(),
                }
            )
            continue
        imported.append(build_imported_well_log(prepared_item, prepared_item.matched_well_name))

    return WellLogImportBatchResult(
        imported=imported,
        skipped_unmatched=skipped_unmatched,
        failed_files=preview_result.failed_files,
    )


def _delimiter_display_name(delimiter_mode: str, other_delimiter: str = "") -> str:
    mapping = {
        "tab": "Tab",
        "space": "空格",
        "comma": "逗号",
        "semicolon": "分号",
    }
    normalized_mode = _normalize_delimiter_mode(delimiter_mode)
    if normalized_mode == "other":
        return f"自定义({other_delimiter})" if str(other_delimiter or "") else "自定义"
    return mapping.get(normalized_mode, "空格")


def _render_text_preview_with_line_numbers(text: str, max_lines: int | None) -> tuple[str, bool]:
    lines = text.splitlines()
    is_truncated = bool(max_lines is not None and max_lines > 0 and len(lines) > max_lines)
    preview_lines = lines if max_lines is None or max_lines <= 0 else lines[:max_lines]
    line_width = max(3, len(str(len(preview_lines) or 1)))
    rendered_lines = [
        f"{index + 1:>{line_width}} | {line}"
        for index, line in enumerate(preview_lines)
    ]
    preview_text = "\n".join(rendered_lines)
    if is_truncated and max_lines is not None:
        preview_text = (
            preview_text
            + "\n\n"
            + f"[快速预览] 当前仅显示前 {max_lines} 行。\n"
            + "如需查看全部内容，请点击“继续加载完整预览”。"
        )
    return preview_text, is_truncated


def guess_well_log_text_options(file_path: str) -> dict:
    path = Path(str(file_path))
    options = _detect_text_import_options(path)
    return options.to_dict()


def _load_text_dataset(path: Path, text_options: WellLogTextImportOptions | dict | None = None):
    shared = _shared_log_formats()
    text = shared.decode_text_with_fallback(path.read_bytes(), path)
    lines = text.splitlines()
    resolved_text_options = _coerce_text_import_options(text_options)

    if resolved_text_options is None:
        header_index, _units_index, data_index = _find_header_and_data_lines(lines, shared.split_tokens)
        if data_index is None:
            raise WellLogImportError(f"{path.name} 未识别到有效测井数据表头或数据行。")

        curve_names, units = _build_curve_names(lines, header_index, data_index, shared.split_tokens, shared.make_unique_curve_names)
        rows: list[list[float | None]] = []
        skipped_lines = 0
        for raw_line in lines[data_index:]:
            stripped = str(raw_line).strip()
            if _is_comment_line(stripped):
                continue
            tokens = shared.split_tokens(stripped)
            if not tokens:
                continue
            numeric_count = sum(1 for token in tokens if _is_number_token(token))
            if numeric_count < max(2, min(len(curve_names), len(tokens)) // 2):
                skipped_lines += 1
                if skipped_lines > 20 and rows:
                    break
                continue
            row: list[float | None] = []
            try:
                for token in tokens[: len(curve_names)]:
                    row.append(shared.parse_number(token, shared.DEFAULT_NULL_VALUE))
            except Exception as exc:
                if rows:
                    continue
                raise WellLogImportError(f"{path.name} 文本数据解析失败：{exc}") from exc
            if len(row) < len(curve_names):
                row.extend([None] * (len(curve_names) - len(row)))
            rows.append(row)
    else:
        resolved_text_options.validate()
        if len(lines) < int(resolved_text_options.data_start_line):
            raise WellLogImportError(f"{path.name} 行数不足，无法按当前 TXT 设置解析。")

        curve_line = str(lines[int(resolved_text_options.curve_name_line) - 1]).strip()
        if not curve_line or _is_comment_line(curve_line):
            raise WellLogImportError("TXT 曲线名所在行为空，或当前设置指向了注释行。")

        raw_curve_names = _split_text_line(
            curve_line,
            resolved_text_options.delimiter_mode,
            resolved_text_options.other_delimiter,
            preserve_empty=True,
        )
        if not raw_curve_names or not any(str(token).strip() for token in raw_curve_names):
            raise WellLogImportError("TXT 曲线名所在行未解析到有效曲线名。")

        sanitized_curve_names = [
            str(token).strip() or f"CURVE_{index + 1}"
            for index, token in enumerate(raw_curve_names)
        ]
        curve_names = shared.make_unique_curve_names(sanitized_curve_names)
        units = {curve_name: "" for curve_name in curve_names}
        rows = []
        skipped_lines = 0
        for raw_line in lines[int(resolved_text_options.data_start_line) - 1 :]:
            stripped = str(raw_line).strip()
            if _is_comment_line(stripped):
                continue
            tokens = _split_text_line(
                raw_line,
                resolved_text_options.delimiter_mode,
                resolved_text_options.other_delimiter,
                preserve_empty=True,
            )
            non_empty_token_count = sum(1 for token in tokens if str(token).strip())
            if not tokens or non_empty_token_count == 0:
                continue
            numeric_count = sum(1 for token in tokens if _is_number_token(token))
            numeric_threshold_base = min(len(curve_names), max(non_empty_token_count, 1))
            if numeric_count < max(2, numeric_threshold_base // 2):
                skipped_lines += 1
                if skipped_lines > 20 and rows:
                    break
                continue
            row: list[float | None] = []
            try:
                for column_index in range(len(curve_names)):
                    token = tokens[column_index] if column_index < len(tokens) else ""
                    row.append(shared.parse_number(token, shared.DEFAULT_NULL_VALUE))
            except Exception as exc:
                if rows:
                    continue
                raise WellLogImportError(f"{path.name} TXT 数据解析失败：{exc}") from exc
            rows.append(row)

    if not rows:
        raise WellLogImportError(f"{path.name} 未解析到有效测井数据。")

    dataset = shared.WellLogData(
        well_name=_detect_well_name_from_text(lines, path.stem),
        curves=curve_names,
        data_rows=rows,
        units=units,
        metadata={"SOURCE": path.suffix.lower().lstrip(".").upper() or "TEXT"},
        null_value=shared.DEFAULT_NULL_VALUE,
        source_path=str(path),
        source_format=path.suffix.lower().lstrip(".") or "txt",
    )
    dataset.ensure_valid()
    return dataset


def _load_dataset_for_file(path: Path, text_options: WellLogTextImportOptions | dict | None = None):
    suffix = path.suffix.lower()
    if suffix == ".las":
        return _load_las_dataset(path)
    if suffix == ".wis":
        return _load_wis_dataset(path)
    if suffix in {".txt", ".csv", ".dat"}:
        return _load_text_dataset(path, text_options=text_options)
    if suffix in {".dlis", ".lis"}:
        return _load_dlis_or_lis_dataset(path)
    raise WellLogImportError(f"{path.name} 文件类型 {suffix or '[无扩展名]'} 暂不支持。")


def prepare_well_log_files(
    file_paths: list[str],
    project_well_lookup: dict[str, str],
    progress_callback=None,
    text_options_by_path: dict[str, dict] | None = None,
    cancel_callback=None,
) -> WellLogImportPreviewBatchResult:
    prepared: list[PreparedWellLogImport] = []
    failed_files: list[dict] = []
    total_files = max(len(file_paths), 1)

    for index, file_path in enumerate(file_paths, start=1):
        _raise_if_cancelled(cancel_callback)
        path = Path(file_path)
        if progress_callback is not None:
            base_progress = int(((index - 1) / total_files) * 100)
            progress_callback(base_progress, f"正在读取测井文件 {index}/{total_files}: {path.name}")
        try:
            resolved_text_options = _resolve_text_options_for_path(path, text_options_by_path)
            dataset = _load_dataset_for_file(path, text_options=resolved_text_options)
            _raise_if_cancelled(cancel_callback)
            matched_well_name, detected_well_name = _match_well_name(dataset, path, project_well_lookup)
            curve_names = [str(curve_name).strip() for curve_name in getattr(dataset, "curves", []) if str(curve_name).strip()]
            prepared.append(
                PreparedWellLogImport(
                    payload_template={
                        "name": path.stem,
                        "file_path": str(path),
                    },
                    matched_well_name=matched_well_name,
                    source_path=str(path),
                    source_format=str(getattr(dataset, "source_format", "") or "").strip(),
                    detected_well_name=detected_well_name,
                    curve_count=max(len(curve_names) - (1 if curve_names else 0), 0),
                    sample_count=int(len(getattr(dataset, "data_rows", []) or [])),
                    text_options=resolved_text_options.to_dict() if resolved_text_options is not None else None,
                )
            )
        except WellLogImportCancelledError:
            raise
        except Exception as exc:
            failed_files.append(
                {
                    "file_path": str(path),
                    "reason": str(exc).strip() or repr(exc),
                }
            )
        finally:
            if progress_callback is not None:
                progress = int((index / total_files) * 100)
                progress_callback(progress, f"已完成 {index}/{total_files}: {path.name}")

    return WellLogImportPreviewBatchResult(
        prepared=prepared,
        failed_files=failed_files,
    )


def build_well_log_preview(
    file_path: str,
    load_full_preview: bool = False,
    text_options: WellLogTextImportOptions | dict | None = None,
) -> dict:
    path = Path(str(file_path))
    max_lines = None if load_full_preview else PREVIEW_LINE_LIMIT
    preview_notice = ""
    resolved_text_options = _coerce_text_import_options(text_options)

    try:
        shared = _shared_log_formats()
        decoded_text = shared.decode_text_with_fallback(path.read_bytes(), path)
    except Exception:
        decoded_text = ""

    if decoded_text and _looks_like_text_preview(decoded_text):
        preview_text, is_truncated = _render_text_preview_with_line_numbers(decoded_text, max_lines)
        if resolved_text_options is not None and _is_text_source_suffix(path.suffix):
            preview_text = (
                "[当前TXT解析设置]\n"
                f"分隔符: {_delimiter_display_name(resolved_text_options.delimiter_mode, resolved_text_options.other_delimiter)}\n"
                f"曲线名所在行: {int(resolved_text_options.curve_name_line)}\n"
                f"数据起始行: {int(resolved_text_options.data_start_line)}\n\n"
                "[文件内容预览]\n"
                f"{preview_text}"
            )
        if is_truncated and max_lines is not None:
            preview_notice = f"当前仅显示前 {max_lines} 行，点击“继续加载完整预览”查看全文。"
        return {
            "preview_text": preview_text,
            "is_truncated": is_truncated,
            "preview_notice": preview_notice,
        }

    dataset = _load_dataset_for_file(path, text_options=resolved_text_options)
    preview_text, is_truncated = _render_dataset_preview(dataset, max_lines)
    if is_truncated and max_lines is not None:
        preview_notice = f"当前仅显示前 {max_lines} 个数据样本行，点击“继续加载完整预览”查看全部数据。"
    return {
        "preview_text": preview_text,
        "is_truncated": is_truncated,
        "preview_notice": preview_notice,
    }


def import_well_log_files(
    file_paths: list[str],
    project_well_lookup: dict[str, str],
    text_options_by_path: dict[str, dict] | None = None,
) -> WellLogImportBatchResult:
    preview_result = prepare_well_log_files(
        file_paths,
        project_well_lookup,
        text_options_by_path=text_options_by_path,
    )
    imported: list[ImportedWellLog] = []
    skipped_unmatched: list[dict] = []
    for prepared_item in preview_result.prepared:
        if not prepared_item.matched_well_name:
            skipped_unmatched.append(
                {
                    "file_path": str(prepared_item.source_path),
                    "detected_well_name": str(prepared_item.detected_well_name or "").strip(),
                }
            )
            continue
        imported.append(build_imported_well_log(prepared_item, prepared_item.matched_well_name))

    return WellLogImportBatchResult(
        imported=imported,
        skipped_unmatched=skipped_unmatched,
        failed_files=preview_result.failed_files,
    )


__all__ = [
    "ImportedWellLog",
    "PreparedWellLogImport",
    "WellLogImportBatchResult",
    "WellLogImportPreviewBatchResult",
    "WellLogImportCancelledError",
    "WellLogImportError",
    "WellLogTextImportOptions",
    "WELL_LOG_FILE_FILTER",
    "build_well_log_preview",
    "build_imported_well_log",
    "guess_well_log_text_options",
    "import_well_log_files",
    "prepare_well_log_files",
]
