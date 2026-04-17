#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import math
import os

import numpy as np
import segyio

from PyQt6.QtCore import QObject, QPoint, QRect, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QRadioButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


SAMPLE_FORMAT_LABELS = {
    1: "4字节IBM浮点类型",
    2: "4字节整型",
    3: "2字节整型",
    5: "4字节IEEE浮点类型",
    8: "1字节整型",
}

FIELD_FORMAT_OPTIONS = ["SHORT", "INT", "IBM_FLOAT", "IEEE_FLOAT"]


def _decode_text_header(segy_file) -> str:
    raw = bytes(segy_file.text[0])
    for encoding in ("ascii", "utf-8", "cp500", "cp037", "latin1"):
        try:
            text = raw.decode(encoding, errors="replace")
            lines = [text[i * 80:(i + 1) * 80].rstrip() for i in range(40)]
            return "\n".join(lines)
        except Exception:
            continue
    return "(无法解析文本头)"


def _auto_detect_line_fields(headers: list[dict]) -> tuple[int | None, int | None]:
    inline_candidates = [189, 9, 5, 221]
    crossline_candidates = [193, 21, 197, 25]
    best_pair = None
    best_score = -1.0

    for inline_field in inline_candidates:
        inline_values = [int(h.get(inline_field, 0)) for h in headers]
        inline_unique = set(inline_values)
        if len(inline_unique) <= 1:
            continue

        for crossline_field in crossline_candidates:
            if crossline_field == inline_field:
                continue
            crossline_values = [int(h.get(crossline_field, 0)) for h in headers]
            crossline_unique = set(crossline_values)
            if len(crossline_unique) <= 1:
                continue

            grid_size = len(inline_unique) * len(crossline_unique)
            if grid_size <= 0:
                continue
            pair_unique = len(set(zip(inline_values, crossline_values)))
            fill_ratio = pair_unique / grid_size
            sample_ratio = pair_unique / max(1, len(headers))
            score = 0.75 * fill_ratio + 0.25 * sample_ratio
            if score > best_score:
                best_score = score
                best_pair = (inline_field, crossline_field)

    if best_pair is None:
        return None, None
    return best_pair


def _pick_coordinate_field(segy_file, headers: list[dict], candidates: list[int]) -> int | None:
    for field in candidates:
        try:
            values = np.asarray(segy_file.attributes(field)[:], dtype=np.float64)
        except Exception:
            values = np.asarray([float(h.get(field, 0)) for h in headers], dtype=np.float64)
        if np.unique(values).size > 1:
            return field
    return None


def _read_trace_values(segy_file, field: int | None, trace_count: int) -> np.ndarray:
    if field is None:
        return np.zeros(trace_count, dtype=np.float64)
    try:
        return np.asarray(segy_file.attributes(field)[:], dtype=np.float64)
    except Exception:
        values = np.zeros(trace_count, dtype=np.float64)
        for idx in range(trace_count):
            values[idx] = float(segy_file.header[idx].get(field, 0))
        return values


def _read_first_header_value(segy_file, field: int | None, default: float = 0.0) -> float:
    if field is None:
        return default
    try:
        return float(segy_file.header[0].get(field, default))
    except Exception:
        return default


def _apply_coordinate_scalar(values: np.ndarray, scalar_value: float) -> np.ndarray:
    if scalar_value == 0:
        return values
    if scalar_value > 0:
        return values * scalar_value
    return values / abs(scalar_value)


def _median_positive_step(values: np.ndarray) -> float:
    if values.size < 2:
        return float("nan")
    unique_values = np.unique(values.astype(np.int64))
    if unique_values.size < 2:
        return float("nan")
    diffs = np.diff(unique_values)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return float("nan")
    return float(np.median(diffs))


def _nearest_corner(
    inline_values: np.ndarray,
    crossline_values: np.ndarray,
    x_values: np.ndarray,
    y_values: np.ndarray,
    inline_target: float,
    crossline_target: float,
) -> tuple[int, int, float, float]:
    distances = np.abs(inline_values - inline_target) + np.abs(crossline_values - crossline_target)
    index = int(np.argmin(distances))
    return (
        int(inline_values[index]),
        int(crossline_values[index]),
        float(x_values[index]),
        float(y_values[index]),
    )


def _format_number(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NaN"
    if float(value).is_integer():
        return str(int(round(value)))
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def _safe_int(text: str, default: int | None = None) -> int | None:
    try:
        return int(text.strip())
    except Exception:
        return default


def _field_format_name(field: int | None, default_name: str = "INT") -> str:
    if field in {17, 71, 109}:
        return "SHORT"
    return default_name


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def _estimate_spacing(
    primary_values: np.ndarray,
    secondary_values: np.ndarray,
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> float:
    if primary_values.size == 0:
        return float("nan")

    paired = np.column_stack((primary_values, secondary_values, x_values, y_values))
    order = np.lexsort((paired[:, 1], paired[:, 0]))
    sorted_rows = paired[order]

    distances: list[float] = []
    for idx in range(1, sorted_rows.shape[0]):
        prev_row = sorted_rows[idx - 1]
        current_row = sorted_rows[idx]
        if current_row[0] == prev_row[0] and current_row[1] != prev_row[1]:
            distances.append(_distance((prev_row[2], prev_row[3]), (current_row[2], current_row[3])))
    if not distances:
        return float("nan")
    return float(np.median(distances))


def _pick_coordinate_field_from_headers(headers: list[dict], candidates: list[int]) -> int | None:
    for field in candidates:
        values = np.asarray([float(h.get(field, 0)) for h in headers], dtype=np.float64)
        if np.unique(values).size > 1:
            return field
    return None


def _emit_progress(progress_callback, value: int, message: str) -> None:
    if progress_callback is not None:
        progress_callback(int(max(0, min(100, value))), message)


def _read_headers_chunked(
    segy_file,
    scan_count: int,
    progress_callback=None,
    start_progress: int = 0,
    end_progress: int = 100,
    status_text: str = "",
) -> list[dict]:
    if scan_count <= 0:
        _emit_progress(progress_callback, end_progress, status_text)
        return []

    headers: list[dict] = []
    chunk_size = max(64, min(512, scan_count // 20 if scan_count > 20 else scan_count))
    for start in range(0, scan_count, max(1, chunk_size)):
        end = min(start + max(1, chunk_size), scan_count)
        headers.extend(dict(segy_file.header[idx]) for idx in range(start, end))
        ratio = end / scan_count
        progress = start_progress + int((end_progress - start_progress) * ratio)
        _emit_progress(progress_callback, progress, status_text)
    return headers


def _read_trace_values_chunked(
    segy_file,
    field: int | None,
    trace_count: int,
    progress_callback=None,
    start_progress: int = 0,
    end_progress: int = 100,
    status_text: str = "",
) -> np.ndarray:
    if field is None:
        _emit_progress(progress_callback, end_progress, status_text)
        return np.zeros(trace_count, dtype=np.float64)

    values = np.zeros(trace_count, dtype=np.float64)
    if trace_count <= 0:
        _emit_progress(progress_callback, end_progress, status_text)
        return values

    chunk_size = max(2048, min(25000, trace_count // 40 if trace_count > 40 else trace_count))
    chunk_size = max(1, chunk_size)
    try:
        attributes = segy_file.attributes(field)
        for start in range(0, trace_count, chunk_size):
            end = min(start + chunk_size, trace_count)
            values[start:end] = np.asarray(attributes[start:end], dtype=np.float64)
            ratio = end / trace_count
            progress = start_progress + int((end_progress - start_progress) * ratio)
            _emit_progress(progress_callback, progress, status_text)
    except Exception:
        for start in range(0, trace_count, chunk_size):
            end = min(start + chunk_size, trace_count)
            for idx in range(start, end):
                values[idx] = float(segy_file.header[idx].get(field, 0))
            ratio = end / trace_count
            progress = start_progress + int((end_progress - start_progress) * ratio)
            _emit_progress(progress_callback, progress, status_text)
    return values


def _scan_segy_file(
    file_path: str,
    base_result: dict,
    field_preferences: dict[str, int | None],
    max_scan_headers: int,
    progress_callback=None,
) -> dict:
    _emit_progress(progress_callback, 2, "打开SEGY文件")
    with segyio.open(file_path, "r", ignore_geometry=True) as segy_file:
        trace_count = int(base_result["trace_count"])
        scan_count = min(max_scan_headers, trace_count)

        headers = _read_headers_chunked(
            segy_file,
            scan_count,
            progress_callback=progress_callback,
            start_progress=6,
            end_progress=22,
            status_text="读取道头样本",
        )

        _emit_progress(progress_callback, 28, "识别测网字段")
        auto_inline_field, auto_crossline_field = _auto_detect_line_fields(headers)
        auto_x_field = _pick_coordinate_field_from_headers(headers, [73, 181, 77])
        auto_y_field = _pick_coordinate_field_from_headers(headers, [77, 185, 73])

        inline_field = field_preferences.get("line_field") or auto_inline_field or 189
        crossline_field = field_preferences.get("trace_field") or auto_crossline_field or 193
        x_field = field_preferences.get("x_field") or auto_x_field or 181
        y_field = field_preferences.get("y_field") or auto_y_field or 185
        coord_scalar_field = field_preferences.get("coord_scalar_field") or 71

        inline_values = _read_trace_values_chunked(
            segy_file,
            inline_field,
            trace_count,
            progress_callback=progress_callback,
            start_progress=32,
            end_progress=48,
            status_text="读取线号",
        )
        crossline_values = _read_trace_values_chunked(
            segy_file,
            crossline_field,
            trace_count,
            progress_callback=progress_callback,
            start_progress=48,
            end_progress=64,
            status_text="读取道号",
        )
        x_values = _read_trace_values_chunked(
            segy_file,
            x_field,
            trace_count,
            progress_callback=progress_callback,
            start_progress=64,
            end_progress=78,
            status_text="读取X坐标",
        )
        y_values = _read_trace_values_chunked(
            segy_file,
            y_field,
            trace_count,
            progress_callback=progress_callback,
            start_progress=78,
            end_progress=92,
            status_text="读取Y坐标",
        )
        coord_scalar_values = _read_trace_values_chunked(
            segy_file,
            coord_scalar_field,
            trace_count,
            progress_callback=progress_callback,
            start_progress=92,
            end_progress=96,
            status_text="读取坐标比例",
        )

    _emit_progress(progress_callback, 97, "计算测网参数")
    coord_scalar = float(coord_scalar_values[0]) if coord_scalar_values.size > 0 else 1.0
    if coord_scalar == 0:
        coord_scalar = 1.0

    x_scaled = _apply_coordinate_scalar(x_values, coord_scalar)
    y_scaled = _apply_coordinate_scalar(y_values, coord_scalar)

    inline_min = int(np.min(inline_values)) if inline_values.size else 0
    inline_max = int(np.max(inline_values)) if inline_values.size else 0
    crossline_min = int(np.min(crossline_values)) if crossline_values.size else 0
    crossline_max = int(np.max(crossline_values)) if crossline_values.size else 0

    p1 = _nearest_corner(inline_values, crossline_values, x_scaled, y_scaled, inline_min, crossline_min)
    p2 = _nearest_corner(inline_values, crossline_values, x_scaled, y_scaled, inline_min, crossline_max)
    p3 = _nearest_corner(inline_values, crossline_values, x_scaled, y_scaled, inline_max, crossline_max)

    unique_inline = np.unique(inline_values.astype(np.int64))
    line_counts = [int(np.sum(inline_values == inline_no)) for inline_no in unique_inline[: min(unique_inline.size, 500)]]

    line_increment = _median_positive_step(inline_values)
    trace_increment = _median_positive_step(crossline_values)
    trace_spacing = _estimate_spacing(inline_values, crossline_values, x_scaled, y_scaled)
    line_spacing = _estimate_spacing(crossline_values, inline_values, x_scaled, y_scaled)

    info_text = "\n".join(
        [
            f"文件: {file_path}",
            f"总道数: {base_result['trace_count']}",
            f"采样点数: {base_result['sample_count']}",
            f"采样率(ms): {_format_number(base_result['sample_interval_ms'])}",
            f"起始时间(ms): {_format_number(base_result['start_time_ms'])}",
            f"结束时间(ms): {_format_number(base_result['end_time_ms'])}",
            f"线号位置: {inline_field}",
            f"道号位置: {crossline_field}",
            f"X坐标位置: {x_field}",
            f"Y坐标位置: {y_field}",
            f"坐标比例位置: {coord_scalar_field}",
            f"数据格式: {base_result['save_type_label']}",
            "",
            "文本头:",
            base_result["text_header"],
        ]
    )

    _emit_progress(progress_callback, 100, "扫描完成")
    return {
        **base_result,
        "inline_field": int(inline_field or 0),
        "inline_format": _field_format_name(inline_field, "INT"),
        "crossline_field": int(crossline_field or 0),
        "crossline_format": _field_format_name(crossline_field, "INT"),
        "x_field": int(x_field or 0),
        "x_format": _field_format_name(x_field, "INT"),
        "y_field": int(y_field or 0),
        "y_format": _field_format_name(y_field, "INT"),
        "coord_scalar_field": int(coord_scalar_field or 0),
        "coord_scalar_format": "SHORT",
        "coord_scalar": coord_scalar,
        "inline_min": inline_min,
        "inline_max": inline_max,
        "crossline_min": crossline_min,
        "crossline_max": crossline_max,
        "line_spacing": line_spacing,
        "trace_spacing": trace_spacing,
        "line_increment": line_increment,
        "trace_increment": trace_increment,
        "total_lines": int(unique_inline.size),
        "traces_per_line": int(np.median(line_counts)) if line_counts else 0,
        "corners": [p1, p2, p3],
        "info_text": info_text,
    }


class HeaderScanWorker(QObject):
    progressChanged = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        file_path: str,
        base_result: dict,
        field_preferences: dict[str, int | None],
        max_scan_headers: int,
    ):
        super().__init__()
        self.file_path = file_path
        self.base_result = dict(base_result)
        self.field_preferences = dict(field_preferences)
        self.max_scan_headers = int(max_scan_headers)

    @pyqtSlot()
    def run(self) -> None:
        try:
            result = _scan_segy_file(
                self.file_path,
                self.base_result,
                self.field_preferences,
                self.max_scan_headers,
                progress_callback=self._report_progress,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.finished.emit(result)

    def _report_progress(self, value: int, message: str) -> None:
        self.progressChanged.emit(int(value), message)


class RangeBar(QWidget):
    rangeChanged = pyqtSignal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(22)
        self.setMouseTracking(True)
        self.minimum = 0
        self.maximum = 100
        self.lower_value = 0
        self.upper_value = 100
        self._active_handle: str | None = None

    def set_bounds(self, minimum: int, maximum: int) -> None:
        self.minimum = int(minimum)
        self.maximum = int(max(maximum, minimum))
        self.set_values(self.lower_value, self.upper_value, emit_signal=False)
        self.update()

    def set_values(self, lower_value: int, upper_value: int, emit_signal: bool = True) -> None:
        lower = max(self.minimum, min(int(lower_value), self.maximum))
        upper = max(self.minimum, min(int(upper_value), self.maximum))
        if lower > upper:
            lower, upper = upper, lower
        changed = lower != self.lower_value or upper != self.upper_value
        self.lower_value = lower
        self.upper_value = upper
        self.update()
        if emit_signal and changed:
            self.rangeChanged.emit(self.lower_value, self.upper_value)

    def _track_rect(self) -> QRect:
        return self.rect().adjusted(10, 8, -10, -8)

    def _value_to_x(self, value: int) -> int:
        track = self._track_rect()
        if self.maximum <= self.minimum:
            return track.left()
        ratio = (value - self.minimum) / (self.maximum - self.minimum)
        return int(track.left() + ratio * track.width())

    def _x_to_value(self, x_pos: int) -> int:
        track = self._track_rect()
        if self.maximum <= self.minimum or track.width() <= 0:
            return self.minimum
        ratio = (x_pos - track.left()) / track.width()
        ratio = max(0.0, min(1.0, ratio))
        return int(round(self.minimum + ratio * (self.maximum - self.minimum)))

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = self._track_rect()

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#e7d8f4"))
        painter.drawRoundedRect(track, 5, 5)

        selected_left = self._value_to_x(self.lower_value)
        selected_right = self._value_to_x(self.upper_value)
        selected_rect = QRect(selected_left, track.top(), max(4, selected_right - selected_left), track.height())
        painter.setBrush(QColor("#cfe6ff"))
        painter.drawRoundedRect(selected_rect, 5, 5)

        painter.setPen(QPen(QColor("#b68ad8"), 1))
        painter.drawLine(track.left(), track.center().y(), track.right(), track.center().y())

        for value in (self.lower_value, self.upper_value):
            handle_x = self._value_to_x(value)
            handle_rect = QRect(handle_x - 4, track.top() - 3, 8, track.height() + 6)
            painter.setBrush(QColor("#ffffff"))
            painter.setPen(QPen(QColor("#8db3d3"), 1))
            painter.drawRoundedRect(handle_rect, 3, 3)

    def mousePressEvent(self, event) -> None:
        x_pos = int(event.position().x())
        lower_x = self._value_to_x(self.lower_value)
        upper_x = self._value_to_x(self.upper_value)
        self._active_handle = "lower" if abs(x_pos - lower_x) <= abs(x_pos - upper_x) else "upper"
        self._update_from_x(x_pos)

    def mouseMoveEvent(self, event) -> None:
        if self._active_handle is None:
            return
        self._update_from_x(int(event.position().x()))

    def mouseReleaseEvent(self, event) -> None:
        del event
        self._active_handle = None

    def _update_from_x(self, x_pos: int) -> None:
        value = self._x_to_value(x_pos)
        if self._active_handle == "lower":
            self.set_values(value, self.upper_value)
        elif self._active_handle == "upper":
            self.set_values(self.lower_value, value)


class RangeSelectorWidget(QWidget):
    rangeChanged = pyqtSignal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.left_spin = QSpinBox()
        self.left_spin.setRange(-2_000_000_000, 2_000_000_000)
        self.left_spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self.left_spin.setFixedWidth(70)

        self.bar = RangeBar()

        self.right_spin = QSpinBox()
        self.right_spin.setRange(-2_000_000_000, 2_000_000_000)
        self.right_spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self.right_spin.setFixedWidth(70)

        layout.addWidget(self.left_spin)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.right_spin)

        self.left_spin.valueChanged.connect(self._spin_changed)
        self.right_spin.valueChanged.connect(self._spin_changed)
        self.bar.rangeChanged.connect(self._bar_changed)

    def set_limits(self, minimum: int, maximum: int) -> None:
        minimum = int(minimum)
        maximum = int(max(maximum, minimum))
        for spin in (self.left_spin, self.right_spin):
            spin.blockSignals(True)
            spin.setRange(minimum, maximum)
            spin.blockSignals(False)
        self.bar.set_bounds(minimum, maximum)

    def set_values(self, lower_value: int, upper_value: int) -> None:
        lower = int(min(lower_value, upper_value))
        upper = int(max(lower_value, upper_value))
        self.left_spin.blockSignals(True)
        self.right_spin.blockSignals(True)
        self.left_spin.setValue(lower)
        self.right_spin.setValue(upper)
        self.left_spin.blockSignals(False)
        self.right_spin.blockSignals(False)
        self.bar.set_values(lower, upper, emit_signal=False)

    def values(self) -> tuple[int, int]:
        return int(self.left_spin.value()), int(self.right_spin.value())

    def _spin_changed(self) -> None:
        lower, upper = self.values()
        if lower > upper:
            sender = self.sender()
            if sender is self.left_spin:
                upper = lower
                self.right_spin.blockSignals(True)
                self.right_spin.setValue(upper)
                self.right_spin.blockSignals(False)
            else:
                lower = upper
                self.left_spin.blockSignals(True)
                self.left_spin.setValue(lower)
                self.left_spin.blockSignals(False)
        self.bar.set_values(lower, upper, emit_signal=False)
        self.rangeChanged.emit(lower, upper)

    def _bar_changed(self, lower_value: int, upper_value: int) -> None:
        self.left_spin.blockSignals(True)
        self.right_spin.blockSignals(True)
        self.left_spin.setValue(lower_value)
        self.right_spin.setValue(upper_value)
        self.left_spin.blockSignals(False)
        self.right_spin.blockSignals(False)
        self.rangeChanged.emit(lower_value, upper_value)


class SurveyPreviewWidget(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(240, 150)
        self._corners: list[tuple[float, float]] = []

    def set_corners(self, corners: list[tuple[float, float]]) -> None:
        self._corners = corners
        self.update()

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setPen(QPen(QColor("#bfd4e6"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if len(self._corners) < 3:
            return

        plot_rect = self.rect().adjusted(18, 18, -18, -18)
        xs = [point[0] for point in self._corners]
        ys = [point[1] for point in self._corners]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        def project(point: tuple[float, float]) -> QPoint:
            if max_x == min_x:
                norm_x = 0.5
            else:
                norm_x = (point[0] - min_x) / (max_x - min_x)
            if max_y == min_y:
                norm_y = 0.5
            else:
                norm_y = (point[1] - min_y) / (max_y - min_y)
            draw_x = plot_rect.left() + norm_x * plot_rect.width()
            draw_y = plot_rect.bottom() - norm_y * plot_rect.height()
            return QPoint(int(draw_x), int(draw_y))

        points = [project(point) for point in self._corners]
        painter.setPen(QPen(QColor("#ff0000"), 2))
        painter.setBrush(QColor("#56d6d0"))
        painter.drawPolygon(*points)

        for label, point in zip(("P1", "P2", "P3"), points):
            painter.drawText(point.x() + 4, point.y() - 4, label)

        arrow_base = QPoint(plot_rect.right() - 20, plot_rect.bottom() - 10)
        painter.drawLine(arrow_base, QPoint(arrow_base.x(), arrow_base.y() - 24))
        painter.drawLine(arrow_base.x(), arrow_base.y() - 24, arrow_base.x() - 4, arrow_base.y() - 18)
        painter.drawLine(arrow_base.x(), arrow_base.y() - 24, arrow_base.x() + 4, arrow_base.y() - 18)
        painter.drawText(arrow_base.x() - 8, arrow_base.y() - 28, "N")


class SegyImportDialog(QDialog):
    MAX_SCAN_HEADERS = 4000

    def __init__(self, project_name: str = "", parent=None):
        super().__init__(parent)
        self.project_name = project_name
        self.header_result: dict | None = None
        self.scan_result: dict | None = None
        self.import_payload: dict | None = None
        self._scan_thread: QThread | None = None
        self._scan_worker: HeaderScanWorker | None = None
        self._loading_result = False
        self._manual_overrides: dict[str, bool] = {
            "sample_interval": False,
            "start_time": False,
            "line_field": False,
            "trace_field": False,
            "x_field": False,
            "y_field": False,
            "coord_scalar": False,
        }

        self.setWindowTitle("地震体导入")
        self.resize(1126, 690)
        self._apply_style()
        self._build_ui()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QDialog {
                background: #dff1ff;
                color: #2f3e4e;
            }
            QGroupBox {
                background: #edf8ff;
                border: 1px solid #b9d5e6;
                margin-top: 12px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 2px 6px;
                background: #cfe4f3;
                color: #3c5062;
            }
            QTabWidget::pane {
                border: 1px solid #bfd4e6;
                background: #edf8ff;
            }
            QTabBar::tab {
                min-width: 88px;
                padding: 6px 16px;
                background: #dbe8f6;
                border: 1px solid #bfd4e6;
                border-bottom: none;
            }
            QTabBar::tab:selected {
                background: #edf8ff;
            }
            QLineEdit, QComboBox, QSpinBox, QTextEdit, QTableWidget {
                background: #ffffff;
                border: 1px solid #8eb3cf;
                selection-background-color: #b6ddff;
            }
            QProgressBar {
                background: #f6ecff;
                border: 1px solid #d2b4e8;
                text-align: center;
                color: #4a6072;
            }
            QProgressBar::chunk {
                background: #d6b8f2;
            }
            QPushButton {
                background: #d9efff;
                border: 1px solid #79a9c7;
                min-height: 24px;
                padding: 2px 10px;
            }
            QPushButton:hover {
                background: #c9e7ff;
            }
            QLabel {
                background: transparent;
            }
            QHeaderView::section {
                background: #d3e7f4;
                border: 1px solid #bdd2e2;
                padding: 3px;
            }
            """
        )

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(10, 8, 10, 10)
        root_layout.setSpacing(8)

        file_label = QLabel("选择文件")
        root_layout.addWidget(file_label)

        file_row = QHBoxLayout()
        file_row.setContentsMargins(0, 0, 0, 0)
        file_row.setSpacing(6)
        self.file_path_edit = QLineEdit()
        self.browse_button = QPushButton("...")
        self.browse_button.setFixedWidth(36)
        self.browse_button.clicked.connect(self.browse_file)
        file_row.addWidget(self.file_path_edit, 1)
        file_row.addWidget(self.browse_button)
        root_layout.addLayout(file_row)

        self.tab_widget = QTabWidget()
        self.load_tab = QWidget()
        self.info_tab = QWidget()
        self.tab_widget.addTab(self.load_tab, "SEGY加载")
        self.tab_widget.addTab(self.info_tab, "SEGY信息")
        root_layout.addWidget(self.tab_widget, 1)

        self._build_load_tab()
        self._build_info_tab()

    def _build_load_tab(self) -> None:
        layout = QHBoxLayout(self.load_tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        left_layout.addWidget(self._build_trace_group())
        left_layout.addWidget(self._build_grid_group())
        left_layout.addWidget(self._build_corner_group())

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)
        right_layout.addWidget(self._build_import_group())
        right_layout.addStretch(1)

        layout.addWidget(left_panel, 9)
        layout.addWidget(right_panel, 10)

    def _build_trace_group(self) -> QGroupBox:
        group = QGroupBox("道头信息")
        grid = QGridLayout(group)
        grid.setContentsMargins(12, 12, 12, 10)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        grid.addWidget(QLabel(""), 0, 0)
        grid.addWidget(self._center_label("位置"), 0, 1)
        grid.addWidget(self._center_label("字段格式"), 0, 2)
        grid.addWidget(self._center_label("值"), 0, 3)

        self.sample_interval_position_edit = QLineEdit("17")
        self.sample_interval_format_combo = self._create_format_combo("SHORT")
        self.sample_interval_value_edit = self._readonly_edit()
        self.sample_interval_edit_toggle = QCheckBox("编辑")
        self.sample_interval_edit_toggle.toggled.connect(
            lambda checked: self._toggle_field_editing(
                checked,
                self.sample_interval_position_edit,
                self.sample_interval_format_combo,
                "sample_interval",
            )
        )
        self._add_field_row(
            grid,
            1,
            "采样率(ms):",
            self.sample_interval_position_edit,
            self.sample_interval_format_combo,
            self.sample_interval_value_edit,
            self.sample_interval_edit_toggle,
        )

        self.start_time_position_edit = QLineEdit("109")
        self.start_time_format_combo = self._create_format_combo("SHORT")
        self.start_time_value_edit = self._readonly_edit()
        self.start_time_edit_toggle = QCheckBox("编辑")
        self.start_time_edit_toggle.toggled.connect(
            lambda checked: self._toggle_field_editing(
                checked,
                self.start_time_position_edit,
                self.start_time_format_combo,
                "start_time",
            )
        )
        self._add_field_row(
            grid,
            2,
            "起始时间(ms):",
            self.start_time_position_edit,
            self.start_time_format_combo,
            self.start_time_value_edit,
            self.start_time_edit_toggle,
        )

        self._toggle_field_editing(False, self.sample_interval_position_edit, self.sample_interval_format_combo, "sample_interval")
        self._toggle_field_editing(False, self.start_time_position_edit, self.start_time_format_combo, "start_time")
        grid.addWidget(QLabel("同名处理"), 9, 0)
        mode_widget = QWidget()
        mode_layout = QHBoxLayout(mode_widget)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.setSpacing(8)
        self.overwrite_radio = QRadioButton("覆盖")
        self.append_radio = QRadioButton("追加")
        self.append_radio.setChecked(True)
        mode_layout.addWidget(self.overwrite_radio)
        mode_layout.addWidget(self.append_radio)
        mode_layout.addStretch(1)
        grid.addWidget(mode_widget, 9, 1, 1, 2)
        return group

    def _build_grid_group(self) -> QGroupBox:
        group = QGroupBox("地震网参数")
        grid = QGridLayout(group)
        grid.setContentsMargins(12, 12, 12, 10)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)

        grid.addWidget(QLabel(""), 0, 0)
        grid.addWidget(self._center_label("位置"), 0, 1)
        grid.addWidget(self._center_label("字段格式"), 0, 2)
        grid.addWidget(self._center_label("值"), 0, 3)

        self.header_position_edits: dict[str, QLineEdit] = {}
        self.header_format_combos: dict[str, QComboBox] = {}
        self.header_value_edits: dict[str, QLineEdit] = {}

        rows = [
            ("line_field", 1, "线号位置:", "9", "INT"),
            ("trace_field", 2, "道号位置:", "21", "INT"),
            ("x_field", 3, "X坐标位置:", "73", "INT"),
            ("y_field", 4, "Y坐标位置:", "77", "INT"),
            ("coord_scalar", 5, "坐标比例位置:", "71", "SHORT"),
        ]
        for key, row, label, default_pos, default_format in rows:
            position_edit = QLineEdit(default_pos)
            format_combo = self._create_format_combo(default_format)
            value_edit = self._readonly_edit()
            self.header_position_edits[key] = position_edit
            self.header_format_combos[key] = format_combo
            self.header_value_edits[key] = value_edit

            edit_toggle = None
            if key == "coord_scalar":
                edit_toggle = QCheckBox("编辑")
                edit_toggle.toggled.connect(
                    lambda checked, edit=position_edit, combo=format_combo: self._toggle_field_editing(
                        checked,
                        edit,
                        combo,
                        "coord_scalar",
                    )
                )
                self._toggle_field_editing(False, position_edit, format_combo, "coord_scalar")
            else:
                self._connect_manual_override(position_edit, format_combo, key)

            self._add_field_row(grid, row, label, position_edit, format_combo, value_edit, edit_toggle)

        self.scan_progress_bar = QProgressBar()
        self.scan_progress_bar.setRange(0, 100)
        self.scan_progress_bar.setValue(0)
        self.scan_progress_bar.setFormat("等待扫描")
        self.scan_progress_bar.setTextVisible(True)
        self.scan_progress_bar.setFixedHeight(28)
        self.scan_button = QPushButton("扫描道头")
        self.scan_button.setFixedWidth(88)
        self.scan_button.clicked.connect(self.scan_headers)
        grid.addWidget(self.scan_progress_bar, 6, 0, 1, 4)
        grid.addWidget(self.scan_button, 6, 4)
        return group

    def _build_corner_group(self) -> QGroupBox:
        group = QGroupBox("地震测网信息")
        layout = QGridLayout(group)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(8)

        self.corner_table = QTableWidget(3, 4)
        self.corner_table.setHorizontalHeaderLabels(["线号", "道号", "X坐标", "Y坐标"])
        self.corner_table.setVerticalHeaderLabels(["首线起点(P1):", "首线终点(P2):", "末线终点(P3):"])
        self.corner_table.verticalHeader().setDefaultSectionSize(28)
        self.corner_table.horizontalHeader().setStretchLastSection(True)
        self.corner_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.corner_table.setFixedHeight(116)
        layout.addWidget(self.corner_table, 0, 0, 1, 2)

        self.preview_update_button = QPushButton("更新预览")
        self.preview_update_button.setFixedWidth(88)
        self.preview_update_button.clicked.connect(self.update_preview_from_table)
        layout.addWidget(self.preview_update_button, 1, 1, alignment=Qt.AlignmentFlag.AlignRight)

        self.metric_edits: dict[str, QLineEdit] = {}
        metric_panel = QWidget()
        metric_grid = QGridLayout(metric_panel)
        metric_grid.setContentsMargins(0, 0, 0, 0)
        metric_grid.setHorizontalSpacing(6)
        metric_grid.setVerticalSpacing(4)
        metric_rows = [
            ("line_spacing", "线间距:"),
            ("trace_spacing", "道间距:"),
            ("line_increment", "线号增量:"),
            ("trace_increment", "道号增量:"),
            ("total_lines", "总线数:"),
            ("traces_per_line", "每线道数:"),
        ]
        for row, (key, label) in enumerate(metric_rows):
            metric_grid.addWidget(QLabel(label), row, 0)
            edit = self._readonly_edit()
            edit.setFixedWidth(120)
            self.metric_edits[key] = edit
            metric_grid.addWidget(edit, row, 1)
        layout.addWidget(metric_panel, 2, 0, alignment=Qt.AlignmentFlag.AlignTop)

        self.survey_preview = SurveyPreviewWidget()
        layout.addWidget(self.survey_preview, 2, 1)
        return group

    def _build_import_group(self) -> QGroupBox:
        group = QGroupBox("导入")
        grid = QGridLayout(group)
        grid.setContentsMargins(12, 12, 12, 12)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(12)

        self.name_edit = QLineEdit()
        grid.addWidget(QLabel("属性名:"), 0, 0)
        grid.addWidget(self.name_edit, 0, 1, 1, 3)

        self.inline_range_selector = RangeSelectorWidget()
        self.crossline_range_selector = RangeSelectorWidget()
        self.time_range_selector = RangeSelectorWidget()

        grid.addWidget(QLabel("导入线范围:"), 1, 0)
        grid.addWidget(self.inline_range_selector, 1, 1, 1, 3)
        grid.addWidget(QLabel("导入道范围:"), 2, 0)
        grid.addWidget(self.crossline_range_selector, 2, 1, 1, 3)
        grid.addWidget(QLabel("导入时间范围:"), 3, 0)
        grid.addWidget(self.time_range_selector, 3, 1, 1, 3)

        self.save_type_combo = QComboBox()
        self.save_type_combo.addItems(
            [
                "4字节IBM浮点类型",
                "4字节整型",
                "2字节整型",
                "4字节IEEE浮点类型",
                "1字节整型",
                "属性体",
            ]
        )
        grid.addWidget(QLabel("保存数据类型:"), 4, 0)
        grid.addWidget(self.save_type_combo, 4, 1, 1, 3)

        self.invalid_value_edit = QLineEdit("-9999")
        grid.addWidget(QLabel("无效值:"), 5, 0)
        grid.addWidget(self.invalid_value_edit, 5, 1, 1, 3)

        self.new_survey_radio = QRadioButton("新建测网导入")
        self.existing_survey_radio = QRadioButton("已有测网导入")
        self.new_survey_radio.setChecked(True)
        survey_group = QButtonGroup(self)
        survey_group.addButton(self.new_survey_radio)
        survey_group.addButton(self.existing_survey_radio)

        self.new_survey_name_edit = QLineEdit()
        self.existing_survey_combo = QComboBox()
        self.existing_survey_combo.addItem("请选择已有测网")
        self.existing_survey_combo.setEnabled(False)
        self.existing_survey_radio.toggled.connect(self.existing_survey_combo.setEnabled)
        self.existing_survey_radio.toggled.connect(lambda checked: self.new_survey_name_edit.setEnabled(not checked))

        grid.addWidget(self.new_survey_radio, 6, 0)
        grid.addWidget(self.new_survey_name_edit, 6, 1, 1, 3)
        grid.addWidget(self.existing_survey_radio, 7, 0)
        grid.addWidget(self.existing_survey_combo, 7, 1, 1, 3)

        self.time_domain_radio = QRadioButton("时间域")
        self.depth_domain_radio = QRadioButton("深度域")
        self.time_domain_radio.setChecked(True)
        domain_group = QButtonGroup(self)
        domain_group.addButton(self.time_domain_radio)
        domain_group.addButton(self.depth_domain_radio)

        grid.addWidget(QLabel("数据域:"), 8, 0)
        grid.addWidget(self.time_domain_radio, 8, 1)
        grid.addWidget(self.depth_domain_radio, 8, 2)

        self.import_btn = QPushButton("导入")
        self.import_btn.setFixedWidth(80)
        self.import_btn.clicked.connect(self.confirm_import)
        grid.addWidget(self.import_btn, 8, 3, alignment=Qt.AlignmentFlag.AlignRight)
        return group

    def _build_info_tab(self) -> None:
        layout = QVBoxLayout(self.info_tab)
        layout.setContentsMargins(8, 8, 8, 8)
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        layout.addWidget(self.info_text)

    def _readonly_edit(self) -> QLineEdit:
        edit = QLineEdit()
        edit.setReadOnly(True)
        return edit

    def _center_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return label

    def _create_format_combo(self, current_text: str) -> QComboBox:
        combo = QComboBox()
        combo.addItems(FIELD_FORMAT_OPTIONS)
        combo.setCurrentText(current_text)
        return combo

    def _add_field_row(
        self,
        layout: QGridLayout,
        row: int,
        label_text: str,
        position_edit: QLineEdit,
        format_combo: QComboBox,
        value_edit: QLineEdit,
        edit_checkbox: QCheckBox | None,
    ) -> None:
        layout.addWidget(QLabel(label_text), row, 0)
        layout.addWidget(position_edit, row, 1)
        layout.addWidget(format_combo, row, 2)
        layout.addWidget(value_edit, row, 3)
        if edit_checkbox is not None:
            layout.addWidget(edit_checkbox, row, 4)

    def _toggle_field_editing(
        self,
        checked: bool,
        position_edit: QLineEdit,
        format_combo: QComboBox,
        override_key: str,
    ) -> None:
        position_edit.setReadOnly(not checked)
        format_combo.setEnabled(checked)
        if checked:
            self._manual_overrides[override_key] = True

    def _connect_manual_override(self, position_edit: QLineEdit, format_combo: QComboBox, key: str) -> None:
        position_edit.editingFinished.connect(lambda item_key=key: self._mark_manual_override(item_key))
        format_combo.currentTextChanged.connect(lambda _text, item_key=key: self._mark_manual_override(item_key))

    def _mark_manual_override(self, key: str) -> None:
        if self._loading_result:
            return
        self._manual_overrides[key] = True

    def _snapshot_scan_preferences(self) -> dict[str, int | None]:
        def field_value(key: str, default: int | None = None) -> int | None:
            return _safe_int(self.header_position_edits[key].text(), default)

        return {
            "line_field": field_value("line_field") if self._manual_overrides.get("line_field") else None,
            "trace_field": field_value("trace_field") if self._manual_overrides.get("trace_field") else None,
            "x_field": field_value("x_field") if self._manual_overrides.get("x_field") else None,
            "y_field": field_value("y_field") if self._manual_overrides.get("y_field") else None,
            "coord_scalar_field": field_value("coord_scalar", 71),
        }

    def _set_scan_ui_busy(self, busy: bool) -> None:
        self.scan_button.setEnabled(not busy)
        self.scan_button.setText("扫描中..." if busy else "扫描道头")
        self.import_btn.setEnabled(not busy)
        self.browse_button.setEnabled(not busy)
        self.file_path_edit.setEnabled(not busy)

    def _update_scan_progress(self, value: int, message: str) -> None:
        self.scan_progress_bar.setValue(int(max(0, min(100, value))))
        if message:
            self.scan_progress_bar.setFormat(f"{message} %p%")
        else:
            self.scan_progress_bar.setFormat("%p%")

    def _reset_scan_progress(self, message: str = "等待扫描") -> None:
        self.scan_progress_bar.setValue(0)
        self.scan_progress_bar.setFormat(message)

    def _cleanup_scan_thread(self) -> None:
        self._scan_thread = None
        self._scan_worker = None

    def _on_scan_finished(self, result: dict) -> None:
        self.scan_result = result
        self._populate_from_scan(result)
        self._update_scan_progress(100, "扫描完成")
        self._set_scan_ui_busy(False)
        self.tab_widget.setCurrentWidget(self.load_tab)

    def _on_scan_failed(self, message: str) -> None:
        self._set_scan_ui_busy(False)
        self._reset_scan_progress("扫描失败")
        QMessageBox.critical(self, "错误", f"扫描 SEGY 文件失败:\n{message}")

    def browse_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择SEGY文件",
            "",
            "SEGY Files (*.sgy *.segy);;All Files (*.*)",
        )
        if not file_path:
            return
        self.file_path_edit.setText(file_path)
        self.preload_file_header()

    def preload_file_header(self) -> None:
        file_path = self.file_path_edit.text().strip()
        if not file_path:
            QMessageBox.information(self, "提示", "请先选择 SEGY 文件。")
            return

        try:
            result = self._read_basic_header(file_path)
        except Exception as exc:
            QMessageBox.critical(self, "错误", f"预读 SEGY 文件头失败:\n{exc}")
            return

        self.header_result = result
        self.scan_result = None
        self.import_payload = None
        self._reset_scan_progress("等待扫描")
        self._populate_from_header(result)
        self.tab_widget.setCurrentWidget(self.load_tab)

    def scan_headers(self) -> None:
        if self._scan_thread is not None:
            return

        file_path = self.file_path_edit.text().strip()
        if not file_path:
            QMessageBox.information(self, "提示", "请先选择 SEGY 文件。")
            return

        try:
            header_result = self.header_result
            if header_result is None or header_result.get("file_path") != file_path:
                header_result = self._read_basic_header(file_path)
                self.header_result = header_result
        except Exception as exc:
            QMessageBox.critical(self, "错误", f"扫描 SEGY 文件失败:\n{exc}")
            return

        self.scan_result = None
        self.import_payload = None
        self._set_scan_ui_busy(True)
        self._update_scan_progress(0, "准备扫描")

        self._scan_thread = QThread(self)
        self._scan_worker = HeaderScanWorker(
            file_path=file_path,
            base_result=header_result,
            field_preferences=self._snapshot_scan_preferences(),
            max_scan_headers=self.MAX_SCAN_HEADERS,
        )
        self._scan_worker.moveToThread(self._scan_thread)

        self._scan_thread.started.connect(self._scan_worker.run)
        self._scan_worker.progressChanged.connect(self._update_scan_progress)
        self._scan_worker.finished.connect(self._on_scan_finished)
        self._scan_worker.failed.connect(self._on_scan_failed)
        self._scan_worker.finished.connect(self._scan_thread.quit)
        self._scan_worker.failed.connect(self._scan_thread.quit)
        self._scan_worker.finished.connect(self._scan_worker.deleteLater)
        self._scan_worker.failed.connect(self._scan_worker.deleteLater)
        self._scan_thread.finished.connect(self._scan_thread.deleteLater)
        self._scan_thread.finished.connect(self._cleanup_scan_thread)
        self._scan_thread.start()

    def _preferred_field(self, key: str, auto_detected: int | None) -> int | None:
        if self._manual_overrides.get(key):
            manual_value = _safe_int(self.header_position_edits[key].text())
            if manual_value is not None:
                return manual_value
        return auto_detected

    def _read_basic_header(self, file_path: str) -> dict:
        with segyio.open(file_path, "r", ignore_geometry=True) as segy_file:
            trace_count = len(segy_file.trace)
            sample_count = int(segy_file.samples.size)
            sample_values = np.asarray(segy_file.samples[:], dtype=np.float64)

            sample_interval_position = _safe_int(self.sample_interval_position_edit.text(), 17) or 17
            start_time_position = _safe_int(self.start_time_position_edit.text(), 109) or 109

            sample_interval_ms = float(segy_file.bin.get(segyio.BinField.Interval, 0)) / 1000.0
            if sample_interval_ms == 0 and sample_values.size >= 2:
                sample_interval_ms = float(sample_values[1] - sample_values[0])

            start_time_from_header = _read_first_header_value(segy_file, start_time_position, 0.0)
            start_time_ms = start_time_from_header if start_time_from_header != 0 else (float(sample_values[0]) if sample_values.size else 0.0)
            end_time_ms = float(sample_values[-1]) if sample_values.size else start_time_ms

            format_code = int(segy_file.bin.get(segyio.BinField.Format, 0))
            save_type_label = SAMPLE_FORMAT_LABELS.get(format_code, "4字节IBM浮点类型")
            text_header = _decode_text_header(segy_file)

        info_text = "\n".join(
            [
                f"文件: {file_path}",
                f"总道数: {trace_count}",
                f"采样点数: {sample_count}",
                f"采样率(ms): {_format_number(sample_interval_ms)}",
                f"起始时间(ms): {_format_number(start_time_ms)}",
                f"结束时间(ms): {_format_number(end_time_ms)}",
                f"数据格式: {save_type_label}",
                "",
                "文本头:",
                text_header,
            ]
        )

        return {
            "file_path": file_path,
            "name": os.path.splitext(os.path.basename(file_path))[0],
            "trace_count": trace_count,
            "sample_count": sample_count,
            "sample_interval_position": sample_interval_position,
            "sample_interval_format": "SHORT",
            "sample_interval_value": sample_interval_ms,
            "start_time_position": start_time_position,
            "start_time_format": "SHORT",
            "start_time_value": start_time_ms,
            "sample_interval_ms": sample_interval_ms,
            "start_time_ms": start_time_ms,
            "end_time_ms": end_time_ms,
            "save_type_label": save_type_label,
            "text_header": text_header,
            "info_text": info_text,
        }

    def _clear_scan_specific_ui(self) -> None:
        for value_edit in self.header_value_edits.values():
            value_edit.clear()
        self.corner_table.clearContents()
        for edit in self.metric_edits.values():
            edit.clear()
        self.inline_range_selector.set_limits(0, 0)
        self.inline_range_selector.set_values(0, 0)
        self.crossline_range_selector.set_limits(0, 0)
        self.crossline_range_selector.set_values(0, 0)
        self.survey_preview.set_corners([])

    def _populate_from_header(self, result: dict) -> None:
        self._loading_result = True
        try:
            self.name_edit.setText(result["name"])
            self.new_survey_name_edit.setText(result["name"])

            self.sample_interval_position_edit.setText(str(result["sample_interval_position"]))
            self.sample_interval_format_combo.setCurrentText(result["sample_interval_format"])
            self.sample_interval_value_edit.setText(_format_number(result["sample_interval_value"]))

            self.start_time_position_edit.setText(str(result["start_time_position"]))
            self.start_time_format_combo.setCurrentText(result["start_time_format"])
            self.start_time_value_edit.setText(_format_number(result["start_time_value"]))

            combo_index = self.save_type_combo.findText(result["save_type_label"])
            if combo_index >= 0:
                self.save_type_combo.setCurrentIndex(combo_index)

            default_fields = {
                "line_field": ("9", "INT"),
                "trace_field": ("21", "INT"),
                "x_field": ("73", "INT"),
                "y_field": ("77", "INT"),
                "coord_scalar": ("71", "SHORT"),
            }
            for key, (position_text, format_text) in default_fields.items():
                if not self._manual_overrides.get(key):
                    self.header_position_edits[key].setText(position_text)
                    self.header_format_combos[key].setCurrentText(format_text)

            self._clear_scan_specific_ui()

            time_min = int(round(result["start_time_ms"]))
            time_max = int(round(result["end_time_ms"]))
            self.time_range_selector.set_limits(time_min, max(time_max, time_min))
            self.time_range_selector.set_values(time_min, max(time_max, time_min))

            self.info_text.setPlainText(result["info_text"])
        finally:
            self._loading_result = False

    def _scan_file(self, file_path: str) -> dict:
        base_result = self.header_result if self.header_result and self.header_result.get("file_path") == file_path else self._read_basic_header(file_path)
        return _scan_segy_file(
            file_path,
            base_result,
            self._snapshot_scan_preferences(),
            self.MAX_SCAN_HEADERS,
        )

    def _populate_from_scan(self, result: dict) -> None:
        self._loading_result = True
        try:
            self.name_edit.setText(result["name"])
            self.new_survey_name_edit.setText(result["name"])

            self.sample_interval_position_edit.setText(str(result["sample_interval_position"]))
            self.sample_interval_format_combo.setCurrentText(result["sample_interval_format"])
            self.sample_interval_value_edit.setText(_format_number(result["sample_interval_value"]))

            self.start_time_position_edit.setText(str(result["start_time_position"]))
            self.start_time_format_combo.setCurrentText(result["start_time_format"])
            self.start_time_value_edit.setText(_format_number(result["start_time_value"]))

            field_rows = {
                "line_field": ("inline_field", "inline_format", "inline_min"),
                "trace_field": ("crossline_field", "crossline_format", "crossline_min"),
                "x_field": ("x_field", "x_format", None),
                "y_field": ("y_field", "y_format", None),
                "coord_scalar": ("coord_scalar_field", "coord_scalar_format", "coord_scalar"),
            }
            for key, (field_key, format_key, preview_key) in field_rows.items():
                self.header_position_edits[key].setText(str(result[field_key]))
                self.header_format_combos[key].setCurrentText(result[format_key])
                if preview_key is None:
                    preview_value = result["corners"][0][2] if key == "x_field" else result["corners"][0][3]
                else:
                    preview_value = result[preview_key]
                self.header_value_edits[key].setText(_format_number(float(preview_value)))

            line_min = int(result["inline_min"])
            line_max = int(result["inline_max"])
            trace_min = int(result["crossline_min"])
            trace_max = int(result["crossline_max"])
            time_min = int(round(result["start_time_ms"]))
            time_max = int(round(result["end_time_ms"]))

            self.inline_range_selector.set_limits(line_min, line_max)
            self.inline_range_selector.set_values(line_min, line_max)
            self.crossline_range_selector.set_limits(trace_min, trace_max)
            self.crossline_range_selector.set_values(trace_min, trace_max)
            self.time_range_selector.set_limits(time_min, max(time_max, time_min))
            self.time_range_selector.set_values(time_min, max(time_max, time_min))

            combo_index = self.save_type_combo.findText(result["save_type_label"])
            if combo_index >= 0:
                self.save_type_combo.setCurrentIndex(combo_index)

            for row, corner in enumerate(result["corners"]):
                for col, value in enumerate(corner):
                    item = QTableWidgetItem(_format_number(float(value)) if col >= 2 else str(int(value)))
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.corner_table.setItem(row, col, item)

            self.metric_edits["line_spacing"].setText(_format_number(result["line_spacing"]))
            self.metric_edits["trace_spacing"].setText(_format_number(result["trace_spacing"]))
            self.metric_edits["line_increment"].setText(_format_number(result["line_increment"]))
            self.metric_edits["trace_increment"].setText(_format_number(result["trace_increment"]))
            self.metric_edits["total_lines"].setText(str(result["total_lines"]))
            self.metric_edits["traces_per_line"].setText(str(result["traces_per_line"]))

            self.update_preview_from_table()
            self.info_text.setPlainText(result["info_text"])
        finally:
            self._loading_result = False

    def update_preview_from_table(self) -> None:
        corners: list[tuple[float, float]] = []
        for row in range(3):
            x_item = self.corner_table.item(row, 2)
            y_item = self.corner_table.item(row, 3)
            if x_item is None or y_item is None:
                continue
            try:
                corners.append((float(x_item.text()), float(y_item.text())))
            except ValueError:
                continue
        self.survey_preview.set_corners(corners)

    def confirm_import(self) -> None:
        if self.scan_result is None:
            QMessageBox.information(self, "提示", "请先扫描 SEGY 文件。")
            return

        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请输入属性名。")
            return

        inline_min, inline_max = self.inline_range_selector.values()
        crossline_min, crossline_max = self.crossline_range_selector.values()
        time_min_ms, time_max_ms = self.time_range_selector.values()

        survey_name = (
            self.new_survey_name_edit.text().strip()
            if self.new_survey_radio.isChecked()
            else self.existing_survey_combo.currentText().strip()
        )

        notes_payload = {
            "save_type": self.save_type_combo.currentText(),
            "invalid_value": self.invalid_value_edit.text().strip(),
            "domain": "time" if self.time_domain_radio.isChecked() else "depth",
            "survey_mode": "new" if self.new_survey_radio.isChecked() else "existing",
            "survey_name": survey_name,
            "sample_interval_position": self.sample_interval_position_edit.text().strip(),
            "start_time_position": self.start_time_position_edit.text().strip(),
            "inline_field": self.header_position_edits["line_field"].text().strip(),
            "crossline_field": self.header_position_edits["trace_field"].text().strip(),
            "x_field": self.header_position_edits["x_field"].text().strip(),
            "y_field": self.header_position_edits["y_field"].text().strip(),
            "coord_scalar_field": self.header_position_edits["coord_scalar"].text().strip(),
            "trace_count": self.scan_result["trace_count"],
            "sample_count": self.scan_result["sample_count"],
            "line_spacing": self.metric_edits["line_spacing"].text().strip(),
            "trace_spacing": self.metric_edits["trace_spacing"].text().strip(),
            "line_increment": self.metric_edits["line_increment"].text().strip(),
            "trace_increment": self.metric_edits["trace_increment"].text().strip(),
            "total_lines": self.metric_edits["total_lines"].text().strip(),
            "traces_per_line": self.metric_edits["traces_per_line"].text().strip(),
        }

        self.import_payload = {
            "name": name,
            "file_path": self.scan_result["file_path"],
            "mode": "overwrite" if self.overwrite_radio.isChecked() else "append",
            "inline_min": int(min(inline_min, inline_max)),
            "inline_max": int(max(inline_min, inline_max)),
            "crossline_min": int(min(crossline_min, crossline_max)),
            "crossline_max": int(max(crossline_min, crossline_max)),
            "time_min_ms": float(min(time_min_ms, time_max_ms)),
            "time_max_ms": float(max(time_min_ms, time_max_ms)),
            "sample_interval_ms": float(self.scan_result["sample_interval_ms"]),
            "notes": json.dumps(notes_payload, ensure_ascii=False),
        }
        self.accept()

    def closeEvent(self, event) -> None:
        if self._scan_thread is not None:
            QMessageBox.information(self, "提示", "正在扫描道头，请等待扫描完成后再关闭窗口。")
            event.ignore()
            return
        super().closeEvent(event)

    def get_import_payload(self) -> dict | None:
        return self.import_payload
