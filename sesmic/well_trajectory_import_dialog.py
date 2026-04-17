#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
import re

import numpy as np

from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QComboBox, QDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton, QRadioButton, QSpinBox, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget


FIELD_OPTIONS: list[tuple[str, str]] = [
    ("well_name", "井号"),
    ("x", "X坐标"),
    ("y", "Y坐标"),
    ("md", "测深"),
    ("tvd", "垂深"),
    ("z", "Z坐标"),
    ("inclination", "井斜"),
    ("azimuth", "方位角"),
    ("kb", "补心海拔"),
    ("kb_height", "补心高"),
    ("sea_level", "地面海拔"),
    ("point_index", "点序号"),
    ("well_group", "井别"),
    ("well_alias", "井别名"),
    ("point_type", "点类型"),
    ("ignore", "忽略"),
]
REQUIRED_FIELDS = {"well_name"}
REQUIRED_FIELD_MARKER = " *"
RECORD_LEVEL_TEXT_FIELDS = {"well_group", "well_alias"}
RECORD_LEVEL_NUMERIC_FIELDS = {"kb", "kb_height", "sea_level"}
NUMERIC_FIELDS = {"x", "y", "md", "tvd", "z", "inclination", "azimuth", "kb", "kb_height", "sea_level", "point_index"}

CALCULATION_MODE_OPTIONS: list[tuple[str, str]] = [
    ("auto", "自动判断"),
    ("xy", "直接使用 X/Y 坐标"),
    ("md_inc_azi", "井口 + MD / 井斜 / 方位角"),
    ("md_tvd_azi", "井口 + MD / TVD / 方位角"),
    ("md_z_azi", "井口 + MD / Z / 方位角"),
]
CALCULATION_MODE_FIELD_SETS: dict[str, tuple[str, ...]] = {
    "xy": ("well_name", "x", "y"),
    "md_inc_azi": ("well_name", "md", "inclination", "azimuth"),
    "md_tvd_azi": ("well_name", "md", "tvd", "azimuth"),
    "md_z_azi": ("well_name", "md", "z", "azimuth"),
}
CALCULATION_MODE_HINTS = {
    "xy": "适用于文件已经提供每个轨迹点 X/Y 坐标。",
    "md_inc_azi": "适用于标准测斜数据，后台会结合井口坐标推算轨迹。",
    "md_tvd_azi": "适用于提供 MD/TVD/方位角的数据，后台会反算水平位移和井斜。",
    "md_z_azi": "适用于提供 MD/Z/方位角的数据，后台会优先结合补心海拔换算 TVD。",
}
FIELD_ALIASES = {
    "well_name": ("wellname", "well_name", "井号", "井名", "name"),
    "x": ("x", "xcoord", "coordx", "easting", "x坐标"),
    "y": ("y", "ycoord", "coordy", "northing", "y坐标"),
    "md": ("md", "measureddepth", "测深", "井深"),
    "tvd": ("tvd", "trueverticaldepth", "垂深"),
    "z": ("z", "zcoord", "z坐标", "elevation", "elev"),
    "inclination": ("inc", "incl", "inclination", "井斜"),
    "azimuth": ("azi", "azimuth", "方位角"),
    "kb": ("kb", "kb(m)", "补心海拔", "补心", "kellybushing"),
    "kb_height": ("kbheight", "kb_height", "补心高"),
    "sea_level": ("sealevel", "sea_level", "groundelevation", "groundelev", "groundlevel", "地面海拔", "海拔高度", "海拔"),
    "point_index": ("index", "seq", "order", "pointindex", "point_index", "点序号", "序号"),
    "well_group": ("wellgroup", "well_group", "井别", "井组"),
    "well_alias": ("wellalias", "well_alias", "井别名", "别名"),
    "point_type": ("pointtype", "point_type", "点类型", "类型"),
}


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


def _parse_text(file_path: str, mode: str, other: str = "") -> list[list[str]]:
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as source_file:
        rows = [[value.strip() for value in _split_line(line.rstrip("\n\r"), mode, other)] for line in source_file.read().splitlines()]
    max_columns = max((len(row) for row in rows), default=0)
    return [list(row) + [""] * max(0, max_columns - len(row)) for row in rows]


def _safe_float(value) -> float | None:
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _norm_header(value: str) -> str:
    return "".join(char.lower() for char in str(value).strip() if char.isalnum())


def _guess_field(header_value: str) -> str | None:
    normalized = _norm_header(header_value)
    if not normalized:
        return None
    for field_key, aliases in FIELD_ALIASES.items():
        if any(normalized == _norm_header(alias) for alias in aliases):
            return field_key
    return None


def _field_label(field_key: str) -> str:
    for option_key, option_label in FIELD_OPTIONS:
        if option_key == field_key:
            return option_label
    return field_key


def _menu_field_label(field_key: str) -> str:
    label = _field_label(field_key)
    return f"{label}{REQUIRED_FIELD_MARKER}" if field_key in REQUIRED_FIELDS else label


def _calculation_mode_label(mode_key: str) -> str:
    for option_key, option_label in CALCULATION_MODE_OPTIONS:
        if option_key == mode_key:
            return option_label
    return mode_key


def _normalize_well_name(value: str) -> str:
    return re.sub(r"\s+", "", str(value).strip()).upper()


def _point_has_numeric_fields(point: dict, field_keys: tuple[str, ...]) -> bool:
    return isinstance(point, dict) and all(_safe_float(point.get(field_key)) is not None for field_key in field_keys)


def _record_supports_mode(record: dict, mode_key: str) -> bool:
    points = record.get("points")
    required_fields = CALCULATION_MODE_FIELD_SETS.get(mode_key, ())
    if not str(record.get("well_name") or "").strip() or not isinstance(points, list) or not points or not required_fields:
        return False
    point_fields = tuple(field_key for field_key in required_fields if field_key != "well_name")
    return all(_point_has_numeric_fields(point, point_fields) for point in points if isinstance(point, dict))


def _supported_modes_for_record(record: dict) -> list[str]:
    return [mode_key for mode_key in ("xy", "md_inc_azi", "md_tvd_azi", "md_z_azi") if _record_supports_mode(record, mode_key)]


def _supported_modes_for_mapping(inverse_mapping: dict[str, int]) -> list[str]:
    mapped_fields = set(inverse_mapping.keys())
    return [mode_key for mode_key, required_fields in CALCULATION_MODE_FIELD_SETS.items() if set(required_fields).issubset(mapped_fields)]


def _detect_format(file_path: str) -> dict:
    preview_lines: list[str] = []
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as source_file:
        for line in source_file.read().splitlines():
            if line.strip():
                preview_lines.append(line.rstrip("\n\r"))
            if len(preview_lines) >= 20:
                break
    if not preview_lines:
        return {"delimiter_mode": "tab", "other_delimiter": "", "start_row": 2, "column_mapping": {}}

    best_mode = "tab"
    best_score: tuple[float, float, float, float] | None = None
    for priority, mode in enumerate(("tab", "comma", "semicolon", "space")):
        counts = [len(_split_line(line, mode, "")) for line in preview_lines]
        multi = [count for count in counts if count > 1]
        score = (float(len(multi)), float(np.median(np.asarray(multi, dtype=np.float64))) if multi else -1.0, float(-np.std(np.asarray(multi, dtype=np.float64))) if len(multi) > 1 else 0.0, float(-priority if mode != "space" else -10.0))
        if best_score is None or score > best_score:
            best_score = score
            best_mode = mode

    parsed_rows = _parse_text(file_path, best_mode, "")
    mapping: dict[int, str] = {}
    used: set[str] = set()
    for column_index, header_value in enumerate(parsed_rows[0] if parsed_rows else []):
        guessed_field = _guess_field(header_value)
        if guessed_field and guessed_field not in used and guessed_field != "ignore":
            mapping[column_index] = guessed_field
            used.add(guessed_field)
    return {"delimiter_mode": best_mode, "other_delimiter": "", "start_row": 2 if len(parsed_rows) >= 2 else 1, "column_mapping": mapping}


class WellTrajectoryImportDialog(QDialog):
    def __init__(self, file_path: str, default_name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.file_path = file_path
        self.detected_format = _detect_format(file_path)
        self.column_mapping = {int(k): str(v) for k, v in self.detected_format.get("column_mapping", {}).items()}
        self.parsed_rows: list[list[str]] = []
        self.preview_limit = 120

        self.setWindowTitle("数据导入")
        self.resize(1120, 720)

        root_layout = QVBoxLayout(self)
        top_box = QGroupBox("设置")
        top_layout = QGridLayout(top_box)
        top_layout.addWidget(QLabel("数据名称"), 0, 0)
        self.name_edit = QLineEdit(default_name)
        top_layout.addWidget(self.name_edit, 0, 1)
        top_layout.addWidget(QLabel("源文件"), 0, 2)
        self.file_label = QLabel(os.path.basename(file_path))
        self.file_label.setToolTip(file_path)
        top_layout.addWidget(self.file_label, 0, 3)
        root_layout.addWidget(top_box)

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
        center_layout.addWidget(side_box, 1)
        root_layout.addLayout(center_layout, 1)

        options_box = QGroupBox("导入控制")
        options_layout = QGridLayout(options_box)
        self.overwrite_radio = QRadioButton("覆盖")
        self.append_radio = QRadioButton("追加")
        self.append_radio.setChecked(True)
        options_layout.addWidget(self.overwrite_radio, 0, 0)
        options_layout.addWidget(self.append_radio, 0, 1)
        options_layout.addWidget(QLabel("分隔符"), 1, 0)
        self.tab_radio = QRadioButton("Tab")
        self.space_radio = QRadioButton("空格")
        self.comma_radio = QRadioButton("逗号")
        self.semicolon_radio = QRadioButton("分号")
        self.other_radio = QRadioButton("其他")
        self.other_delimiter_edit = QLineEdit()
        self.other_delimiter_edit.setMaximumWidth(80)
        options_layout.addWidget(self.tab_radio, 1, 1)
        options_layout.addWidget(self.space_radio, 1, 2)
        options_layout.addWidget(self.comma_radio, 1, 3)
        options_layout.addWidget(self.semicolon_radio, 1, 4)
        options_layout.addWidget(self.other_radio, 1, 5)
        options_layout.addWidget(self.other_delimiter_edit, 1, 6)
        options_layout.addWidget(QLabel("轨迹计算"), 2, 0)
        self.calculation_mode_combo = QComboBox()
        for mode_key, mode_label in CALCULATION_MODE_OPTIONS:
            self.calculation_mode_combo.addItem(mode_label, mode_key)
        options_layout.addWidget(self.calculation_mode_combo, 2, 1, 1, 4)
        options_layout.addWidget(QLabel("数据起始行"), 3, 0)
        self.start_row_spin = QSpinBox()
        self.start_row_spin.setRange(1, 100000)
        self.start_row_spin.setValue(int(self.detected_format.get("start_row", 2)))
        options_layout.addWidget(self.start_row_spin, 3, 1)
        self.import_button = QPushButton("导入")
        self.cancel_button = QPushButton("取消")
        options_layout.addWidget(self.import_button, 0, 5)
        options_layout.addWidget(self.cancel_button, 0, 6)
        root_layout.addWidget(options_box)

        {"tab": self.tab_radio, "space": self.space_radio, "comma": self.comma_radio, "semicolon": self.semicolon_radio}.get(str(self.detected_format.get("delimiter_mode", "tab")), self.tab_radio).setChecked(True)
        self.other_delimiter_edit.setText(str(self.detected_format.get("other_delimiter", "")))
        for button in (self.tab_radio, self.space_radio, self.comma_radio, self.semicolon_radio, self.other_radio):
            button.toggled.connect(self._refresh_preview)
            button.toggled.connect(self._update_other_delimiter_state)
        self.other_delimiter_edit.textChanged.connect(self._refresh_preview)
        self.start_row_spin.valueChanged.connect(self._refresh_preview)
        self.calculation_mode_combo.currentIndexChanged.connect(self._refresh_preview)
        self.import_button.clicked.connect(self._accept_import)
        self.cancel_button.clicked.connect(self.reject)
        self._update_other_delimiter_state()
        self._refresh_preview()

    def _current_mode(self) -> str:
        if self.space_radio.isChecked():
            return "space"
        if self.comma_radio.isChecked():
            return "comma"
        if self.semicolon_radio.isChecked():
            return "semicolon"
        if self.other_radio.isChecked():
            return "other"
        return "tab"

    def _current_calculation_mode(self) -> str:
        return str(self.calculation_mode_combo.currentData() or "auto")

    def _header_row_index(self) -> int:
        return max(0, int(self.start_row_spin.value()) - 2)

    def _update_other_delimiter_state(self) -> None:
        self.other_delimiter_edit.setEnabled(self.other_radio.isChecked())

    def _refresh_preview(self) -> None:
        try:
            self.parsed_rows = _parse_text(self.file_path, self._current_mode(), self.other_delimiter_edit.text())
        except Exception as exc:
            self.preview_table.setRowCount(0)
            self.preview_table.setColumnCount(0)
            self.mapping_status.setPlainText(f"无法读取文件:\n{exc}")
            return
        row_count = min(len(self.parsed_rows), self.preview_limit)
        column_count = max((len(row) for row in self.parsed_rows[:row_count]), default=0)
        header_row = self._header_row_index()
        normalized_mapping: dict[int, str] = {}
        used_fields: set[str] = set()
        for column_index, field_key in sorted(self.column_mapping.items()):
            if column_index < 0 or column_index >= column_count or field_key == "ignore" or field_key in used_fields:
                continue
            normalized_mapping[int(column_index)] = str(field_key)
            used_fields.add(str(field_key))
        self.column_mapping = normalized_mapping
        for column_index in range(column_count):
            if column_index in self.column_mapping:
                continue
            guess = _guess_field(self.parsed_rows[header_row][column_index] if header_row < len(self.parsed_rows) else "")
            if guess and guess not in used_fields and guess != "ignore":
                self.column_mapping[column_index] = guess
                used_fields.add(guess)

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
                header_item = self.preview_table.horizontalHeaderItem(column_index)
                if header_item is not None:
                    mapped = self.column_mapping.get(column_index)
                    header_item.setText(f"{column_index + 1}:{_field_label(mapped)}" if mapped else str(column_index + 1))
        self.preview_table.resizeColumnsToContents()
        self._update_status()

    def _update_status(self) -> None:
        calculation_mode = self._current_calculation_mode()
        lines = [
            f"数据名称: {self.name_edit.text().strip() or os.path.splitext(os.path.basename(self.file_path))[0]}",
            f"文件路径: {self.file_path}",
            f"分隔方式: {self._current_mode()}",
            f"数据起始行: {self.start_row_spin.value()}",
            f"轨迹计算: {_calculation_mode_label(calculation_mode)}",
            "",
            "当前字段映射:",
        ]
        inverse_mapping: dict[str, int] = {}
        for column_index, field_key in sorted(self.column_mapping.items()):
            inverse_mapping[field_key] = column_index
            lines.append(f"- 第 {column_index + 1} 列 -> {_field_label(field_key)}")

        mapping_modes = _supported_modes_for_mapping(inverse_mapping)
        lines.append("")
        if "well_name" not in inverse_mapping:
            lines.extend(["缺少必填字段:", "- 井号"])
        elif calculation_mode == "auto":
            if mapping_modes:
                lines.append("可识别的计算方式:")
                for mode_key in mapping_modes:
                    lines.append(f"- {_calculation_mode_label(mode_key)}")
            else:
                lines.extend(["当前映射还不足以计算轨迹，请至少满足以下任一组合:", "- 井号 + X + Y", "- 井号 + 测深 + 井斜 + 方位角", "- 井号 + 测深 + 垂深 + 方位角", "- 井号 + 测深 + Z坐标 + 方位角"])
        else:
            missing_fields = [_field_label(field_key) for field_key in CALCULATION_MODE_FIELD_SETS.get(calculation_mode, ()) if field_key not in inverse_mapping]
            if missing_fields:
                lines.extend(["当前计算方式缺少字段:", *[f"- {label}" for label in missing_fields]])
            else:
                lines.append("当前计算方式字段映射完整，可以导入。")
            lines.extend(["", f"说明: {CALCULATION_MODE_HINTS.get(calculation_mode, '')}"])

        try:
            _, metadata = self._build_import_rows()
            mode_summary = metadata.get("resolved_calculation_mode_counts", {})
            if isinstance(mode_summary, dict) and mode_summary:
                lines.extend(["", "井轨迹计算方式统计:"])
                for mode_key, mode_count in sorted(mode_summary.items()):
                    lines.append(f"- {_calculation_mode_label(str(mode_key))}: {int(mode_count)} 口井")
            lines.extend(["", "导入统计:", f"- 原始数据行: {int(metadata.get('raw_row_count', 0))}", f"- 轨迹数: {int(metadata.get('well_count', 0))}", f"- 轨迹点数: {int(metadata.get('point_count', 0))}", f"- 空白行: {int(metadata.get('skipped_empty_row_count', 0))}"])
        except Exception as exc:
            lines.extend(["", f"校验信息: {exc}"])
        self.mapping_status.setPlainText("\n".join(lines))

    def _show_mapping_menu(self, column: int, popup_point) -> None:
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
        self._refresh_preview()

    def _on_preview_cell_clicked(self, row: int, column: int) -> None:
        if row != self._header_row_index():
            return
        item = self.preview_table.item(row, column)
        if item is None:
            return
        self._show_mapping_menu(column, self.preview_table.viewport().mapToGlobal(self.preview_table.visualItemRect(item).bottomLeft()))

    def _on_preview_header_clicked(self, column: int) -> None:
        header = self.preview_table.horizontalHeader()
        self._show_mapping_menu(column, header.viewport().mapToGlobal(QPoint(header.sectionViewportPosition(column), header.height())))

    def _build_import_rows(self) -> tuple[list[dict], dict]:
        if not self.parsed_rows:
            raise ValueError("当前文件没有可导入的数据。")
        inverse_mapping = {field_key: column_index for column_index, field_key in self.column_mapping.items()}
        missing = [field_key for field_key in REQUIRED_FIELDS if field_key not in inverse_mapping]
        if missing:
            raise ValueError(f"缺少必填字段映射: {', '.join(_field_label(field_key) for field_key in missing)}")

        calculation_mode = self._current_calculation_mode()
        mapping_modes = _supported_modes_for_mapping(inverse_mapping)
        if calculation_mode == "auto":
            if not mapping_modes:
                raise ValueError("当前字段映射不足以判断轨迹计算方式。")
        else:
            missing_fields = [_field_label(field_key) for field_key in CALCULATION_MODE_FIELD_SETS.get(calculation_mode, ()) if field_key not in inverse_mapping]
            if missing_fields:
                raise ValueError(f"当前计算方式缺少字段: {', '.join(missing_fields)}")

        grouped: dict[str, dict] = {}
        skipped_empty_count = 0
        total_data_rows = 0
        start_index = max(0, int(self.start_row_spin.value()) - 1)
        mapped_columns = sorted({column_index for column_index in inverse_mapping.values() if column_index >= 0})

        for row_number, row_values in enumerate(self.parsed_rows[start_index:], start=start_index + 1):
            total_data_rows += 1
            if not any(column_index < len(row_values) and str(row_values[column_index]).strip() for column_index in mapped_columns):
                skipped_empty_count += 1
                continue
            well_name = str(row_values[inverse_mapping["well_name"]]).strip() if inverse_mapping["well_name"] < len(row_values) else ""
            if not well_name:
                raise ValueError(f"第 {row_number} 行井号为空。")

            record = grouped.setdefault(_normalize_well_name(well_name), {"well_name": well_name, "points": []})
            point: dict[str, object] = {"_row": int(row_number)}
            for field_key, column_index in inverse_mapping.items():
                if field_key == "well_name" or column_index >= len(row_values):
                    continue
                raw_text = str(row_values[column_index]).strip()
                if not raw_text:
                    continue
                if field_key in RECORD_LEVEL_TEXT_FIELDS:
                    if not record.get(field_key):
                        record[field_key] = raw_text
                elif field_key in RECORD_LEVEL_NUMERIC_FIELDS:
                    numeric_value = _safe_float(raw_text)
                    if numeric_value is None:
                        raise ValueError(f"第 {row_number} 行 {_field_label(field_key)} 不是有效数字。")
                    if record.get(field_key) is None:
                        record[field_key] = float(numeric_value)
                elif field_key in NUMERIC_FIELDS:
                    numeric_value = _safe_float(raw_text)
                    if numeric_value is None:
                        raise ValueError(f"第 {row_number} 行 {_field_label(field_key)} 不是有效数字。")
                    point[field_key] = float(numeric_value)
                else:
                    point[field_key] = raw_text
            record["points"].append(point)

        trajectories: list[dict] = []
        all_x_values: list[float] = []
        all_y_values: list[float] = []
        total_point_count = 0
        invalid_wells: list[str] = []
        resolved_mode_counts: dict[str, int] = {}
        for record in grouped.values():
            points = sorted(record["points"], key=lambda point: (0.0, float(point["point_index"]), float(point["_row"])) if "point_index" in point else (1.0, float(point["md"]), float(point["_row"])) if "md" in point else (2.0, float(point["_row"]), 0.0))
            clean_points = [{key: value for key, value in point.items() if key != "_row"} for point in points]
            if not clean_points:
                continue
            record_payload = {key: value for key, value in record.items() if key != "points"}
            record_payload["points"] = clean_points
            supported_modes = _supported_modes_for_record(record_payload)
            if calculation_mode == "auto":
                if not supported_modes:
                    invalid_wells.append(str(record.get("well_name") or ""))
                    continue
                resolved_mode = supported_modes[0]
            else:
                if calculation_mode not in supported_modes:
                    invalid_wells.append(str(record.get("well_name") or ""))
                    continue
                resolved_mode = calculation_mode
            total_point_count += len(clean_points)
            resolved_mode_counts[resolved_mode] = resolved_mode_counts.get(resolved_mode, 0) + 1
            xy_points = [(float(point["x"]), float(point["y"])) for point in clean_points if "x" in point and "y" in point]
            all_x_values.extend(x_value for x_value, _ in xy_points)
            all_y_values.extend(y_value for _, y_value in xy_points)
            trajectory = {"well_name": str(record.get("well_name") or "").strip(), "point_count": int(len(clean_points)), "points": clean_points, "calculation_mode": resolved_mode}
            if xy_points:
                trajectory["x"] = float(xy_points[0][0])
                trajectory["y"] = float(xy_points[0][1])
            for field_key in sorted(RECORD_LEVEL_NUMERIC_FIELDS | RECORD_LEVEL_TEXT_FIELDS):
                value = record.get(field_key)
                if value is None:
                    continue
                if field_key in RECORD_LEVEL_NUMERIC_FIELDS:
                    numeric_value = _safe_float(value)
                    if numeric_value is not None:
                        trajectory[field_key] = float(numeric_value)
                else:
                    text_value = str(value).strip()
                    if text_value:
                        trajectory[field_key] = text_value
            trajectories.append(trajectory)

        if invalid_wells:
            preview_names = "、".join(name for name in invalid_wells[:6] if name)
            if len(invalid_wells) > 6:
                preview_names = f"{preview_names} 等 {len(invalid_wells)} 口井"
            raise ValueError(f"以下井的字段组合不足以计算轨迹: {preview_names or len(invalid_wells)}")
        if not trajectories:
            raise ValueError("没有解析出可导入的井轨迹记录。")

        metadata = {
            "well_count": int(len(trajectories)),
            "point_count": int(total_point_count),
            "raw_row_count": int(total_data_rows),
            "skipped_empty_row_count": int(skipped_empty_count),
            "x_min": float(min(all_x_values)) if all_x_values else 0.0,
            "x_max": float(max(all_x_values)) if all_x_values else 0.0,
            "y_min": float(min(all_y_values)) if all_y_values else 0.0,
            "y_max": float(max(all_y_values)) if all_y_values else 0.0,
            "trajectory_calculation_mode": calculation_mode,
            "resolved_calculation_mode_counts": dict(resolved_mode_counts),
            "columns_json": json.dumps({"column_mapping": {str(column): field for column, field in self.column_mapping.items()}, "delimiter_mode": self._current_mode(), "other_delimiter": self.other_delimiter_edit.text(), "start_row": int(self.start_row_spin.value()), "trajectory_calculation_mode": calculation_mode}, ensure_ascii=False),
            "trajectories_json": json.dumps(trajectories, ensure_ascii=False),
            "notes": _merge_import_notes("", import_type="well_trajectory", delimiter_mode=self._current_mode(), other_delimiter=self.other_delimiter_edit.text(), start_row=int(self.start_row_spin.value()), mapped_fields={str(column): field for column, field in self.column_mapping.items()}, raw_row_count=int(total_data_rows), point_count=int(total_point_count), skipped_empty_row_count=int(skipped_empty_count), trajectory_calculation_mode=calculation_mode, resolved_calculation_mode_counts=dict(resolved_mode_counts)),
        }
        return trajectories, metadata

    def get_import_payload(self) -> dict | None:
        try:
            _, metadata = self._build_import_rows()
        except Exception:
            return None
        return {"name": self.name_edit.text().strip() or os.path.splitext(os.path.basename(self.file_path))[0], "file_path": self.file_path, "mode": "overwrite" if self.overwrite_radio.isChecked() else "append", **metadata}

    def _accept_import(self) -> None:
        try:
            records, metadata = self._build_import_rows()
        except Exception as exc:
            QMessageBox.warning(self, "导入校验失败", str(exc))
            return
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "提示", "请输入井轨迹数据名称。")
            return
        self.mapping_status.append("")
        self.mapping_status.append(f"即将导入 {len(records)} 条井轨迹，累计 {int(metadata.get('point_count', 0))} 个轨迹点。")
        self.accept()


__all__ = ["WellTrajectoryImportDialog"]
