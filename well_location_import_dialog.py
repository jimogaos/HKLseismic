#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
import re

import numpy as np

from PyQt6.QtCore import QPoint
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


WELL_LOCATION_TEMPLATE_FILE = "well_location_templates.json"

WELL_LOCATION_FIELD_OPTIONS: list[tuple[str, str]] = [
    ("well_name", "井号"),
    ("x", "井口横坐标"),
    ("y", "井口纵坐标"),
    ("kb", "补心海拔"),
    ("max_md", "完钻井深"),
    ("completion_md", "完井垂深"),
    ("bottom_hole_x", "井底横坐标"),
    ("bottom_hole_y", "井底纵坐标"),
    ("well_type", "井型代码"),
    ("well_group", "井别代码"),
    ("unit_name", "单位名称"),
    ("kb_height", "补心高"),
    ("well_alias", "井号别名"),
    ("completion_layer", "完钻层位"),
    ("sea_level", "海拔高度"),
    ("block_name", "单元名称"),
    ("latitude", "纬度"),
    ("design_md", "设计井深"),
    ("longitude", "经度"),
    ("field_name", "油田名称"),
    ("coordinate_type", "坐标类型"),
    ("status", "可用"),
    ("spud_date", "开钻日期"),
    ("completion_date", "完钻日期"),
    ("build_point", "造斜点"),
    ("target_point", "入靶点"),
    ("geologic_location", "地理位置"),
    ("structure_location", "构造位置"),
    ("ignore", "取消选制"),
]

WELL_LOCATION_REQUIRED_FIELDS = {"well_name", "x", "y"}
REQUIRED_FIELD_MARKER = " \N{TRIANGULAR FLAG ON POST}"

WELL_LOCATION_NUMERIC_FIELDS = {
    "x",
    "y",
    "kb",
    "max_md",
    "completion_md",
    "bottom_hole_x",
    "bottom_hole_y",
    "kb_height",
    "sea_level",
    "latitude",
    "design_md",
    "longitude",
    "build_point",
    "target_point",
}

WELL_LOCATION_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "well_name": ("wellname", "well_name", "井名", "井号", "井", "name"),
    "x": ("x", "x(m)", "x坐标", "东坐标", "井口横坐标", "井口x", "easting"),
    "y": ("y", "y(m)", "y坐标", "北坐标", "井口纵坐标", "井口y", "northing"),
    "kb": ("kb", "kb(m)", "补心海拔", "补心", "kellybushing"),
    "max_md": ("maxmd", "maxmd(m)", "md", "md(m)", "max_md", "井深", "完钻井深", "measureddepth"),
    "completion_md": ("completionmd", "completionmd(m)", "完井垂深", "完井深度", "垂深", "tvd"),
    "bottom_hole_x": ("bottomholex", "bottom_hole_x", "井底横坐标", "井底x"),
    "bottom_hole_y": ("bottomholey", "bottom_hole_y", "井底纵坐标", "井底y"),
    "well_type": ("welltype", "井型代码", "井型"),
    "well_group": ("wellgroup", "井别代码", "井别"),
    "unit_name": ("unitname", "单位名称", "单位"),
    "kb_height": ("kbheight", "补心高"),
    "well_alias": ("wellalias", "井号别名", "别名"),
    "completion_layer": ("completionlayer", "完钻层位"),
    "sea_level": ("sealevel", "海拔高度", "海拔"),
    "block_name": ("block", "blockname", "单元名称", "区块"),
    "latitude": ("lat", "latitude", "纬度"),
    "design_md": ("designmd", "设计井深"),
    "longitude": ("lon", "lng", "longitude", "经度"),
    "field_name": ("field", "fieldname", "油田名称", "油田"),
    "coordinate_type": ("coordinatetype", "坐标类型"),
    "status": ("status", "可用", "启用"),
    "spud_date": ("spuddate", "开钻日期"),
    "completion_date": ("completiondate", "完钻日期"),
    "build_point": ("buildpoint", "造斜点"),
    "target_point": ("targetpoint", "入靶点"),
    "geologic_location": ("geologiclocation", "地理位置"),
    "structure_location": ("structurelocation", "构造位置"),
}


def _merge_import_notes(notes_json: str, **extra_values) -> str:
    try:
        notes_payload = json.loads(notes_json) if notes_json else {}
        if not isinstance(notes_payload, dict):
            notes_payload = {"raw_notes": notes_payload}
    except Exception:
        notes_payload = {"raw_notes": notes_json}
    notes_payload.update(extra_values)
    return json.dumps(notes_payload, ensure_ascii=False)


def _well_location_template_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), WELL_LOCATION_TEMPLATE_FILE)


def _load_well_location_templates() -> dict[str, dict]:
    template_path = _well_location_template_path()
    if not os.path.isfile(template_path):
        return {}
    try:
        with open(template_path, "r", encoding="utf-8") as template_file:
            payload = json.load(template_file)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _save_well_location_templates(templates: dict[str, dict]) -> None:
    template_path = _well_location_template_path()
    with open(template_path, "w", encoding="utf-8") as template_file:
        json.dump(templates, template_file, ensure_ascii=False, indent=2)


def _normalize_well_location_header(value: str) -> str:
    return "".join(char.lower() for char in str(value).strip() if char.isalnum())


def _guess_well_location_field(header_value: str) -> str | None:
    normalized_header = _normalize_well_location_header(header_value)
    if not normalized_header:
        return None
    for field_key, aliases in WELL_LOCATION_FIELD_ALIASES.items():
        for alias in aliases:
            if normalized_header == _normalize_well_location_header(alias):
                return field_key
    return None


def _split_delimited_line(line: str, delimiter_mode: str, other_delimiter: str = "") -> list[str]:
    if delimiter_mode == "tab":
        return line.split("\t")
    if delimiter_mode == "comma":
        return line.split(",")
    if delimiter_mode == "semicolon":
        return line.split(";")
    if delimiter_mode == "other":
        return line.split(other_delimiter) if other_delimiter else [line]
    stripped = line.strip()
    return re.split(r"\s+", stripped) if stripped else [""]


def _parse_delimited_text(file_path: str, delimiter_mode: str, other_delimiter: str = "") -> list[list[str]]:
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as source_file:
        raw_lines = source_file.read().splitlines()

    parsed_rows: list[list[str]] = []
    for raw_line in raw_lines:
        line = raw_line.rstrip("\n\r")
        values = _split_delimited_line(line, delimiter_mode, other_delimiter)
        parsed_rows.append([value.strip() for value in values])

    max_columns = max((len(row) for row in parsed_rows), default=0)
    normalized_rows: list[list[str]] = []
    for row in parsed_rows:
        padded_row = list(row) + [""] * max(0, max_columns - len(row))
        normalized_rows.append(padded_row)
    return normalized_rows


def _safe_float(value: str) -> float | None:
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_well_name(value: str) -> str:
    return re.sub(r"\s+", "", str(value).strip()).upper()


def _detect_delimited_text_format(file_path: str) -> dict:
    with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as source_file:
        raw_lines = [line.rstrip("\n\r") for line in source_file.read().splitlines()]

    non_empty_lines = [line for line in raw_lines if line.strip()]
    preview_lines = non_empty_lines[:20]
    if not preview_lines:
        return {
            "delimiter_mode": "tab",
            "other_delimiter": "",
            "start_row": 2,
            "column_mapping": {},
        }

    best_mode = "tab"
    best_score: tuple[float, float, float, float] | None = None
    for priority, delimiter_mode in enumerate(("tab", "comma", "semicolon", "space")):
        column_counts = [len(_split_delimited_line(line, delimiter_mode, "")) for line in preview_lines]
        multi_columns = [count for count in column_counts if count > 1]
        if multi_columns:
            score = (
                float(len(multi_columns)),
                float(np.median(np.asarray(multi_columns, dtype=np.float64))),
                float(-np.std(np.asarray(multi_columns, dtype=np.float64))) if len(multi_columns) > 1 else 0.0,
                float(-priority if delimiter_mode != "space" else -10.0),
            )
        else:
            score = (-1.0, -1.0, -1.0, float(-priority))
        if best_score is None or score > best_score:
            best_score = score
            best_mode = delimiter_mode

    parsed_rows = _parse_delimited_text(file_path, best_mode, "")
    header_row_index = 0
    start_row = 2
    if len(parsed_rows) >= 2:
        header_row = parsed_rows[0]
        first_data_row = parsed_rows[1]
        header_text_count = sum(1 for value in header_row if any(char.isalpha() for char in str(value)))
        first_data_numeric_count = sum(1 for value in first_data_row if _safe_float(value) is not None)
        if header_text_count == 0 or first_data_numeric_count == 0:
            start_row = 1
            header_row_index = 0
    else:
        start_row = 1
        header_row_index = 0

    column_mapping: dict[int, str] = {}
    if header_row_index < len(parsed_rows):
        used_fields: set[str] = set()
        for column_index, header_value in enumerate(parsed_rows[header_row_index]):
            guessed_field = _guess_well_location_field(header_value)
            if guessed_field is None or guessed_field == "ignore" or guessed_field in used_fields:
                continue
            column_mapping[column_index] = guessed_field
            used_fields.add(guessed_field)

    return {
        "delimiter_mode": best_mode,
        "other_delimiter": "",
        "start_row": int(start_row),
        "column_mapping": column_mapping,
    }


def _well_location_field_label(field_key: str) -> str:
    for option_key, option_label in WELL_LOCATION_FIELD_OPTIONS:
        if option_key == field_key:
            return option_label
    return field_key


def _well_location_menu_field_label(field_key: str) -> str:
    label = _well_location_field_label(field_key)
    if field_key in WELL_LOCATION_REQUIRED_FIELDS:
        return f"{label}{REQUIRED_FIELD_MARKER}"
    return label


class WellLocationImportDialog(QDialog):
    def __init__(self, file_path: str, default_name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.file_path = file_path
        self.detected_format = _detect_delimited_text_format(file_path)
        self.templates = _load_well_location_templates()
        if "Well_Head_ASCII" not in self.templates:
            self.templates["Well_Head_ASCII"] = {
                "delimiter_mode": "tab",
                "other_delimiter": "",
                "start_row": 2,
                "column_mapping": {},
            }
        self.column_mapping: dict[int, str] = {}
        self.parsed_rows: list[list[str]] = []
        self.preview_limit = 120

        self.setWindowTitle("数据导入")
        self.resize(1080, 680)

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

        self.template_edit_checkbox = QCheckBox("模板编辑")
        self.overwrite_radio = QRadioButton("覆盖")
        self.append_radio = QRadioButton("追加")
        self.append_radio.setChecked(True)
        options_layout.addWidget(self.template_edit_checkbox, 0, 0)
        options_layout.addWidget(self.overwrite_radio, 0, 1)
        options_layout.addWidget(self.append_radio, 0, 2)

        options_layout.addWidget(QLabel("分隔符号"), 1, 0)
        self.tab_radio = QRadioButton("Tab键(T)")
        self.space_radio = QRadioButton("空格(P)")
        self.comma_radio = QRadioButton("逗号(C)")
        self.semicolon_radio = QRadioButton("分号(M)")
        self.other_radio = QRadioButton("其它")
        self.other_delimiter_edit = QLineEdit()
        self.other_delimiter_edit.setMaximumWidth(80)
        self.tab_radio.setChecked(True)
        options_layout.addWidget(self.tab_radio, 1, 1)
        options_layout.addWidget(self.space_radio, 1, 2)
        options_layout.addWidget(self.comma_radio, 1, 3)
        options_layout.addWidget(self.semicolon_radio, 1, 4)
        options_layout.addWidget(self.other_radio, 1, 5)
        options_layout.addWidget(self.other_delimiter_edit, 1, 6)

        options_layout.addWidget(QLabel("数据起始行"), 2, 0)
        self.start_row_spin = QSpinBox()
        self.start_row_spin.setRange(1, 100000)
        self.start_row_spin.setValue(2)
        options_layout.addWidget(self.start_row_spin, 2, 1)

        options_layout.addWidget(QLabel("模板名称"), 2, 2)
        self.template_combo = QComboBox()
        self.template_combo.setEditable(True)
        self.template_combo.addItems(sorted(self.templates.keys()))
        self.template_combo.setCurrentText("Well_Head_ASCII")
        options_layout.addWidget(self.template_combo, 2, 3, 1, 2)
        self.save_template_button = QPushButton("保存")
        self.save_template_button.setEnabled(False)
        options_layout.addWidget(self.save_template_button, 2, 5)

        self.import_button = QPushButton("导入")
        self.cancel_button = QPushButton("取消")
        options_layout.addWidget(self.import_button, 0, 5)
        options_layout.addWidget(self.cancel_button, 0, 6)

        root_layout.addWidget(options_box)

        for button in (self.tab_radio, self.space_radio, self.comma_radio, self.semicolon_radio, self.other_radio):
            button.toggled.connect(self._refresh_preview)
            button.toggled.connect(self._update_other_delimiter_state)
        self.other_delimiter_edit.textChanged.connect(self._refresh_preview)
        self.start_row_spin.valueChanged.connect(self._refresh_preview)
        self.template_combo.currentTextChanged.connect(self._load_selected_template)
        self.save_template_button.clicked.connect(self._save_current_template)
        self.template_edit_checkbox.toggled.connect(self.save_template_button.setEnabled)
        self.import_button.clicked.connect(self._accept_import)
        self.cancel_button.clicked.connect(self.reject)

        self._load_selected_template(self.template_combo.currentText())
        self._apply_detected_format(preserve_mapping=bool(self.column_mapping))
        self._update_other_delimiter_state()
        self._refresh_preview()

    def _current_delimiter_mode(self) -> str:
        if self.space_radio.isChecked():
            return "space"
        if self.comma_radio.isChecked():
            return "comma"
        if self.semicolon_radio.isChecked():
            return "semicolon"
        if self.other_radio.isChecked():
            return "other"
        return "tab"

    def _current_header_row_index(self) -> int:
        return max(0, int(self.start_row_spin.value()) - 2)

    def _set_delimiter_controls(self, delimiter_mode: str, other_delimiter: str = "") -> None:
        for button, mode in (
            (self.tab_radio, "tab"),
            (self.space_radio, "space"),
            (self.comma_radio, "comma"),
            (self.semicolon_radio, "semicolon"),
            (self.other_radio, "other"),
        ):
            button.blockSignals(True)
            button.setChecked(delimiter_mode == mode)
            button.blockSignals(False)
        self.other_delimiter_edit.blockSignals(True)
        self.other_delimiter_edit.setText(other_delimiter)
        self.other_delimiter_edit.blockSignals(False)

    def _apply_detected_format(self, preserve_mapping: bool) -> None:
        detected = self.detected_format if isinstance(self.detected_format, dict) else {}
        detected_mapping = detected.get("column_mapping", {})
        current_mapping = dict(self.column_mapping) if preserve_mapping else {}

        self._set_delimiter_controls(
            str(detected.get("delimiter_mode", "tab")),
            str(detected.get("other_delimiter", "")),
        )
        self.start_row_spin.blockSignals(True)
        self.start_row_spin.setValue(max(1, int(detected.get("start_row", 2))))
        self.start_row_spin.blockSignals(False)

        if current_mapping:
            for column_index, field_key in detected_mapping.items():
                current_mapping.setdefault(int(column_index), str(field_key))
            self.column_mapping = current_mapping
        else:
            self.column_mapping = {int(key): str(value) for key, value in dict(detected_mapping).items()}

    def _load_selected_template(self, template_name: str) -> None:
        template = self.templates.get(template_name)
        if not isinstance(template, dict):
            return

        delimiter_mode = str(template.get("delimiter_mode", "tab"))
        other_delimiter = str(template.get("other_delimiter", ""))
        start_row = int(template.get("start_row", 2))
        column_mapping = template.get("column_mapping", {})

        self._set_delimiter_controls(delimiter_mode, other_delimiter)
        self.start_row_spin.blockSignals(True)
        self.start_row_spin.setValue(max(1, start_row))
        self.start_row_spin.blockSignals(False)
        self.column_mapping = {int(key): str(value) for key, value in dict(column_mapping).items()}
        if template_name.strip() == "Well_Head_ASCII":
            self._apply_detected_format(preserve_mapping=bool(self.column_mapping))
        self._refresh_preview()

    def _update_other_delimiter_state(self) -> None:
        self.other_delimiter_edit.setEnabled(self.other_radio.isChecked())

    def _save_current_template(self) -> None:
        template_name = self.template_combo.currentText().strip() or "Well_Head_ASCII"
        self.templates[template_name] = {
            "delimiter_mode": self._current_delimiter_mode(),
            "other_delimiter": self.other_delimiter_edit.text(),
            "start_row": int(self.start_row_spin.value()),
            "column_mapping": {str(key): value for key, value in self.column_mapping.items()},
        }
        _save_well_location_templates(self.templates)
        if self.template_combo.findText(template_name) < 0:
            self.template_combo.addItem(template_name)
        self.template_combo.setCurrentText(template_name)
        QMessageBox.information(self, "提示", f"模板已保存：{template_name}")

    def _refresh_preview(self) -> None:
        try:
            self.parsed_rows = _parse_delimited_text(
                self.file_path,
                self._current_delimiter_mode(),
                self.other_delimiter_edit.text(),
            )
        except Exception as exc:
            self.preview_table.setRowCount(0)
            self.preview_table.setColumnCount(0)
            self.mapping_status.setPlainText(f"无法读取文件：\n{exc}")
            return

        row_count = min(len(self.parsed_rows), self.preview_limit)
        column_count = max((len(row) for row in self.parsed_rows[:row_count]), default=0)
        self._rebuild_column_mapping(column_count)
        self.preview_table.clear()
        self.preview_table.setRowCount(row_count)
        self.preview_table.setColumnCount(column_count)
        self.preview_table.setHorizontalHeaderLabels([str(index + 1) for index in range(column_count)])
        self.preview_table.setVerticalHeaderLabels([str(index + 1) for index in range(row_count)])

        header_row_index = self._current_header_row_index()
        for row_index in range(row_count):
            row_values = self.parsed_rows[row_index]
            for column_index in range(column_count):
                raw_value = row_values[column_index] if column_index < len(row_values) else ""
                item = QTableWidgetItem(raw_value)
                if row_index == header_row_index:
                    field_key = self.column_mapping.get(column_index)
                    if field_key is None:
                        guessed_field = _guess_well_location_field(raw_value)
                        if guessed_field is not None:
                            self.column_mapping[column_index] = guessed_field
                            field_key = guessed_field
                    if field_key:
                        item.setBackground(QColor("#d9ecff"))
                        item.setForeground(QColor("#0b5394"))
                        item.setToolTip(f"已映射为：{_well_location_field_label(field_key)}")
                self.preview_table.setItem(row_index, column_index, item)

        self._update_preview_header_labels(column_count, header_row_index, row_count)
        self.preview_table.resizeColumnsToContents()
        self._update_mapping_status()

    def _rebuild_column_mapping(self, column_count: int) -> None:
        header_row_index = self._current_header_row_index()
        header_values = self.parsed_rows[header_row_index] if 0 <= header_row_index < len(self.parsed_rows) else []
        normalized_mapping: dict[int, str] = {}
        used_fields: set[str] = set()

        for column_index, field_key in sorted(self.column_mapping.items()):
            if column_index < 0 or column_index >= column_count:
                continue
            if field_key == "ignore" or field_key in used_fields:
                continue
            normalized_mapping[int(column_index)] = str(field_key)
            used_fields.add(str(field_key))

        for column_index in range(column_count):
            if column_index in normalized_mapping:
                continue
            header_value = header_values[column_index] if column_index < len(header_values) else ""
            guessed_field = _guess_well_location_field(header_value)
            if guessed_field is None or guessed_field == "ignore" or guessed_field in used_fields:
                continue
            normalized_mapping[column_index] = guessed_field
            used_fields.add(guessed_field)

        self.column_mapping = normalized_mapping

    def _update_preview_header_labels(self, column_count: int, header_row_index: int, row_count: int) -> None:
        for column_index in range(column_count):
            header_item = self.preview_table.horizontalHeaderItem(column_index)
            if header_item is None:
                continue

            field_key = self.column_mapping.get(column_index)
            header_text = str(column_index + 1)
            if field_key:
                header_text = f"{column_index + 1}:{_well_location_field_label(field_key)}"
            header_item.setText(header_text)

            tooltip_lines = [f"列 {column_index + 1}"]
            if 0 <= header_row_index < row_count and header_row_index < len(self.parsed_rows):
                header_values = self.parsed_rows[header_row_index]
                header_value = header_values[column_index] if column_index < len(header_values) else ""
                if header_value:
                    tooltip_lines.append(f"原始列名: {header_value}")
            if field_key:
                tooltip_lines.append(f"当前映射: {_well_location_field_label(field_key)}")
            tooltip_lines.append("点击表头或标题行可修改映射")
            header_item.setToolTip("\n".join(tooltip_lines))

    def _apply_column_mapping(self, column: int, selected_field: str | None) -> None:
        if not selected_field or selected_field == "ignore":
            self.column_mapping.pop(column, None)
            return

        duplicate_columns = [
            index for index, field_key in self.column_mapping.items()
            if field_key == selected_field and index != column
        ]
        for duplicate_column in duplicate_columns:
            self.column_mapping.pop(duplicate_column, None)
        self.column_mapping[column] = selected_field

    def _show_column_mapping_menu(self, column: int, popup_point) -> None:
        menu = QMenu(self)
        clear_action = menu.addAction("清除映射")
        menu.addSeparator()
        action_to_field = {}
        for field_key, field_label in WELL_LOCATION_FIELD_OPTIONS:
            action = menu.addAction(_well_location_menu_field_label(field_key))
            action_to_field[action] = field_key

        selected_action = menu.exec(popup_point)
        if selected_action is None:
            return
        if selected_action is clear_action:
            self.column_mapping.pop(column, None)
        else:
            self._apply_column_mapping(column, action_to_field.get(selected_action))
        self._refresh_preview()

    def _update_mapping_status(self) -> None:
        mapped_lines = [
            f"数据名称：{self.name_edit.text().strip() or os.path.splitext(os.path.basename(self.file_path))[0]}",
            f"文件路径：{self.file_path}",
            f"分隔方式：{self._current_delimiter_mode()}",
            f"数据起始行：{self.start_row_spin.value()}",
            "",
            "当前字段映射：",
        ]
        inverse_mapping: dict[str, int] = {}
        for column_index, field_key in sorted(self.column_mapping.items()):
            inverse_mapping[field_key] = column_index
            mapped_lines.append(f"- 第 {column_index + 1} 列 -> {_well_location_field_label(field_key)}")

        missing_fields = [
            _well_location_field_label(field_key)
            for field_key in WELL_LOCATION_REQUIRED_FIELDS
            if field_key not in inverse_mapping
        ]
        mapped_lines.append("")
        if missing_fields:
            mapped_lines.append("缺少必填字段：")
            mapped_lines.extend(f"- {label}" for label in missing_fields)
        else:
            mapped_lines.append("必填字段已完整映射，可以导入。")
        mapped_lines.append("")
        mapped_lines.append("操作说明：点击标题行对应单元格可指定字段含义。")
        mapped_lines.append("也可以直接点击表头列号，自定义当前列的映射字段。")

        if not missing_fields:
            try:
                _records, metadata = self._build_import_rows()
                mapped_lines.append("")
                mapped_lines.append("导入统计：")
                mapped_lines.append(f"- 原始数据行: {int(metadata.get('raw_row_count', 0))}")
                mapped_lines.append(f"- 有效井数: {int(metadata.get('well_count', 0))}")
                mapped_lines.append(f"- 重复井号: {int(metadata.get('duplicate_well_count', 0))}")
                mapped_lines.append(f"- 空白行: {int(metadata.get('skipped_empty_row_count', 0))}")
            except Exception:
                pass
        self.mapping_status.setPlainText("\n".join(mapped_lines))

    def _on_preview_cell_clicked(self, row: int, column: int) -> None:
        if row != self._current_header_row_index():
            return
        item = self.preview_table.item(row, column)
        if item is None:
            return
        popup_point = self.preview_table.viewport().mapToGlobal(self.preview_table.visualItemRect(item).bottomLeft())
        self._show_column_mapping_menu(column, popup_point)

    def _on_preview_header_clicked(self, column: int) -> None:
        if column < 0 or column >= self.preview_table.columnCount():
            return
        header = self.preview_table.horizontalHeader()
        section_x = header.sectionViewportPosition(column)
        popup_point = header.viewport().mapToGlobal(QPoint(section_x, header.height()))
        self._show_column_mapping_menu(column, popup_point)

    def _build_import_rows(self) -> tuple[list[dict], dict]:
        if not self.parsed_rows:
            raise ValueError("当前文件没有可导入的数据。")

        inverse_mapping = {field_key: column_index for column_index, field_key in self.column_mapping.items()}
        missing_required = [field_key for field_key in WELL_LOCATION_REQUIRED_FIELDS if field_key not in inverse_mapping]
        if missing_required:
            missing_labels = ", ".join(_well_location_field_label(field_key) for field_key in missing_required)
            raise ValueError(f"缺少必填字段映射：{missing_labels}")

        start_index = max(0, int(self.start_row_spin.value()) - 1)
        records: list[dict] = []
        duplicate_well_count = 0
        skipped_empty_count = 0
        total_data_rows = 0
        seen_well_names: set[str] = set()

        for row_number, row_values in enumerate(self.parsed_rows[start_index:], start=start_index + 1):
            total_data_rows += 1
            well_name = str(row_values[inverse_mapping["well_name"]]).strip() if inverse_mapping["well_name"] < len(row_values) else ""
            x_value = _safe_float(row_values[inverse_mapping["x"]]) if inverse_mapping["x"] < len(row_values) else None
            y_value = _safe_float(row_values[inverse_mapping["y"]]) if inverse_mapping["y"] < len(row_values) else None

            if not well_name and x_value is None and y_value is None:
                skipped_empty_count += 1
                continue
            if not well_name:
                raise ValueError(f"第 {row_number} 行井号为空。")
            if x_value is None or y_value is None:
                raise ValueError(f"第 {row_number} 行井口坐标无效。")

            normalized_well_name = _normalize_well_name(well_name)
            if normalized_well_name in seen_well_names:
                duplicate_well_count += 1
                continue

            record = {
                "well_name": well_name,
                "x": float(x_value),
                "y": float(y_value),
            }
            for field_key, column_index in inverse_mapping.items():
                if field_key in record:
                    continue
                if column_index >= len(row_values):
                    continue
                raw_value = row_values[column_index]
                if field_key in WELL_LOCATION_NUMERIC_FIELDS:
                    numeric_value = _safe_float(raw_value)
                    if numeric_value is not None:
                        record[field_key] = float(numeric_value)
                else:
                    text_value = str(raw_value).strip()
                    if text_value:
                        record[field_key] = text_value

            seen_well_names.add(normalized_well_name)
            records.append(record)

        if not records:
            raise ValueError("没有解析出可导入的井位记录。")

        x_values = np.asarray([record["x"] for record in records], dtype=np.float64)
        y_values = np.asarray([record["y"] for record in records], dtype=np.float64)
        metadata = {
            "well_count": int(len(records)),
            "raw_row_count": int(total_data_rows),
            "duplicate_well_count": int(duplicate_well_count),
            "skipped_empty_row_count": int(skipped_empty_count),
            "x_min": float(x_values.min()),
            "x_max": float(x_values.max()),
            "y_min": float(y_values.min()),
            "y_max": float(y_values.max()),
            "columns_json": json.dumps(
                {
                    "column_mapping": {str(column): field for column, field in self.column_mapping.items()},
                    "delimiter_mode": self._current_delimiter_mode(),
                    "other_delimiter": self.other_delimiter_edit.text(),
                    "start_row": int(self.start_row_spin.value()),
                    "template_name": self.template_combo.currentText().strip(),
                },
                ensure_ascii=False,
            ),
            "wells_json": json.dumps(records, ensure_ascii=False),
            "notes": _merge_import_notes(
                "",
                import_type="well_location",
                delimiter_mode=self._current_delimiter_mode(),
                other_delimiter=self.other_delimiter_edit.text(),
                start_row=int(self.start_row_spin.value()),
                template_name=self.template_combo.currentText().strip(),
                mapped_fields={str(column): field for column, field in self.column_mapping.items()},
                raw_row_count=int(total_data_rows),
                duplicate_well_count=int(duplicate_well_count),
                skipped_empty_row_count=int(skipped_empty_count),
            ),
        }
        return records, metadata

    def get_import_payload(self) -> dict | None:
        try:
            _records, metadata = self._build_import_rows()
        except Exception:
            return None

        dataset_name = self.name_edit.text().strip() or os.path.splitext(os.path.basename(self.file_path))[0]
        return {
            "name": dataset_name,
            "file_path": self.file_path,
            "mode": "overwrite" if self.overwrite_radio.isChecked() else "append",
            **metadata,
        }

    def _accept_import(self) -> None:
        try:
            records, metadata = self._build_import_rows()
        except Exception as exc:
            QMessageBox.warning(self, "导入校验失败", str(exc))
            return
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "提示", "请输入井位数据名称。")
            return
        self.mapping_status.append("")
        self.mapping_status.append(f"即将导入 {len(records)} 条井位记录。")
        duplicate_well_count = int(metadata.get("duplicate_well_count", 0))
        if duplicate_well_count > 0:
            self.mapping_status.append(f"已自动过滤重复井号 {duplicate_well_count} 条。")
        self.accept()


__all__ = ["WellLocationImportDialog"]
