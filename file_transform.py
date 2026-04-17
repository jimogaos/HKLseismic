# -*- coding: utf-8 -*-
"""测井文件格式转换对话框。"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PyQt5.QtCore import QEvent, QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QCloseEvent
from PyQt5.QtWidgets import (
    QApplication,
    QAction,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
)

from Ui_file_tansform import Ui_Dialog
from log_formats import (
    FileTransformError,
    TextFormatOptions,
    TEXT_ENCODINGS,
    WellLogData,
    build_output_path,
    decode_text_with_fallback,
    load_dataset,
    save_dataset,
)


PREVIEW_LINE_LIMIT = 500


class FileTaskWorker(QObject):
    """在线程中执行文件任务。"""

    progress_changed = pyqtSignal(int, int, str)
    result_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(
        self,
        task_runner: Callable[[dict, Callable[[int, int, str], None]], dict],
        request: dict,
    ) -> None:
        super().__init__()
        self.task_runner = task_runner
        self.request = request

    def run(self) -> None:
        try:
            result = self.task_runner(
                self.request,
                lambda current, total, message: self.progress_changed.emit(int(current), int(total), str(message)),
            )
            self.result_ready.emit(result)
        except Exception as exc:  # pragma: no cover - 线程兜底保护
            error_text = str(exc).strip() or repr(exc)
            self.error_occurred.emit(f"{error_text}\n\n{traceback.format_exc()}")
        finally:
            self.finished.emit()


class file_transform(QDialog, Ui_Dialog):
    """测井文件格式转换主界面。"""

    def __init__(self, parent=None):
        super(file_transform, self).__init__(parent)
        self.setupUi(self)

        self.selected_files: List[str] = []
        self.dataset_cache: Dict[str, WellLogData] = {}
        self._last_source_format = ""
        self._preview_file: Optional[str] = None
        self._preview_cache: Dict[Tuple[str, str, str], dict] = {}
        self._preview_full_requests: set[Tuple[str, str]] = set()
        self._task_thread: Optional[QThread] = None
        self._task_worker: Optional[FileTaskWorker] = None
        self._active_task_name = ""
        self._active_task_action = ""
        self._preview_thread: Optional[QThread] = None
        self._preview_worker: Optional[FileTaskWorker] = None
        self._preview_request_id = 0
        self._pending_preview_file: Optional[str] = None
        self._current_preview_truncated = False

        self._build_runtime_widgets()
        self._apply_runtime_texts()
        self._bind_runtime_events()
        self._sync_mode_ui()

    def eventFilter(self, watched, event):
        if watched is self.file_list and event.type() == QEvent.KeyPress:
            if event.key() == Qt.Key_Delete:
                self._remove_selected_file_list_items()
                return True
        return super().eventFilter(watched, event)


    def closeEvent(self, event: QCloseEvent) -> None:
        if self._is_any_background_task_running():
            QMessageBox.information(
                self,
                "任务进行中",
                "当前后台任务尚未完成，请等待加载、转换或预览结束后再关闭窗口。",
            )
            event.ignore()
            return
        super().closeEvent(event)

    def _build_runtime_widgets(self) -> None:
        self.resize(940, 720)

        self.btn_openfile.setGeometry(720, 20, 90, 28)
        self.btn_fileTransform.setGeometry(820, 20, 90, 28)
        self.textBrowser.setGeometry(255, 55, 655, 85)
        self.groupBox.setGeometry(255, 150, 655, 80)
        self.groupBox_2.setGeometry(255, 240, 655, 65)
        self.label_3.setGeometry(255, 675, 70, 20)
        self.progressBar.setGeometry(330, 672, 470, 24)
        self.btn_close.setGeometry(810, 670, 100, 28)

        self.file_group = QGroupBox(self)
        self.file_group.setGeometry(20, 55, 220, 600)

        self.file_list = QListWidget(self.file_group)
        self.file_list.setGeometry(10, 25, 200, 565)
        self.file_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.file_list.setAlternatingRowColors(True)
        self.file_list.setContextMenuPolicy(Qt.CustomContextMenu)

        self.output_group = QGroupBox(self)
        self.output_group.setGeometry(255, 315, 655, 85)

        self.output_dir_label = QLabel(self.output_group)
        self.output_dir_label.setGeometry(12, 25, 70, 22)

        self.output_dir_edit = QLineEdit(self.output_group)
        self.output_dir_edit.setGeometry(85, 22, 465, 28)

        self.output_dir_btn = QPushButton(self.output_group)
        self.output_dir_btn.setGeometry(555, 22, 88, 28)

        self.overwrite_checkbox = QCheckBox(self.output_group)
        self.overwrite_checkbox.setGeometry(85, 55, 180, 22)

        self.preview_group = QGroupBox(self)
        self.preview_group.setGeometry(255, 410, 655, 245)

        self.preview_browser = QPlainTextEdit(self.preview_group)
        self.preview_browser.setGeometry(12, 25, 630, 138)
        self.preview_browser.setReadOnly(True)

        self.preview_notice_label = QLabel(self.preview_group)
        self.preview_notice_label.setGeometry(12, 168, 465, 18)

        self.preview_full_button = QPushButton(self.preview_group)
        self.preview_full_button.setGeometry(492, 163, 150, 24)

        self.preview_status_label = QLabel(self.preview_group)
        self.preview_status_label.setGeometry(12, 192, 630, 18)

        self.preview_progress_bar = QProgressBar(self.preview_group)
        self.preview_progress_bar.setGeometry(12, 214, 630, 18)


    def _apply_runtime_texts(self) -> None:
        self.setWindowTitle("测井文件格式转换，石勘院韩科龙")
        self.btn_openfile.setText("打开文件")
        self.btn_fileTransform.setText("转换")
        self.btn_close.setText("关闭")
        self.groupBox.setTitle("转换格式")
        self.groupBox_2.setTitle("TXT 文件格式定义")
        self.label.setText("曲线名所在行：")
        self.label_2.setText("数据开始行：")
        self.label_3.setText("任务进度")
        self.textBrowser.setPlaceholderText("请选择待转换的测井文件。")
        self.progressBar.setValue(0)
        self.progressBar.setRange(0, 100)
        self.spinBox_curveName.setValue(2)
        self.spinBox_curveData.setValue(3)

        self.output_group.setTitle("输出设置")
        self.output_dir_label.setText("输出目录：")
        self.output_dir_edit.setPlaceholderText("留空表示输出到源文件所在目录")
        self.output_dir_btn.setText("选择目录")
        self.overwrite_checkbox.setText("覆盖同名文件")

        self.file_group.setTitle("文件列表")
        self.preview_group.setTitle("文件内容预览")
        self.preview_browser.setPlaceholderText("打开文件后，这里会显示文件内容预览。")
        self.preview_notice_label.setText("")
        self.preview_notice_label.setVisible(False)
        self.preview_full_button.setText("继续加载完整预览")
        self.preview_full_button.setVisible(False)
        self.preview_full_button.setEnabled(False)
        self.preview_status_label.setText("预览状态：等待选择文件")
        self.preview_progress_bar.setRange(0, 100)
        self.preview_progress_bar.setValue(0)
        self.preview_progress_bar.setFormat("等待选择文件")
        self.preview_progress_bar.setTextVisible(True)

    def _bind_runtime_events(self) -> None:
        radios = [
            self.rdbtn_wisTolas,
            self.rdbtn_lasTowis,
            self.rdbtn_lasTotxt,
            self.rdbtn_txtTolas,
            self.rdbtn_txtTowis,
            self.rdbtn_wisTotxt,
        ]
        for radio in radios:
            radio.toggled.connect(self._sync_mode_ui)

        self.file_list.installEventFilter(self)
        self.file_list.currentItemChanged.connect(self._on_file_list_current_item_changed)
        self.file_list.itemDoubleClicked.connect(self._on_file_list_item_double_clicked)
        self.file_list.customContextMenuRequested.connect(self._on_file_list_context_menu)
        self.output_dir_btn.clicked.connect(self._choose_output_directory)
        self.output_dir_edit.textChanged.connect(self._update_summary_text)
        self.overwrite_checkbox.toggled.connect(self._update_summary_text)
        self.spinBox_curveName.valueChanged.connect(self._on_txt_option_changed)
        self.spinBox_curveData.valueChanged.connect(self._on_txt_option_changed)
        self.preview_full_button.clicked.connect(self._load_full_preview)

    def _current_conversion(self) -> Tuple[str, str, str]:
        if self.rdbtn_wisTolas.isChecked():
            return "wis", "las", "WIS -> LAS"
        if self.rdbtn_lasTowis.isChecked():
            return "las", "wis", "LAS -> WIS"
        if self.rdbtn_lasTotxt.isChecked():
            return "las", "txt", "LAS -> TXT"
        if self.rdbtn_txtTolas.isChecked():
            return "txt", "las", "TXT -> LAS"
        if self.rdbtn_txtTowis.isChecked():
            return "txt", "wis", "TXT -> WIS"
        return "wis", "txt", "WIS -> TXT"

    def _text_options(self) -> TextFormatOptions:
        options = TextFormatOptions(
            curve_name_line=self.spinBox_curveName.value(),
            data_start_line=self.spinBox_curveData.value(),
        )
        options.validate()
        return options

    def _clear_selection(self) -> None:
        self.selected_files = []
        self.dataset_cache = {}
        self._preview_file = None
        self._preview_cache = {}
        self._preview_full_requests.clear()
        self._pending_preview_file = None
        self._preview_request_id += 1
        self._set_preview_notice("", False)

    def _is_busy(self) -> bool:
        return self._task_thread is not None and self._task_thread.isRunning()

    def _is_preview_busy(self) -> bool:
        return self._preview_thread is not None and self._preview_thread.isRunning()

    def _is_any_background_task_running(self) -> bool:
        return self._is_busy() or self._is_preview_busy()

    def _conversion_radios(self) -> List[QCheckBox]:
        return [
            self.rdbtn_wisTolas,
            self.rdbtn_lasTowis,
            self.rdbtn_lasTotxt,
            self.rdbtn_txtTolas,
            self.rdbtn_txtTowis,
            self.rdbtn_wisTotxt,
        ]

    def _set_busy_state(self, busy: bool, task_name: str = "", action_text: str = "") -> None:
        self._active_task_name = task_name if busy else ""
        self._active_task_action = action_text if busy else ""
        self.btn_openfile.setEnabled(not busy)
        self.btn_fileTransform.setEnabled(not busy)
        self.btn_close.setEnabled(not busy)
        self.file_list.setEnabled(not busy)
        self.output_dir_btn.setEnabled(not busy)
        self.output_dir_edit.setEnabled(not busy)
        self.overwrite_checkbox.setEnabled(not busy)
        self.spinBox_curveName.setEnabled(not busy)
        self.spinBox_curveData.setEnabled(not busy)
        for radio in self._conversion_radios():
            radio.setEnabled(not busy)


    def _reset_progress_bar(self) -> None:
        self.label_3.setText("任务进度")
        self.progressBar.setRange(0, 100)
        self.progressBar.setValue(0)
        self.progressBar.setFormat("%p%")


    def _update_progress_bar(self, current: int, total: int, message: str) -> None:
        total_value = max(int(total), 1)
        current_value = max(0, min(int(current), total_value))
        title = self._active_task_name or "任务进度"
        self.label_3.setText(title)
        self.progressBar.setRange(0, total_value)
        self.progressBar.setValue(current_value)
        self.progressBar.setFormat(f"{message} ({current_value}/{total_value})")
        self.textBrowser.setPlainText(f"{title}\n{message}\n\n请稍候，当前任务正在后台执行。")

    def _finish_progress_bar(self, title: str, message: str) -> None:
        self.label_3.setText(title)
        self.progressBar.setRange(0, 1)
        self.progressBar.setValue(1)
        self.progressBar.setFormat(message)


    def _reset_preview_status(self, message: str = "等待选择文件") -> None:
        self.preview_status_label.setText(f"预览状态：{message}")
        self.preview_progress_bar.setRange(0, 100)
        self.preview_progress_bar.setValue(0)
        self.preview_progress_bar.setFormat(message)


    def _update_preview_progress(self, current: int, total: int, message: str) -> None:
        total_value = max(int(total), 1)
        current_value = max(0, min(int(current), total_value))
        self.preview_status_label.setText(f"预览状态：{message}")
        self.preview_progress_bar.setRange(0, total_value)
        self.preview_progress_bar.setValue(current_value)
        self.preview_progress_bar.setFormat(f"{message} ({current_value}/{total_value})")
        if self.preview_full_button.isVisible():
            self.preview_full_button.setEnabled(False)


    def _finish_preview_status(self, message: str) -> None:
        self.preview_status_label.setText(f"预览状态：{message}")
        self.preview_progress_bar.setRange(0, 1)
        self.preview_progress_bar.setValue(1)
        self.preview_progress_bar.setFormat(message)

    def _set_preview_notice(self, message: str = "", can_load_full: bool = False) -> None:
        has_notice = bool(message)
        self._current_preview_truncated = can_load_full
        self.preview_notice_label.setText(message)
        self.preview_notice_label.setVisible(has_notice)
        self.preview_full_button.setVisible(can_load_full)
        self.preview_full_button.setEnabled(can_load_full and not self._is_preview_busy())

    def _preview_request_key(self, file_name: str, source_format: Optional[str] = None) -> Tuple[str, str]:
        if source_format is None:
            source_format, _, _ = self._current_conversion()
        return (file_name, source_format)

    def _wants_full_preview(self, file_name: str, source_format: Optional[str] = None) -> bool:
        return self._preview_request_key(file_name, source_format) in self._preview_full_requests

    def _load_full_preview(self) -> None:
        file_name = self._current_preview_file()
        if not file_name or self._is_preview_busy():
            return
        source_format, _, _ = self._current_conversion()
        self._preview_full_requests.add(self._preview_request_key(file_name, source_format))
        self._set_preview_notice(f"正在加载 {Path(file_name).name} 的完整预览", False)
        self._start_preview_task(file_name)


    def _start_background_task(
        self,
        task_name: str,
        action_text: str,
        request: dict,
        task_runner: Callable[[dict, Callable[[int, int, str], None]], dict],
        result_handler: Callable[[dict], None],
    ) -> None:
        if self._is_busy():
            QMessageBox.information(self, "任务进行中", "当前已有后台任务在执行，请等待完成后再继续。")
            return

        self._set_busy_state(True, task_name, action_text)
        self._update_progress_bar(0, max(int(request.get("total_steps", 1)), 1), f"{action_text}准备中")

        self._task_thread = QThread(self)
        self._task_worker = FileTaskWorker(task_runner, request)
        self._task_worker.moveToThread(self._task_thread)

        self._task_thread.started.connect(self._task_worker.run)
        self._task_worker.progress_changed.connect(self._update_progress_bar)
        self._task_worker.result_ready.connect(result_handler)
        self._task_worker.error_occurred.connect(self._on_background_task_error)
        self._task_worker.finished.connect(self._task_thread.quit)
        self._task_worker.finished.connect(self._task_worker.deleteLater)
        self._task_thread.finished.connect(self._task_thread.deleteLater)
        self._task_thread.finished.connect(self._on_background_task_finished)
        self._task_thread.start()


    def _default_summary_lines(self, conversion_name: str, txt_source: bool) -> List[str]:
        output_dir = self.output_dir_edit.text().strip() or "源文件所在目录"
        overwrite_text = "是" if self.overwrite_checkbox.isChecked() else "否"
        lines = [
            f"转换模式：{conversion_name}",
            f"输出目录：{output_dir}",
            f"覆盖同名文件：{overwrite_text}",
        ]
        if txt_source:
            lines.append("当前为 TXT 输入，请确认曲线名所在行和数据开始行设置。")
        return lines


    def _update_summary_text(self) -> None:
        source_format, _, conversion_name = self._current_conversion()
        txt_source = source_format == "txt"
        lines = self._default_summary_lines(conversion_name, txt_source)
        if self.selected_files:
            lines.append(f"已选择文件：{len(self.selected_files)} 个")
            preview_file = self._current_preview_file()
            if preview_file is not None:
                dataset = self.dataset_cache.get(preview_file)
                lines.append(f"当前预览：{Path(preview_file).name}")
                if dataset is not None:
                    lines.append(f"井名：{dataset.well_name}")
                    lines.append(f"曲线数：{dataset.curve_count}")
                    lines.append(f"样本数：{dataset.sample_count}")
        else:
            lines.append("尚未选择文件。")
        self.textBrowser.setPlainText("\n".join(lines))

    def _looks_like_text_preview(self, text: str) -> bool:
        if not text:
            return False
        sample = text[:4096]
        printable_count = 0
        for char in sample:
            if char in "\r\n\t":
                printable_count += 1
                continue
            code_point = ord(char)
            if 32 <= code_point <= 126:
                printable_count += 1
                continue
            if 0x4E00 <= code_point <= 0x9FFF:
                printable_count += 1
                continue
        return (printable_count / len(sample)) >= 0.85

    def _format_preview_value(self, value: Optional[float], null_value: float) -> str:
        if value is None:
            return f"{null_value:g}"
        return f"{value:.6g}"

    def _read_text_preview_with_fallback(
        self,
        file_path: Path,
        max_lines: Optional[int],
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[str, bool]:
        def emit_progress(current: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(current, 100, message)

        last_error: Optional[Exception] = None
        total_encodings = max(len(TEXT_ENCODINGS), 1)
        for encoding_index, encoding in enumerate(TEXT_ENCODINGS, start=1):
            try:
                emit_progress(12 + int(18 * encoding_index / total_encodings), f"正在尝试编码 {encoding}")
                with file_path.open("r", encoding=encoding) as handle:
                    if max_lines is None:
                        emit_progress(35, f"正在读取完整文本 {file_path.name}")
                        return handle.read(), False

                    lines: List[str] = []
                    truncated = False
                    for line_index, line in enumerate(handle, start=1):
                        if line_index > max_lines:
                            truncated = True
                            break
                        lines.append(line)
                        if line_index == 1 or line_index == max_lines or line_index % 100 == 0:
                            emit_progress(
                                35 + int(25 * min(line_index, max_lines) / max(max_lines, 1)),
                                f"正在读取前 {max_lines} 行 ({min(line_index, max_lines)}/{max_lines})",
                            )
                    return "".join(lines), truncated
            except UnicodeDecodeError as exc:
                last_error = exc
                continue

        target = str(file_path)
        if last_error is not None:
            raise FileTransformError(f"无法识别文件编码：{target}") from last_error
        raise FileTransformError(f"无法读取文件：{target}")


    def _render_dataset_preview(
        self,
        file_name: str,
        dataset: WellLogData,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        progress_start: int = 0,
        progress_end: int = 100,
        max_data_rows: Optional[int] = None,
    ) -> Tuple[str, bool]:
        def emit_progress(ratio: float, message: str) -> None:
            if progress_callback is None:
                return
            safe_ratio = min(max(float(ratio), 0.0), 1.0)
            current = progress_start + int((progress_end - progress_start) * safe_ratio)
            progress_callback(current, 100, message)

        emit_progress(0.02, "正在整理预览头信息")
        lines: List[str] = [
            f"文件：{Path(file_name).name}",
            f"井名：{dataset.well_name}",
            f"曲线数：{dataset.curve_count}",
            f"样本数：{dataset.sample_count}",
            "",
            "[曲线]",
        ]

        total_curves = max(dataset.curve_count, 1)
        curve_stride = max(1, total_curves // 8)
        for curve_index, curve_name in enumerate(dataset.curves, start=1):
            unit = dataset.units.get(curve_name, "")
            if unit:
                lines.append(f"{curve_name} ({unit})")
            else:
                lines.append(curve_name)
            if curve_index == 1 or curve_index == total_curves or curve_index % curve_stride == 0:
                emit_progress(0.12 + (0.18 * curve_index / total_curves), f"正在整理曲线列表 ({curve_index}/{total_curves})")

        if dataset.metadata:
            lines.append("")
            lines.append("[元数据]")
            metadata_keys = sorted(dataset.metadata)
            total_metadata = max(len(metadata_keys), 1)
            metadata_stride = max(1, total_metadata // 6)
            for metadata_index, key in enumerate(metadata_keys, start=1):
                value = dataset.metadata[key].strip()
                if value:
                    lines.append(f"{key}={value}")
                if metadata_index == 1 or metadata_index == total_metadata or metadata_index % metadata_stride == 0:
                    emit_progress(
                        0.35 + (0.10 * metadata_index / total_metadata),
                        f"正在整理元数据 ({metadata_index}/{total_metadata})",
                    )

        emit_progress(0.48, "正在准备数据区预览")
        lines.append("")
        lines.append("[数据]")
        lines.append("\t".join(dataset.curves))

        total_rows = dataset.sample_count
        rendered_rows = total_rows if max_data_rows is None else min(total_rows, max_data_rows)
        row_stride = max(1, max(rendered_rows, 1) // 24)
        for row_index, row in enumerate(dataset.data_rows[:rendered_rows], start=1):
            lines.append(
                "\t".join(self._format_preview_value(value, dataset.null_value) for value in row[: len(dataset.curves)])
            )
            if row_index == 1 or row_index == rendered_rows or row_index % row_stride == 0:
                emit_progress(
                    0.55 + (0.45 * row_index / max(rendered_rows, 1)),
                    f"正在格式化数据行 ({row_index}/{max(rendered_rows, 1)})",
                )

        truncated = max_data_rows is not None and total_rows > max_data_rows
        if truncated:
            lines.extend(
                [
                    "",
                    f"[快速预览] 当前仅显示前 {max_data_rows} 个数据样本行。",
                    "如需查看全部内容，请点击“继续加载完整预览”。",
                ]
            )
        return "\n".join(lines), truncated


    def _build_preview_content(
        self,
        file_name: str,
        source_format: Optional[str] = None,
        dataset: Optional[WellLogData] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        load_full_preview: bool = False,
    ) -> dict:
        def emit_progress(current: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(current, 100, message)

        if source_format is None:
            source_format, _, _ = self._current_conversion()
        file_path = Path(file_name)
        if dataset is None:
            dataset = self.dataset_cache.get(file_name)

        emit_progress(5, f"正在读取文件 {file_path.name}")
        preview_text = ""
        is_truncated = False
        preview_notice = ""

        if source_format != "wis":
            try:
                line_limit = None if load_full_preview else PREVIEW_LINE_LIMIT
                preview_text, is_truncated = self._read_text_preview_with_fallback(
                    file_path,
                    max_lines=line_limit,
                    progress_callback=progress_callback,
                )
                if is_truncated:
                    preview_notice = f"当前仅显示前 {PREVIEW_LINE_LIMIT} 行，点击“继续加载完整预览”查看全文。"
                    preview_text = (
                        preview_text.rstrip("\r\n")
                        + "\n\n"
                        + f"[快速预览] 当前仅显示前 {PREVIEW_LINE_LIMIT} 行。"
                        + "\n如需查看全部内容，请点击“继续加载完整预览”。"
                    )
                emit_progress(100, f"{file_path.name} 预览已生成")
                return {
                    "preview_text": preview_text,
                    "is_truncated": is_truncated,
                    "preview_notice": preview_notice,
                }
            except FileTransformError:
                emit_progress(48, f"文本解码失败，尝试结构化预览 {file_path.name}")

        try:
            raw = file_path.read_bytes()
        except OSError as exc:
            emit_progress(100, f"读取失败 {file_path.name}")
            return {
                "preview_text": f"无法读取文件内容：{exc}",
                "is_truncated": False,
                "preview_notice": "",
            }

        try:
            emit_progress(55, f"正在分析文件内容 {file_path.name}")
            decoded_text = decode_text_with_fallback(raw, file_path)
        except FileTransformError:
            decoded_text = ""

        if decoded_text and self._looks_like_text_preview(decoded_text):
            emit_progress(100, f"文本预览已生成 {file_path.name}")
            return {
                "preview_text": decoded_text,
                "is_truncated": False,
                "preview_notice": "",
            }

        if dataset is not None:
            emit_progress(60, f"正在生成结构化预览 {file_path.name}")
            preview_text, is_truncated = self._render_dataset_preview(
                file_name,
                dataset,
                progress_callback=progress_callback,
                progress_start=60,
                progress_end=100,
                max_data_rows=None if load_full_preview else PREVIEW_LINE_LIMIT,
            )
            if is_truncated:
                preview_notice = f"当前仅显示前 {PREVIEW_LINE_LIMIT} 个数据样本行，点击“继续加载完整预览”查看全部数据。"
            return {
                "preview_text": preview_text,
                "is_truncated": is_truncated,
                "preview_notice": preview_notice,
            }

        emit_progress(100, f"二进制预览已生成 {file_path.name}")
        return {
            "preview_text": f"{file_path.name}\n\n该文件包含二进制内容，无法直接按普通文本完整显示。",
            "is_truncated": False,
            "preview_notice": "",
        }

    def _preview_cache_key(
        self,
        file_name: str,
        source_format: Optional[str] = None,
        load_full_preview: Optional[bool] = None,
    ) -> Tuple[str, str, str]:
        if source_format is None:
            source_format, _, _ = self._current_conversion()
        if load_full_preview is None:
            load_full_preview = self._wants_full_preview(file_name, source_format)
        return (file_name, source_format, "full" if load_full_preview else "auto")


    def _run_preview_task(self, request: dict, _progress_callback: Callable[[int, int, str], None]) -> dict:
        file_name = str(request["file_name"])
        request_id = int(request["request_id"])
        source_format = str(request["source_format"])
        dataset = request.get("dataset")
        load_full_preview = bool(request.get("load_full_preview", False))
        file_title = Path(file_name).name
        _progress_callback(1, 100, f"正在准备预览 {file_title}")
        preview_result = self._build_preview_content(
            file_name,
            source_format=source_format,
            dataset=dataset,
            progress_callback=_progress_callback,
            load_full_preview=load_full_preview,
        )
        return {
            "request_id": request_id,
            "file_name": file_name,
            "cache_key": self._preview_cache_key(file_name, source_format, load_full_preview),
            "load_full_preview": load_full_preview,
            "preview_text": str(preview_result.get("preview_text", "")),
            "is_truncated": bool(preview_result.get("is_truncated", False)),
            "preview_notice": str(preview_result.get("preview_notice", "")),
        }


    def _start_preview_task(self, file_name: str) -> None:
        if not file_name:
            return

        source_format, _, _ = self._current_conversion()
        load_full_preview = self._wants_full_preview(file_name, source_format)
        cache_key = self._preview_cache_key(file_name, source_format, load_full_preview)
        cached_entry = self._preview_cache.get(cache_key)
        if cached_entry is not None:
            self._apply_preview_entry(file_name, cached_entry, from_cache=True)
            return

        self._preview_request_id += 1
        request_id = self._preview_request_id
        self._pending_preview_file = file_name
        self.preview_browser.setPlainText("正在生成预览，请稍候...")
        self.preview_browser.verticalScrollBar().setValue(0)
        self._update_preview_progress(0, 100, f"正在排队预览 {Path(file_name).name}")
        self._set_preview_notice("", False)

        if self._is_preview_busy():
            return

        self._launch_preview_worker(
            file_name,
            request_id,
            source_format,
            self.dataset_cache.get(file_name),
            load_full_preview,
        )


    def _apply_preview_entry(self, file_name: str, preview_entry: dict, from_cache: bool = False) -> None:
        self.preview_browser.setPlainText(str(preview_entry.get("preview_text", "")))
        self.preview_browser.verticalScrollBar().setValue(0)
        self._set_preview_notice(
            str(preview_entry.get("preview_notice", "")),
            bool(preview_entry.get("is_truncated", False)),
        )
        if from_cache:
            self._finish_preview_status(f"已显示缓存预览：{Path(file_name).name}")
        else:
            self._finish_preview_status(f"预览已完成：{Path(file_name).name}")


    def _launch_preview_worker(
        self,
        file_name: str,
        request_id: int,
        source_format: str,
        dataset: Optional[WellLogData],
        load_full_preview: bool,
    ) -> None:
        request = {
            "file_name": file_name,
            "request_id": request_id,
            "source_format": source_format,
            "dataset": dataset,
            "load_full_preview": load_full_preview,
        }
        self._pending_preview_file = None
        self._preview_thread = QThread(self)
        self._preview_worker = FileTaskWorker(self._run_preview_task, request)
        self._preview_worker.moveToThread(self._preview_thread)

        self._preview_thread.started.connect(self._preview_worker.run)
        self._preview_worker.progress_changed.connect(self._update_preview_progress)
        self._preview_worker.result_ready.connect(self._on_preview_task_result)
        self._preview_worker.error_occurred.connect(self._on_preview_task_error)
        self._preview_worker.finished.connect(self._preview_thread.quit)
        self._preview_worker.finished.connect(self._preview_worker.deleteLater)
        self._preview_thread.finished.connect(self._preview_thread.deleteLater)
        self._preview_thread.finished.connect(self._on_preview_task_finished)
        self._update_preview_progress(1, 100, f"正在启动预览任务 {Path(file_name).name}")
        self._preview_thread.start()

    def _on_preview_task_result(self, result: dict) -> None:
        request_id = int(result.get("request_id", -1))
        file_name = str(result.get("file_name", ""))
        cache_key = tuple(result.get("cache_key", ("", "")))
        preview_entry = {
            "preview_text": str(result.get("preview_text", "")),
            "is_truncated": bool(result.get("is_truncated", False)),
            "preview_notice": str(result.get("preview_notice", "")),
        }
        if len(cache_key) == 3:
            self._preview_cache[(str(cache_key[0]), str(cache_key[1]), str(cache_key[2]))] = preview_entry

        if request_id != self._preview_request_id:
            return
        if file_name != self._current_preview_file():
            return

        self._apply_preview_entry(file_name, preview_entry)


    def _on_preview_task_error(self, error_text: str) -> None:
        if self._current_preview_file() is None:
            return
        self.preview_browser.setPlainText(f"预览生成失败：\n{error_text}")
        self.preview_browser.verticalScrollBar().setValue(0)
        self._set_preview_notice("", False)
        self._finish_preview_status("预览生成失败")

    def _on_preview_task_finished(self) -> None:
        self._preview_worker = None
        self._preview_thread = None
        self.preview_full_button.setEnabled(self._current_preview_truncated)
        pending_file = self._pending_preview_file
        current_file = self._current_preview_file()
        if pending_file and current_file and pending_file == current_file:
            source_format, _, _ = self._current_conversion()
            load_full_preview = self._wants_full_preview(current_file, source_format)
            cache_key = self._preview_cache_key(current_file, source_format, load_full_preview)
            cached_entry = self._preview_cache.get(cache_key)
            if cached_entry is not None:
                self._apply_preview_entry(current_file, cached_entry, from_cache=True)
            else:
                self._launch_preview_worker(
                    current_file,
                    self._preview_request_id,
                    source_format,
                    self.dataset_cache.get(current_file),
                    load_full_preview,
                )

    def _refresh_file_list(self) -> None:
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for file_name in self.selected_files:
            dataset = self.dataset_cache.get(file_name)
            item_text = Path(file_name).name
            if dataset is not None:
                item_text = f"{item_text}  |  {dataset.curve_count} 条曲线 / {dataset.sample_count} 个样本"
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, file_name)
            item.setToolTip(file_name)
            self.file_list.addItem(item)

        preview_file = self._current_preview_file()
        if preview_file is not None:
            for row in range(self.file_list.count()):
                item = self.file_list.item(row)
                if item.data(Qt.UserRole) == preview_file:
                    self.file_list.setCurrentRow(row)
                    break
        self.file_list.blockSignals(False)

    def _selected_file_list_paths(self) -> List[str]:
        paths: List[str] = []
        for item in self.file_list.selectedItems():
            file_name = item.data(Qt.UserRole)
            if isinstance(file_name, str):
                paths.append(file_name)
        return paths


    def _open_directory_for_file(self, file_name: str) -> None:
        directory = Path(file_name).parent
        try:
            os.startfile(str(directory))
        except OSError as exc:
            QMessageBox.warning(self, "打开目录失败", str(exc))


    def _open_file(self, file_name: str) -> None:
        try:
            os.startfile(file_name)
        except OSError as exc:
            QMessageBox.warning(self, "打开文件失败", str(exc))

    def _copy_file_path(self, file_name: str) -> None:
        QApplication.clipboard().setText(file_name)

    def _remove_files(self, file_names: List[str]) -> None:
        if not file_names:
            return

        remove_set = set(file_names)
        self.selected_files = [file_name for file_name in self.selected_files if file_name not in remove_set]
        for file_name in file_names:
            self.dataset_cache.pop(file_name, None)
        self._preview_full_requests = {
            key for key in self._preview_full_requests if key[0] not in remove_set
        }
        self._preview_cache = {
            key: value for key, value in self._preview_cache.items() if key[0] not in remove_set
        }
        self._preview_request_id += 1
        self._pending_preview_file = None

        if self._preview_file in remove_set:
            self._preview_file = self.selected_files[0] if self.selected_files else None

        self._refresh_file_list()
        self._update_summary_text()
        self._update_preview_text()

    def _remove_selected_file_list_items(self) -> None:
        self._remove_files(self._selected_file_list_paths())

    def _clear_all_files(self) -> None:
        self._remove_files(list(self.selected_files))

    def _current_preview_file(self) -> Optional[str]:
        if not self.selected_files:
            return None
        if self._preview_file in self.selected_files:
            return self._preview_file
        self._preview_file = self.selected_files[0]
        return self._preview_file

    def _on_file_list_current_item_changed(
        self,
        current: Optional[QListWidgetItem],
        previous: Optional[QListWidgetItem],
    ) -> None:
        del previous
        if current is None:
            return
        file_name = current.data(Qt.UserRole)
        if not isinstance(file_name, str):
            return
        if file_name == self._preview_file:
            return
        self._preview_file = file_name
        self._update_summary_text()
        self._update_preview_text()

    def _on_file_list_item_double_clicked(self, item: QListWidgetItem) -> None:
        file_name = item.data(Qt.UserRole)
        if not isinstance(file_name, str):
            return
        self._open_directory_for_file(file_name)


    def _on_file_list_context_menu(self, position) -> None:
        selected_paths = self._selected_file_list_paths()
        clicked_item = self.file_list.itemAt(position)
        if not selected_paths:
            if clicked_item is not None:
                self.file_list.setCurrentItem(clicked_item)
                file_name = clicked_item.data(Qt.UserRole)
            else:
                file_name = None
            if isinstance(file_name, str):
                selected_paths = [file_name]

        if not selected_paths and not self.selected_files:
            return

        menu = QMenu(self)
        open_file_action = QAction("打开文件本身", self)
        open_dir_action = QAction("打开目录", self)
        copy_path_action = QAction("复制路径", self)
        remove_action = QAction("移除当前文件" if len(selected_paths) == 1 else "批量移除选中文件", self)
        clear_all_action = QAction("清空全部文件", self)

        if selected_paths:
            open_file_action.triggered.connect(lambda: self._open_file(selected_paths[0]))
            open_dir_action.triggered.connect(lambda: self._open_directory_for_file(selected_paths[0]))
            copy_path_action.triggered.connect(lambda: self._copy_file_path(selected_paths[0]))
            remove_action.triggered.connect(lambda: self._remove_files(list(selected_paths)))
            menu.addAction(open_file_action)
            menu.addAction(open_dir_action)
            menu.addAction(copy_path_action)
            menu.addSeparator()
            menu.addAction(remove_action)

        if self.selected_files:
            if selected_paths:
                menu.addSeparator()
            clear_all_action.triggered.connect(self._clear_all_files)
            menu.addAction(clear_all_action)
        menu.exec_(self.file_list.viewport().mapToGlobal(position))


    def _update_preview_text(self) -> None:
        if not self.selected_files:
            self.preview_browser.setPlainText("请先打开文件，预览区会显示第一个文件的内容。")
            self._set_preview_notice("", False)
            self._reset_preview_status("等待选择文件")
            return

        preview_file = self._current_preview_file()
        if preview_file is None:
            self.preview_browser.setPlainText("请先打开文件，预览区会显示第一个文件的内容。")
            self._set_preview_notice("", False)
            self._reset_preview_status("等待选择文件")
            return

        self._start_preview_task(preview_file)

    def _sync_mode_ui(self) -> None:
        source_format, _, conversion_name = self._current_conversion()
        if self._last_source_format and self._last_source_format != source_format:
            self._clear_selection()
        self._last_source_format = source_format

        self.groupBox_2.setEnabled(source_format == "txt")
        self._reset_progress_bar()
        self._refresh_file_list()
        self._update_summary_text()
        self._update_preview_text()


    def _run_load_task(self, request: dict, progress_callback: Callable[[int, int, str], None]) -> dict:
        source_format = request["source_format"]
        txt_options = request.get("txt_options")
        file_names = list(request["file_names"])
        total_steps = max(len(file_names) * 2, 1)

        valid_files: List[str] = []
        dataset_cache: Dict[str, WellLogData] = {}
        errors: List[str] = []

        for index, file_name in enumerate(file_names, start=1):
            file_path = Path(file_name)
            step_base = (index - 1) * 2
            progress_callback(step_base + 1, total_steps, f"正在加载 {file_path.name}")
            try:
                dataset = load_dataset(file_path, source_format, txt_options)
                dataset_cache[file_name] = dataset
                valid_files.append(file_name)
                progress_callback(step_base + 2, total_steps, f"已完成 {file_path.name}")
            except FileTransformError as exc:
                errors.append(f"{file_path.name}: {exc}")
                progress_callback(step_base + 2, total_steps, f"加载失败 {file_path.name}")
            except Exception as exc:  # pragma: no cover
                errors.append(f"{file_path.name}: 未知错误 - {exc}")
                progress_callback(step_base + 2, total_steps, f"加载失败 {file_path.name}")

        return {
            "valid_files": valid_files,
            "dataset_cache": dataset_cache,
            "errors": errors,
            "show_errors": bool(request.get("show_errors", True)),
        }


    def _on_load_task_result(self, result: dict) -> None:
        self.selected_files = list(result.get("valid_files", []))
        self.dataset_cache = dict(result.get("dataset_cache", {}))
        self._preview_cache = {}
        self._preview_full_requests.clear()
        self._preview_request_id += 1
        self._pending_preview_file = None
        if self._preview_file not in self.selected_files:
            self._preview_file = self.selected_files[0] if self.selected_files else None
        self._refresh_file_list()
        self._update_summary_text()
        self._update_preview_text()

        errors = list(result.get("errors", []))
        if errors and result.get("show_errors", True):
            QMessageBox.warning(self, "文件校验提示", "\n".join(errors[:10]))

        summary_lines = self.textBrowser.toPlainText().splitlines()
        if errors:
            summary_lines.extend(["", "加载提示：", *errors[:10]])
        elif self.selected_files:
            summary_lines.extend(["", f"加载完成：共 {len(self.selected_files)} 个文件。"])
        self.textBrowser.setPlainText("\n".join(summary_lines).strip())
        self._finish_progress_bar("文件加载进度", "加载完成")


    def _run_convert_task(self, request: dict, progress_callback: Callable[[int, int, str], None]) -> dict:
        file_names = list(request["file_names"])
        source_format = request["source_format"]
        target_format = request["target_format"]
        txt_options = request.get("txt_options")
        output_root: Optional[Path] = request.get("output_root")
        overwrite = bool(request.get("overwrite", False))
        dataset_cache = dict(request.get("dataset_cache", {}))
        total_steps = max(len(file_names) * 3, 1)

        success_messages: List[str] = []
        failure_messages: List[str] = []

        for index, file_name in enumerate(file_names, start=1):
            source_path = Path(file_name)
            step_base = (index - 1) * 3
            progress_callback(step_base + 1, total_steps, f"准备转换 {source_path.name}")

            dataset = None if source_format == "txt" else dataset_cache.get(file_name)
            if dataset is None:
                try:
                    progress_callback(step_base + 1, total_steps, f"正在读取 {source_path.name}")
                    dataset = load_dataset(source_path, source_format, txt_options)
                except Exception as exc:
                    failure_messages.append(f"{source_path.name}: 读取失败 - {exc}")
                    progress_callback(step_base + 3, total_steps, f"读取失败 {source_path.name}")
                    continue

            target_path = build_output_path(source_path, target_format)
            if output_root is not None:
                target_path = output_root / target_path.name

            if target_path.exists() and not overwrite:
                failure_messages.append(f"{source_path.name}: 目标文件已存在，且未勾选覆盖。")
                progress_callback(step_base + 3, total_steps, f"跳过 {source_path.name}")
                continue

            try:
                progress_callback(step_base + 2, total_steps, f"正在写出 {target_path.name}")
                save_dataset(dataset, target_path, target_format)
                success_messages.append(f"{source_path.name} -> {target_path}")
                progress_callback(step_base + 3, total_steps, f"已完成 {source_path.name}")
            except FileTransformError as exc:
                failure_messages.append(f"{source_path.name}: {exc}")
                progress_callback(step_base + 3, total_steps, f"转换失败 {source_path.name}")
            except Exception as exc:  # pragma: no cover
                failure_messages.append(f"{source_path.name}: 未知错误 - {exc}")
                progress_callback(step_base + 3, total_steps, f"转换失败 {source_path.name}")

        return {
            "conversion_name": request["conversion_name"],
            "success_messages": success_messages,
            "failure_messages": failure_messages,
        }


    def _on_convert_task_result(self, result: dict) -> None:
        success_messages = list(result.get("success_messages", []))
        failure_messages = list(result.get("failure_messages", []))
        conversion_name = str(result.get("conversion_name", "文件转换"))

        summary_lines = [
            f"转换模式：{conversion_name}",
            f"成功：{len(success_messages)} 个",
            f"失败：{len(failure_messages)} 个",
        ]
        if success_messages:
            summary_lines.extend(["", "转换成功：", *success_messages])
        if failure_messages:
            summary_lines.extend(["", "转换失败：", *failure_messages])
        self.textBrowser.setPlainText("\n".join(summary_lines))

        if failure_messages:
            QMessageBox.warning(
                self,
                "转换完成",
                f"成功 {len(success_messages)} 个，失败 {len(failure_messages)} 个。\n\n" + "\n".join(failure_messages[:8]),
            )
        else:
            QMessageBox.information(self, "转换完成", f"共成功转换 {len(success_messages)} 个文件。")
        self._finish_progress_bar("文件转换进度", "转换完成")


    def _on_background_task_error(self, error_text: str) -> None:
        title = self._active_task_name or "后台任务"
        self._finish_progress_bar(title, "执行失败")
        QMessageBox.critical(self, f"{title}失败", error_text)

    def _on_background_task_finished(self) -> None:
        self._task_worker = None
        self._task_thread = None
        self._set_busy_state(False)


    def _choose_output_directory(self) -> None:
        start_dir = self.output_dir_edit.text().strip() or str(Path.home())
        directory = QFileDialog.getExistingDirectory(self, "选择输出目录", start_dir)
        if directory:
            self.output_dir_edit.setText(directory)


    def _source_filter(self) -> str:
        source_format, _, _ = self._current_conversion()
        if source_format == "las":
            return "LAS 文件 (*.las);;所有文件 (*.*)"
        if source_format == "txt":
            return "文本文件 (*.txt);;所有文件 (*.*)"
        return "WIS 文件 (*.wis);;所有文件 (*.*)"


    def _load_selected_files(self, file_names: List[str], show_errors: bool = True) -> None:
        if not file_names:
            return
        source_format, _, _ = self._current_conversion()
        txt_options = self._text_options() if source_format == "txt" else None
        request = {
            "file_names": list(file_names),
            "source_format": source_format,
            "txt_options": txt_options,
            "show_errors": show_errors,
            "total_steps": max(len(file_names) * 2, 1),
        }
        self._start_background_task("文件加载进度", "文件加载", request, self._run_load_task, self._on_load_task_result)

    def _resolved_output_directory(self) -> Optional[Path]:
        raw_text = self.output_dir_edit.text().strip()
        if not raw_text:
            return None
        output_dir = Path(raw_text)
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    @pyqtSlot()
    def on_btn_openfile_clicked(self):
        if self._is_busy():
            QMessageBox.information(self, "任务进行中", "当前已有后台任务在执行，请等待完成后再继续。")
            return
        try:
            if self._current_conversion()[0] == "txt":
                self._text_options()
        except FileTransformError as exc:
            QMessageBox.warning(self, "TXT 设置错误", str(exc))
            return

        start_dir = str(Path(self.selected_files[0]).parent) if self.selected_files else str(Path.home())
        file_names, _ = QFileDialog.getOpenFileNames(
            self,
            "选择测井文件",
            start_dir,
            self._source_filter(),
        )
        if not file_names:
            return

        self._load_selected_files(file_names)

    @pyqtSlot()
    def on_btn_fileTransform_clicked(self):
        if self._is_busy():
            QMessageBox.information(self, "任务进行中", "当前已有后台任务在执行，请等待完成后再继续。")
            return
        if not self.selected_files:
            QMessageBox.information(self, "提示", "请先选择待转换文件。")
            return

        source_format, target_format, conversion_name = self._current_conversion()

        try:
            txt_options = self._text_options() if source_format == "txt" else None
            output_root = self._resolved_output_directory()
        except FileTransformError as exc:
            QMessageBox.warning(self, "参数错误", str(exc))
            return
        except OSError as exc:
            QMessageBox.warning(self, "输出目录错误", str(exc))
            return

        request = {
            "file_names": list(self.selected_files),
            "source_format": source_format,
            "target_format": target_format,
            "conversion_name": conversion_name,
            "txt_options": txt_options,
            "output_root": output_root,
            "overwrite": self.overwrite_checkbox.isChecked(),
            "dataset_cache": dict(self.dataset_cache),
            "total_steps": max(len(self.selected_files) * 3, 1),
        }
        self._start_background_task("文件转换进度", "文件转换", request, self._run_convert_task, self._on_convert_task_result)

    def _on_txt_option_changed(self) -> None:
        if self._is_busy():
            return
        if self._current_conversion()[0] != "txt":
            return
        if not self.selected_files:
            return
        try:
            self._text_options()
        except FileTransformError:
            return
        self._load_selected_files(list(self.selected_files), show_errors=False)


def main() -> int:
    app = QApplication(sys.argv)
    dialog = file_transform()
    dialog.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
