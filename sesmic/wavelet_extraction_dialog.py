#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import numpy as np
import pyqtgraph as pg

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


SEISMIC_WAVELET_METHOD_OPTIONS = (
    {
        "key": "stat_autocorr",
        "label": "地震统计法-自相关法",
        "joint": False,
        "wavelet_title": "自相关法零相位子波",
        "trace_title": "统计代表道",
        "diagnostic_title": "自相关函数",
    },
    {
        "key": "stat_spectrum_match",
        "label": "地震统计法-振幅谱匹配法",
        "joint": False,
        "wavelet_title": "振幅谱匹配零相位子波",
        "trace_title": "统计代表道",
        "diagnostic_title": "谱匹配残差",
    },
    {
        "key": "well_seismic_joint",
        "label": "井震联合确定法",
        "joint": True,
        "wavelet_title": "井震联合确定子波",
        "trace_title": "井旁地震道与拟合道",
        "diagnostic_title": "时移扫描",
    },
)
SEISMIC_WAVELET_METHOD_LOOKUP = {item["key"]: item for item in SEISMIC_WAVELET_METHOD_OPTIONS}


def _normalized_trace(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(array)
    if not np.any(finite_mask):
        return np.zeros_like(array, dtype=np.float64)
    centered = array.astype(np.float64, copy=True)
    centered[finite_mask] = centered[finite_mask] - float(np.mean(centered[finite_mask]))
    amplitude = float(np.max(np.abs(centered[finite_mask])))
    if amplitude <= 1.0e-9:
        amplitude = 1.0
    centered[finite_mask] = centered[finite_mask] / amplitude
    centered[~finite_mask] = 0.0
    return centered


class SeismicWaveletExtractionDialog(QDialog):
    wellChanged = pyqtSignal(object, object)
    extractRequested = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._project_id: int | None = None
        self._project_name = ""
        self._last_result: dict | None = None
        self._is_running = False

        self.setWindowTitle("地震子波提取")
        self.resize(1180, 780)

        layout = QVBoxLayout(self)

        self.title_label = QLabel("地震子波提取")
        self.title_label.setStyleSheet("font-size: 18px; font-weight: 600; color: #154360;")
        layout.addWidget(self.title_label)

        controls_frame = QFrame()
        controls_frame.setStyleSheet(
            "QFrame {"
            "background: #f8fbfe;"
            "border: 1px solid #d8e4ef;"
            "border-radius: 4px;"
            "}"
        )
        controls_layout = QGridLayout(controls_frame)
        controls_layout.setContentsMargins(12, 10, 12, 10)
        controls_layout.setHorizontalSpacing(10)
        controls_layout.setVerticalSpacing(8)

        self.project_value_label = QLabel("-")
        self.project_value_label.setStyleSheet("font-weight: 600; color: #154360;")
        self.method_label = QLabel("提取方法")
        self.method_combo = QComboBox()
        for option in SEISMIC_WAVELET_METHOD_OPTIONS:
            self.method_combo.addItem(str(option["label"]), str(option["key"]))

        self.seismic_label = QLabel("地震体")
        self.seismic_combo = QComboBox()
        self.well_label = QLabel("井号")
        self.well_combo = QComboBox()
        self.dt_label = QLabel("时差曲线")
        self.dt_combo = QComboBox()
        self.rhob_label = QLabel("密度曲线")
        self.rhob_combo = QComboBox()

        self.constant_density_label = QLabel("常数密度(g/cc)")
        self.constant_density_spin = QDoubleSpinBox()
        self.constant_density_spin.setDecimals(3)
        self.constant_density_spin.setRange(1.0, 4.0)
        self.constant_density_spin.setSingleStep(0.01)
        self.constant_density_spin.setValue(2.35)

        self.time_shift_label = QLabel("时移(ms)")
        self.time_shift_spin = QDoubleSpinBox()
        self.time_shift_spin.setDecimals(1)
        self.time_shift_spin.setRange(-2000.0, 2000.0)
        self.time_shift_spin.setSingleStep(2.0)
        self.time_shift_spin.setValue(0.0)

        self.wavelet_length_label = QLabel("子波长度(ms)")
        self.wavelet_length_spin = QDoubleSpinBox()
        self.wavelet_length_spin.setDecimals(0)
        self.wavelet_length_spin.setRange(24.0, 320.0)
        self.wavelet_length_spin.setSingleStep(4.0)
        self.wavelet_length_spin.setValue(120.0)

        self.regularization_label = QLabel("稳定系数")
        self.regularization_spin = QDoubleSpinBox()
        self.regularization_spin.setDecimals(4)
        self.regularization_spin.setRange(0.0, 1.0)
        self.regularization_spin.setSingleStep(0.001)
        self.regularization_spin.setValue(0.05)

        self.trace_sample_label = QLabel("统计道数")
        self.trace_sample_spin = QSpinBox()
        self.trace_sample_spin.setRange(8, 512)
        self.trace_sample_spin.setSingleStep(8)
        self.trace_sample_spin.setValue(64)

        self.smoothing_label = QLabel("频谱平滑(Hz)")
        self.smoothing_spin = QDoubleSpinBox()
        self.smoothing_spin.setDecimals(1)
        self.smoothing_spin.setRange(0.0, 80.0)
        self.smoothing_spin.setSingleStep(1.0)
        self.smoothing_spin.setValue(8.0)

        self.window_mode_label = QLabel("提取时窗")
        self.window_mode_combo = QComboBox()
        self.window_mode_combo.addItem("自动时窗", "auto")
        self.window_mode_combo.addItem("自定义时窗", "custom")

        self.window_top_label = QLabel("顶部(ms)")
        self.window_top_spin = QDoubleSpinBox()
        self.window_top_spin.setDecimals(1)
        self.window_top_spin.setRange(-2000.0, 12000.0)
        self.window_top_spin.setSingleStep(10.0)
        self.window_top_spin.setValue(0.0)

        self.window_bottom_label = QLabel("底部(ms)")
        self.window_bottom_spin = QDoubleSpinBox()
        self.window_bottom_spin.setDecimals(1)
        self.window_bottom_spin.setRange(-2000.0, 12000.0)
        self.window_bottom_spin.setSingleStep(10.0)
        self.window_bottom_spin.setValue(0.0)

        self.normalize_checkbox = QCheckBox("结果按峰值归一化显示")
        self.normalize_checkbox.setChecked(True)

        self.extract_button = QPushButton("执行子波提取")
        self.close_button = QPushButton("关闭")

        controls_layout.addWidget(QLabel("当前工区"), 0, 0)
        controls_layout.addWidget(self.project_value_label, 0, 1)
        controls_layout.addWidget(self.method_label, 0, 2)
        controls_layout.addWidget(self.method_combo, 0, 3)
        controls_layout.addWidget(self.seismic_label, 0, 4)
        controls_layout.addWidget(self.seismic_combo, 0, 5)

        controls_layout.addWidget(self.well_label, 1, 0)
        controls_layout.addWidget(self.well_combo, 1, 1)
        controls_layout.addWidget(self.dt_label, 1, 2)
        controls_layout.addWidget(self.dt_combo, 1, 3)
        controls_layout.addWidget(self.rhob_label, 1, 4)
        controls_layout.addWidget(self.rhob_combo, 1, 5)

        controls_layout.addWidget(self.constant_density_label, 2, 0)
        controls_layout.addWidget(self.constant_density_spin, 2, 1)
        controls_layout.addWidget(self.wavelet_length_label, 2, 2)
        controls_layout.addWidget(self.wavelet_length_spin, 2, 3)
        controls_layout.addWidget(self.regularization_label, 2, 4)
        controls_layout.addWidget(self.regularization_spin, 2, 5)

        controls_layout.addWidget(self.time_shift_label, 3, 0)
        controls_layout.addWidget(self.time_shift_spin, 3, 1)
        controls_layout.addWidget(self.trace_sample_label, 3, 2)
        controls_layout.addWidget(self.trace_sample_spin, 3, 3)
        controls_layout.addWidget(self.smoothing_label, 3, 4)
        controls_layout.addWidget(self.smoothing_spin, 3, 5)

        controls_layout.addWidget(self.window_mode_label, 4, 0)
        controls_layout.addWidget(self.window_mode_combo, 4, 1)
        controls_layout.addWidget(self.window_top_label, 4, 2)
        controls_layout.addWidget(self.window_top_spin, 4, 3)
        controls_layout.addWidget(self.window_bottom_label, 4, 4)
        controls_layout.addWidget(self.window_bottom_spin, 4, 5)

        controls_layout.addWidget(self.normalize_checkbox, 5, 0, 1, 3)
        controls_layout.addWidget(self.extract_button, 5, 4)
        controls_layout.addWidget(self.close_button, 5, 5)
        layout.addWidget(controls_frame)

        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #5d6d7e; padding: 2px 0 4px 0;")
        layout.addWidget(self.summary_label)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_splitter.setChildrenCollapsible(False)
        top_splitter.setHandleWidth(6)
        self.wavelet_plot = pg.PlotWidget()
        self.wavelet_plot.setLabel("left", "Amp")
        self.wavelet_plot.setLabel("bottom", "Time (ms)")
        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setLabel("left", "Amp")
        self.spectrum_plot.setLabel("bottom", "Freq (Hz)")
        top_splitter.addWidget(self.wavelet_plot)
        top_splitter.addWidget(self.spectrum_plot)
        top_splitter.setStretchFactor(0, 1)
        top_splitter.setStretchFactor(1, 1)

        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        bottom_splitter.setChildrenCollapsible(False)
        bottom_splitter.setHandleWidth(6)
        self.trace_plot = pg.PlotWidget()
        self.trace_plot.setLabel("left", "Time (ms)")
        self.trace_plot.setLabel("bottom", "Amp")
        self.correlation_plot = pg.PlotWidget()
        bottom_splitter.addWidget(self.trace_plot)
        bottom_splitter.addWidget(self.correlation_plot)
        bottom_splitter.setStretchFactor(0, 1)
        bottom_splitter.setStretchFactor(1, 1)

        result_splitter = QSplitter(Qt.Orientation.Vertical)
        result_splitter.setChildrenCollapsible(False)
        result_splitter.setHandleWidth(6)
        result_splitter.addWidget(top_splitter)
        result_splitter.addWidget(bottom_splitter)
        result_splitter.setStretchFactor(0, 1)
        result_splitter.setStretchFactor(1, 1)
        layout.addWidget(result_splitter, 1)

        self.method_combo.currentIndexChanged.connect(self._handle_method_changed)
        self.window_mode_combo.currentIndexChanged.connect(self._update_window_mode_state)
        self.well_combo.currentIndexChanged.connect(self._handle_well_changed)
        self.extract_button.clicked.connect(self._emit_extract_requested)
        self.close_button.clicked.connect(self.reject)

        self._handle_method_changed()
        self.clear_result(self._default_idle_message())

    def current_project_id(self) -> int | None:
        return self._project_id

    def current_well_name(self) -> str:
        well_option = self.well_combo.currentData()
        if not isinstance(well_option, dict):
            return ""
        return str(well_option.get("well_name") or "").strip()

    def current_method_key(self) -> str:
        return str(self.method_combo.currentData() or "stat_autocorr")

    def current_method_label(self) -> str:
        return str(self.method_combo.currentText() or "地震统计法-自相关法")

    def set_method(self, method_key: str) -> None:
        normalized = str(method_key or "").strip().lower()
        for index in range(self.method_combo.count()):
            if str(self.method_combo.itemData(index) or "") == normalized:
                self.method_combo.setCurrentIndex(index)
                return

    def _method_meta(self, method_key: str | None = None) -> dict:
        return SEISMIC_WAVELET_METHOD_LOOKUP.get(str(method_key or self.current_method_key()), SEISMIC_WAVELET_METHOD_OPTIONS[0])

    def _is_joint_method(self, method_key: str | None = None) -> bool:
        return bool(self._method_meta(method_key).get("joint"))

    def _current_window_mode(self) -> str:
        return str(self.window_mode_combo.currentData() or "auto")

    def _default_idle_message(self) -> str:
        method_label = self.current_method_label()
        if self._project_id is None:
            return "请先在资源树中选择一个工区，再打开地震子波提取模块。"
        if self._is_joint_method():
            return f"当前工区: {self._project_name or '-'}，请选择地震体、井号以及 DT/RHOB 曲线后执行{method_label}。"
        return f"当前工区: {self._project_name or '-'}，请选择地震体并设置统计参数后执行{method_label}。"

    def _handle_method_changed(self) -> None:
        joint = self._is_joint_method()
        for label, widget in (
            (self.well_label, self.well_combo),
            (self.dt_label, self.dt_combo),
            (self.rhob_label, self.rhob_combo),
            (self.constant_density_label, self.constant_density_spin),
            (self.time_shift_label, self.time_shift_spin),
        ):
            label.setVisible(joint)
            widget.setVisible(joint)
        for label, widget in (
            (self.trace_sample_label, self.trace_sample_spin),
            (self.smoothing_label, self.smoothing_spin),
        ):
            label.setVisible(not joint)
            widget.setVisible(not joint)
        self._update_control_states()
        self.clear_result(self._default_idle_message())
        if joint:
            self._handle_well_changed()

    def _update_window_mode_state(self) -> None:
        use_custom = self._current_window_mode() == "custom"
        enabled = use_custom and not self._is_running and self._project_id is not None
        self.window_top_spin.setEnabled(enabled)
        self.window_bottom_spin.setEnabled(enabled)

    def _update_control_states(self) -> None:
        has_project = self._project_id is not None
        enabled = not self._is_running
        has_seismic_options = self.seismic_combo.count() > 0
        has_well_options = self.well_combo.count() > 0
        has_curve_options = self.dt_combo.count() > 0
        joint = self._is_joint_method()

        self.method_combo.setEnabled(enabled and has_project)
        self.seismic_combo.setEnabled(enabled and has_project and has_seismic_options)
        self.well_combo.setEnabled(enabled and has_project and joint and has_well_options)
        self.dt_combo.setEnabled(enabled and has_project and joint and has_curve_options)
        self.rhob_combo.setEnabled(enabled and has_project and joint and self.rhob_combo.count() > 0)
        self.constant_density_spin.setEnabled(enabled and has_project and joint)
        self.time_shift_spin.setEnabled(enabled and has_project and joint)
        self.wavelet_length_spin.setEnabled(enabled and has_project)
        self.regularization_spin.setEnabled(enabled and has_project)
        self.trace_sample_spin.setEnabled(enabled and has_project and not joint)
        self.smoothing_spin.setEnabled(enabled and has_project and not joint)
        self.window_mode_combo.setEnabled(enabled and has_project)
        self.normalize_checkbox.setEnabled(enabled and has_project)
        self.extract_button.setEnabled(
            enabled and has_project and has_seismic_options and ((not joint) or (has_well_options and has_curve_options))
        )
        self.close_button.setEnabled(not self._is_running)
        self._update_window_mode_state()

    def _reset_plot(self, plot: pg.PlotWidget, *, title: str, left_label: str, bottom_label: str, invert_y: bool = False) -> None:
        plot.clear()
        plot.showGrid(x=True, y=True, alpha=0.18 if not invert_y else 0.16)
        plot.setTitle(title)
        plot.setLabel("left", left_label)
        plot.setLabel("bottom", bottom_label)
        plot.invertY(invert_y)
        plot_item = plot.getPlotItem()
        if plot_item.legend is not None:
            plot_item.legend.scene().removeItem(plot_item.legend)
            plot_item.legend = None

    def clear_result(self, message: str | None = None) -> None:
        self._last_result = None
        meta = self._method_meta()
        self._reset_plot(self.wavelet_plot, title=str(meta["wavelet_title"]), left_label="Amp", bottom_label="Time (ms)")
        self._reset_plot(self.spectrum_plot, title="幅度谱", left_label="Amp", bottom_label="Freq (Hz)")
        self._reset_plot(self.trace_plot, title=str(meta["trace_title"]), left_label="Time (ms)", bottom_label="Amp", invert_y=True)
        self._reset_plot(
            self.correlation_plot,
            title=str(meta["diagnostic_title"]),
            left_label="Corr" if self._is_joint_method() else "Amp",
            bottom_label="Lag (ms)" if self._is_joint_method() else "Sample",
        )
        if message is not None:
            self.summary_label.setText(str(message))
        self._update_control_states()

    def set_running(self, running: bool, message: str = "") -> None:
        self._is_running = bool(running)
        if message:
            self.summary_label.setText(str(message))
        self._update_control_states()

    def set_context(
        self,
        project_id: int | None,
        project_name: str,
        seismic_options: list[dict],
        well_options: list[dict],
        preferred_seismic_id: int | None = None,
        preferred_well_name: str = "",
        message: str | None = None,
    ) -> None:
        self._project_id = int(project_id) if project_id is not None else None
        self._project_name = str(project_name or "").strip()
        self.project_value_label.setText(self._project_name or "-")

        self.seismic_combo.blockSignals(True)
        self.well_combo.blockSignals(True)
        self.seismic_combo.clear()
        self.well_combo.clear()
        for option in seismic_options:
            self.seismic_combo.addItem(str(option.get("label") or option.get("name") or "地震体"), dict(option))
        for option in well_options:
            self.well_combo.addItem(str(option.get("label") or option.get("well_name") or "井"), dict(option))
        self.seismic_combo.blockSignals(False)
        self.well_combo.blockSignals(False)

        if self.seismic_combo.count() > 0:
            target_index = 0
            if preferred_seismic_id is not None:
                for index in range(self.seismic_combo.count()):
                    option = self.seismic_combo.itemData(index)
                    if int((option or {}).get("dataset_id", -1)) == int(preferred_seismic_id):
                        target_index = index
                        break
            self.seismic_combo.setCurrentIndex(target_index)

        if self.well_combo.count() > 0:
            target_index = 0
            normalized_preferred = str(preferred_well_name or "").strip().upper().replace(" ", "")
            if normalized_preferred:
                for index in range(self.well_combo.count()):
                    option = self.well_combo.itemData(index)
                    candidate = str((option or {}).get("well_name") or "").strip().upper().replace(" ", "")
                    if candidate == normalized_preferred:
                        target_index = index
                        break
            self.well_combo.setCurrentIndex(target_index)

        self.clear_result(message or self._default_idle_message())
        if self._is_joint_method():
            self._handle_well_changed()

    def set_curve_options(
        self,
        curve_options: list[dict],
        preferred_dt_key: str = "",
        preferred_rhob_key: str = "",
    ) -> None:
        self.dt_combo.blockSignals(True)
        self.rhob_combo.blockSignals(True)
        self.dt_combo.clear()
        self.rhob_combo.clear()
        for option in curve_options:
            label = str(option.get("label") or option.get("curve_name") or "曲线")
            payload = dict(option)
            self.dt_combo.addItem(label, payload)
            self.rhob_combo.addItem(label, payload)
        self.rhob_combo.insertItem(0, "无密度曲线，使用常数密度", None)
        self.dt_combo.blockSignals(False)
        self.rhob_combo.blockSignals(False)

        if self.dt_combo.count() > 0:
            target_index = 0
            if preferred_dt_key:
                for index in range(self.dt_combo.count()):
                    option = self.dt_combo.itemData(index)
                    if str((option or {}).get("key") or "") == preferred_dt_key:
                        target_index = index
                        break
            self.dt_combo.setCurrentIndex(target_index)

        rhob_index = 0
        if preferred_rhob_key:
            for index in range(1, self.rhob_combo.count()):
                option = self.rhob_combo.itemData(index)
                if str((option or {}).get("key") or "") == preferred_rhob_key:
                    rhob_index = index
                    break
        self.rhob_combo.setCurrentIndex(rhob_index)
        self._update_control_states()

    def current_request_payload(self) -> dict:
        seismic_option = self.seismic_combo.currentData()
        well_option = self.well_combo.currentData()
        dt_option = self.dt_combo.currentData()
        rhob_option = self.rhob_combo.currentData()
        return {
            "project_id": self._project_id,
            "project_name": self._project_name,
            "method_key": self.current_method_key(),
            "seismic_option": dict(seismic_option) if isinstance(seismic_option, dict) else None,
            "well_option": dict(well_option) if isinstance(well_option, dict) else None,
            "dt_option": dict(dt_option) if isinstance(dt_option, dict) else None,
            "rhob_option": dict(rhob_option) if isinstance(rhob_option, dict) else None,
            "constant_density_gcc": float(self.constant_density_spin.value()),
            "wavelet_length_ms": float(self.wavelet_length_spin.value()),
            "regularization": float(self.regularization_spin.value()),
            "time_shift_ms": float(self.time_shift_spin.value()),
            "trace_sample_count": int(self.trace_sample_spin.value()),
            "spectrum_smoothing_hz": float(self.smoothing_spin.value()),
            "window_mode": self._current_window_mode(),
            "window_top_ms": float(self.window_top_spin.value()),
            "window_bottom_ms": float(self.window_bottom_spin.value()),
            "normalize_wavelet": bool(self.normalize_checkbox.isChecked()),
        }

    def _handle_well_changed(self) -> None:
        if self._project_id is None or not self._is_joint_method():
            return
        self.wellChanged.emit(self._project_id, self.current_well_name())

    def _emit_extract_requested(self) -> None:
        self.extractRequested.emit(self.current_request_payload())

    def set_result(self, result: dict) -> None:
        self._last_result = dict(result)
        self.set_method(str(result.get("extraction_method") or self.current_method_key()))
        self.set_running(False)

        method_key = str(result.get("extraction_method") or self.current_method_key())
        method_label = str(result.get("extraction_method_label") or self.current_method_label())
        meta = self._method_meta(method_key)

        wavelet_time_ms = np.asarray(result.get("wavelet_time_ms", []), dtype=np.float64)
        wavelet = np.asarray(result.get("wavelet_display", result.get("wavelet", [])), dtype=np.float64)
        spectrum_freq_hz = np.asarray(result.get("spectrum_freq_hz", []), dtype=np.float64)
        spectrum_amplitude = np.asarray(result.get("spectrum_amplitude", []), dtype=np.float64)
        target_freq_hz = np.asarray(result.get("target_spectrum_freq_hz", []), dtype=np.float64)
        target_spectrum = np.asarray(result.get("target_spectrum_amplitude", []), dtype=np.float64)
        matched_spectrum = np.asarray(result.get("matched_spectrum_amplitude", []), dtype=np.float64)
        spectrum_residual = np.asarray(result.get("spectrum_residual", []), dtype=np.float64)
        samples_ms = np.asarray(result.get("seismic_samples_ms", []), dtype=np.float64)
        seismic_trace = np.asarray(result.get("seismic_trace_norm", []), dtype=np.float64)
        modeled_trace = np.asarray(result.get("modeled_trace_norm", []), dtype=np.float64)
        lag_ms = np.asarray(result.get("lag_scan_ms", []), dtype=np.float64)
        lag_correlation = np.asarray(result.get("lag_scan_correlation", []), dtype=np.float64)
        autocorr_lag_ms = np.asarray(result.get("autocorr_lag_ms", []), dtype=np.float64)
        autocorr_values = np.asarray(result.get("autocorr_values", []), dtype=np.float64)

        self._reset_plot(self.wavelet_plot, title=str(meta["wavelet_title"]), left_label="Amp", bottom_label="Time (ms)")
        if wavelet_time_ms.size and wavelet.size == wavelet_time_ms.size:
            self.wavelet_plot.plot(wavelet_time_ms, wavelet, pen=pg.mkPen("#7c3aed", width=1.7))
            self.wavelet_plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, movable=False, pen=pg.mkPen("#9aa4b2", width=0.8)))

        self._reset_plot(self.spectrum_plot, title="幅度谱", left_label="Amp", bottom_label="Freq (Hz)")
        self.spectrum_plot.getPlotItem().addLegend(offset=(8, 8))
        if spectrum_freq_hz.size and spectrum_amplitude.size == spectrum_freq_hz.size:
            self.spectrum_plot.plot(spectrum_freq_hz, spectrum_amplitude, pen=pg.mkPen("#0f766e", width=1.6), name="提取子波")
        if target_freq_hz.size and target_spectrum.size == target_freq_hz.size:
            self.spectrum_plot.plot(target_freq_hz, target_spectrum, pen=pg.mkPen("#64748b", width=1.3), name="目标谱")
        if matched_spectrum.size and target_freq_hz.size == matched_spectrum.size:
            self.spectrum_plot.plot(target_freq_hz, matched_spectrum, pen=pg.mkPen("#e11d48", width=1.2), name="匹配谱")

        self._reset_plot(self.trace_plot, title=str(meta["trace_title"]), left_label="Time (ms)", bottom_label="Amp", invert_y=True)
        trace_item = self.trace_plot.getPlotItem()
        trace_item.addLegend(offset=(8, 8))
        self.trace_plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, movable=False, pen=pg.mkPen("#8b95a1", width=0.8)))
        if samples_ms.size and seismic_trace.size == samples_ms.size:
            self.trace_plot.plot(seismic_trace, samples_ms, pen=pg.mkPen("#1f2937", width=1.4), name="地震道")
        if samples_ms.size and modeled_trace.size == samples_ms.size:
            self.trace_plot.plot(modeled_trace, samples_ms, pen=pg.mkPen("#d9480f", width=1.4), name="拟合道")
        self.trace_plot.setXRange(-1.2, 1.2, padding=0.05)

        diagnostic_title = str(meta["diagnostic_title"])
        if method_key == "well_seismic_joint":
            self._reset_plot(self.correlation_plot, title=diagnostic_title, left_label="Corr", bottom_label="Lag (ms)")
            if lag_ms.size and lag_correlation.size == lag_ms.size:
                self.correlation_plot.plot(lag_ms, lag_correlation, pen=pg.mkPen("#2563eb", width=1.6))
                best_shift_ms = float(result.get("best_shift_ms") or 0.0)
                best_correlation = float(result.get("best_correlation") or 0.0)
                self.correlation_plot.addItem(
                    pg.ScatterPlotItem(
                        [best_shift_ms],
                        [best_correlation],
                        size=10,
                        pen=pg.mkPen("#b91c1c", width=1.0),
                        brush=pg.mkBrush("#ef4444"),
                    )
                )
                self.correlation_plot.addItem(
                    pg.InfiniteLine(pos=best_shift_ms, angle=90, movable=False, pen=pg.mkPen("#ef4444", width=0.8))
                )
        elif method_key == "stat_spectrum_match":
            self._reset_plot(self.correlation_plot, title=diagnostic_title, left_label="Residual", bottom_label="Freq (Hz)")
            if target_freq_hz.size and spectrum_residual.size == target_freq_hz.size:
                self.correlation_plot.addItem(pg.InfiniteLine(pos=0.0, angle=0, movable=False, pen=pg.mkPen("#8b95a1", width=0.8)))
                self.correlation_plot.plot(target_freq_hz, spectrum_residual, pen=pg.mkPen("#2563eb", width=1.6))
        else:
            self._reset_plot(self.correlation_plot, title=diagnostic_title, left_label="Amp", bottom_label="Lag (ms)")
            if autocorr_lag_ms.size and autocorr_values.size == autocorr_lag_ms.size:
                self.correlation_plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, movable=False, pen=pg.mkPen("#8b95a1", width=0.8)))
                self.correlation_plot.plot(autocorr_lag_ms, autocorr_values, pen=pg.mkPen("#2563eb", width=1.6))

        dominant_frequency = float(result.get("dominant_frequency_hz") or 0.0)
        extraction_top = float(result.get("extraction_top_ms") or 0.0)
        extraction_bottom = float(result.get("extraction_bottom_ms") or 0.0)
        stabilization = float(result.get("regularization") or 0.0)
        if method_key == "well_seismic_joint":
            self.summary_label.setText(
                "\n".join(
                    [
                        f"工区: {result.get('project_name', '-')}",
                        f"井号: {result.get('well_name', '-')} / 地震体: {result.get('seismic_dataset_name', '-')}",
                        f"提取方法: {method_label}，稳定系数 {stabilization:.4f}",
                        f"井旁地震道位置: Inline {float(result.get('selected_inline') or 0.0):.2f} / Crossline {float(result.get('selected_crossline') or 0.0):.2f}",
                        f"提取时窗: {extraction_top:.1f} - {extraction_bottom:.1f} ms，子波长度 {float(result.get('wavelet_length_ms') or 0.0):.1f} ms",
                        f"当前相关系数: {float(result.get('current_correlation') or 0.0):.3f}，最佳相关系数 {float(result.get('best_correlation') or 0.0):.3f}，最佳时移 {float(result.get('best_shift_ms') or 0.0):.1f} ms，主频估计 {dominant_frequency:.1f} Hz",
                    ]
                )
            )
            return

        self.summary_label.setText(
            "\n".join(
                [
                    f"工区: {result.get('project_name', '-')}",
                    f"地震体: {result.get('seismic_dataset_name', '-')}",
                    f"提取方法: {method_label}，稳定系数 {stabilization:.4f}，频谱平滑 {float(result.get('spectrum_smoothing_hz') or 0.0):.1f} Hz",
                    f"提取时窗: {extraction_top:.1f} - {extraction_bottom:.1f} ms，子波长度 {float(result.get('wavelet_length_ms') or 0.0):.1f} ms",
                    f"统计道数: 已使用 {int(result.get('used_trace_count') or 0)} / 请求 {int(result.get('trace_sample_count') or 0)}，采样间隔 {float(result.get('sample_interval_ms') or 0.0):.3f} ms",
                    f"主频估计: {dominant_frequency:.1f} Hz",
                ]
            )
        )
