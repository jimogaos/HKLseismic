from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox, QProgressDialog, QWidget

try:
    from task_scheduler_layer import QtWorkerTaskScheduler, WorkerTaskHandle
except ImportError:
    from .task_scheduler_layer import QtWorkerTaskScheduler, WorkerTaskHandle


@dataclass(frozen=True)
class ProgressDialogSpec:
    initial_message: str
    window_title: str
    busy_message: str
    cancel_button_text: str | None = "取消"


@dataclass
class ProgressTaskBinding:
    dialog: QProgressDialog
    task: WorkerTaskHandle


class ProgressTaskUiBridge:
    def __init__(self, owner: QWidget, scheduler: QtWorkerTaskScheduler):
        self.owner = owner
        self.scheduler = scheduler

    def start_progress_task(
        self,
        *,
        has_active_task: bool,
        worker,
        spec: ProgressDialogSpec,
        progress_slot=None,
        finished_slot=None,
        failed_slot=None,
        cancelled_slot=None,
        cancel_slot=None,
        cleanup_slot=None,
    ) -> ProgressTaskBinding | None:
        if has_active_task:
            QMessageBox.information(self.owner, "提示", str(spec.busy_message))
            return None

        dialog = QProgressDialog(str(spec.initial_message), spec.cancel_button_text, 0, 100, self.owner)
        dialog.setWindowTitle(str(spec.window_title))
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        if spec.cancel_button_text is None:
            dialog.setCancelButton(None)
        dialog.setValue(0)
        if cancel_slot is not None:
            dialog.canceled.connect(cancel_slot)
        dialog.show()

        task = self.scheduler.start(
            worker=worker,
            progress_slot=progress_slot,
            finished_slot=finished_slot,
            failed_slot=failed_slot,
            cancelled_slot=cancelled_slot,
            cleanup_slot=cleanup_slot,
        )
        return ProgressTaskBinding(dialog=dialog, task=task)

    @staticmethod
    def update_progress_dialog(
        dialog: QProgressDialog | None,
        value: int,
        message: str,
        fallback_message: str,
    ) -> None:
        if dialog is None:
            return
        dialog.setLabelText(str(message or fallback_message))
        dialog.setValue(int(max(0, min(100, value))))

    @staticmethod
    def close_progress_dialog(
        dialog: QProgressDialog | None,
        *,
        label_text: str | None = None,
        value: int | None = None,
    ) -> None:
        if dialog is None:
            return
        if label_text is not None:
            dialog.setLabelText(str(label_text))
        if value is not None:
            dialog.setValue(int(max(0, min(100, value))))
        dialog.close()
        dialog.deleteLater()
