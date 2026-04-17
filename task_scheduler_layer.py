from __future__ import annotations

import itertools
import os
import threading
import weakref
from dataclasses import dataclass
from enum import IntEnum

from PyQt6.QtCore import QObject, QRunnable, QThread, QThreadPool, QTimer


class TaskPriority(IntEnum):
    LOW = -50
    NORMAL = 0
    HIGH = 50
    INTERACTIVE_REFINE = 100
    INTERACTIVE_PREVIEW = 200
    CRITICAL = 300


class TaskRenderTier:
    PREVIEW = "preview"
    REFINEMENT = "refinement"
    BACKGROUND = "background"


@dataclass
class WorkerTaskHandle:
    worker: QObject
    thread: QThread | None = None
    task_id: int = 0
    task_key: str = ""
    priority: int = 0
    render_tier: str = ""
    pooled: bool = False


@dataclass
class _ScheduledTaskRequest:
    handle: WorkerTaskHandle
    priority: int
    render_tier: str
    progress_slot: object = None
    finished_slot: object = None
    failed_slot: object = None
    cancelled_slot: object = None
    cleanup_slot: object = None


class _WorkerRunnable(QRunnable):
    def __init__(self, scheduler: "QtWorkerTaskScheduler", request: _ScheduledTaskRequest):
        super().__init__()
        self.setAutoDelete(True)
        self._scheduler_ref = weakref.ref(scheduler)
        self._request = request

    def run(self) -> None:
        scheduler = self._scheduler_ref()
        if scheduler is None:
            return
        request = self._request
        if scheduler._is_task_cancelled(request.handle.task_id):
            scheduler._notify_cancelled_without_signal(request.handle.task_id)
            return
        try:
            request.handle.worker.run()
        except Exception as exc:
            if scheduler._is_task_cancelled(request.handle.task_id):
                scheduler._notify_cancelled_without_signal(request.handle.task_id)
                return
            worker = request.handle.worker
            if hasattr(worker, "failed"):
                try:
                    worker.failed.emit(str(exc).strip() or repr(exc))
                    return
                except Exception:
                    pass
            scheduler._notify_failed_without_signal(request.handle.task_id, str(exc).strip() or repr(exc))


class QtWorkerTaskScheduler(QObject):
    _shared_pool: QThreadPool | None = None
    _id_counter = itertools.count(1)

    def __init__(self, owner: QObject):
        super().__init__(owner)
        self.owner = owner
        self._lock = threading.RLock()
        self._legacy_threads: dict[int, WorkerTaskHandle] = {}
        self._active_requests: dict[str, _ScheduledTaskRequest] = {}
        self._pending_requests: dict[str, _ScheduledTaskRequest] = {}
        self._requests_by_id: dict[int, _ScheduledTaskRequest] = {}
        self._completed_request_ids: set[int] = set()
        self._cancelled_request_ids: set[int] = set()
        self._pool = self._resolve_pool()

    @classmethod
    def _resolve_pool(cls) -> QThreadPool:
        if cls._shared_pool is None:
            pool = QThreadPool.globalInstance()
            target_threads = max(2, min(8, (os.cpu_count() or 4)))
            if pool.maxThreadCount() < target_threads:
                pool.setMaxThreadCount(target_threads)
            cls._shared_pool = pool
        return cls._shared_pool

    def start(
        self,
        *,
        worker: QObject,
        progress_slot=None,
        finished_slot=None,
        failed_slot=None,
        cancelled_slot=None,
        cleanup_slot=None,
    ) -> WorkerTaskHandle:
        thread = QThread(self.owner)
        handle = WorkerTaskHandle(worker=worker, thread=thread, pooled=False)
        task_id = int(next(self._id_counter))
        handle.task_id = task_id
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        if progress_slot is not None and hasattr(worker, "progressChanged"):
            worker.progressChanged.connect(progress_slot)
        if finished_slot is not None and hasattr(worker, "finished"):
            worker.finished.connect(finished_slot)
            worker.finished.connect(thread.quit)
        if failed_slot is not None and hasattr(worker, "failed"):
            worker.failed.connect(failed_slot)
            worker.failed.connect(thread.quit)
        if cancelled_slot is not None and hasattr(worker, "cancelled"):
            worker.cancelled.connect(cancelled_slot)
            worker.cancelled.connect(thread.quit)
        if cleanup_slot is not None:
            thread.finished.connect(cleanup_slot)
        thread.start()
        with self._lock:
            self._legacy_threads[task_id] = handle
        return handle

    def submit(
        self,
        *,
        task_key: str,
        worker: QObject,
        priority: int = int(TaskPriority.NORMAL),
        render_tier: str = TaskRenderTier.BACKGROUND,
        progress_slot=None,
        finished_slot=None,
        failed_slot=None,
        cancelled_slot=None,
        cleanup_slot=None,
        cancel_running: bool = True,
        merge_latest: bool = True,
    ) -> WorkerTaskHandle:
        resolved_task_key = str(task_key or "").strip()
        if not resolved_task_key:
            raise ValueError("task_key is required for scheduled worker tasks.")

        handle = WorkerTaskHandle(
            worker=worker,
            thread=None,
            task_id=int(next(self._id_counter)),
            task_key=resolved_task_key,
            priority=int(priority),
            render_tier=str(render_tier or TaskRenderTier.BACKGROUND),
            pooled=True,
        )
        request = _ScheduledTaskRequest(
            handle=handle,
            priority=int(priority),
            render_tier=str(render_tier or TaskRenderTier.BACKGROUND),
            progress_slot=progress_slot,
            finished_slot=finished_slot,
            failed_slot=failed_slot,
            cancelled_slot=cancelled_slot,
            cleanup_slot=cleanup_slot,
        )
        self._wire_scheduled_request(request)

        with self._lock:
            previous_pending = self._pending_requests.get(resolved_task_key)
            if merge_latest and previous_pending is not None:
                self._pending_requests[resolved_task_key] = request
                self._requests_by_id[handle.task_id] = request
                self._dispose_request_later(previous_pending)
            else:
                self._pending_requests.setdefault(resolved_task_key, request)
                self._requests_by_id[handle.task_id] = request

            active_request = self._active_requests.get(resolved_task_key)
            if active_request is None:
                next_request = self._pending_requests.pop(resolved_task_key, request)
                self._start_scheduled_request(next_request)
                return handle

            should_cancel_active = bool(cancel_running)
            if request.render_tier == TaskRenderTier.PREVIEW and active_request.render_tier == TaskRenderTier.REFINEMENT:
                should_cancel_active = True
            elif request.render_tier == TaskRenderTier.REFINEMENT and active_request.render_tier == TaskRenderTier.PREVIEW:
                should_cancel_active = False

            if should_cancel_active:
                self.request_cancel(active_request.handle)
            return handle

    def cancel_task(self, task_key: str) -> None:
        resolved_task_key = str(task_key or "").strip()
        if not resolved_task_key:
            return
        with self._lock:
            pending_request = self._pending_requests.pop(resolved_task_key, None)
            active_request = self._active_requests.get(resolved_task_key)
        if pending_request is not None:
            self.request_cancel(pending_request.handle)
            self._dispose_request_later(pending_request)
        if active_request is not None:
            self.request_cancel(active_request.handle)

    def _wire_scheduled_request(self, request: _ScheduledTaskRequest) -> None:
        worker = request.handle.worker
        if request.progress_slot is not None and hasattr(worker, "progressChanged"):
            worker.progressChanged.connect(request.progress_slot)
        if hasattr(worker, "finished"):
            if request.finished_slot is not None:
                worker.finished.connect(request.finished_slot)
            worker.finished.connect(
                lambda *args, task_id=request.handle.task_id: self._complete_scheduled_request(task_id)
            )
        if hasattr(worker, "failed"):
            if request.failed_slot is not None:
                worker.failed.connect(request.failed_slot)
            worker.failed.connect(
                lambda *args, task_id=request.handle.task_id: self._complete_scheduled_request(task_id)
            )
        if hasattr(worker, "cancelled"):
            if request.cancelled_slot is not None:
                worker.cancelled.connect(request.cancelled_slot)
            worker.cancelled.connect(
                lambda *args, task_id=request.handle.task_id: self._complete_scheduled_request(task_id)
            )

    def _start_scheduled_request(self, request: _ScheduledTaskRequest) -> None:
        with self._lock:
            self._active_requests[request.handle.task_key] = request
        self._pool.start(_WorkerRunnable(self, request), int(request.priority))

    def _complete_scheduled_request(self, task_id: int) -> None:
        next_request: _ScheduledTaskRequest | None = None
        completed_request: _ScheduledTaskRequest | None = None
        with self._lock:
            if task_id in self._completed_request_ids:
                return
            self._completed_request_ids.add(task_id)
            completed_request = self._requests_by_id.pop(task_id, None)
            if completed_request is None:
                return
            task_key = completed_request.handle.task_key
            active_request = self._active_requests.get(task_key)
            if active_request is not None and active_request.handle.task_id == task_id:
                self._active_requests.pop(task_key, None)
                next_request = self._pending_requests.pop(task_key, None)
            elif task_key in self._pending_requests and self._pending_requests[task_key].handle.task_id == task_id:
                self._pending_requests.pop(task_key, None)

        if completed_request is not None:
            if completed_request.cleanup_slot is not None:
                QTimer.singleShot(0, completed_request.cleanup_slot)
            self._dispose_request_later(completed_request)
        if next_request is not None:
            self._start_scheduled_request(next_request)

    def _notify_failed_without_signal(self, task_id: int, message: str) -> None:
        with self._lock:
            request = self._requests_by_id.get(task_id)
        if request is not None and request.failed_slot is not None:
            QTimer.singleShot(0, lambda: request.failed_slot(str(message)))
        self._complete_scheduled_request(task_id)

    def _notify_cancelled_without_signal(self, task_id: int) -> None:
        with self._lock:
            request = self._requests_by_id.get(task_id)
        if request is not None and request.cancelled_slot is not None:
            QTimer.singleShot(0, request.cancelled_slot)
        self._complete_scheduled_request(task_id)

    def _is_task_cancelled(self, task_id: int) -> bool:
        with self._lock:
            return task_id in self._cancelled_request_ids

    def _dispose_request_later(self, request: _ScheduledTaskRequest) -> None:
        handle = request.handle
        QTimer.singleShot(0, lambda: self.dispose(handle))

    def request_cancel(self, task: WorkerTaskHandle | None) -> None:
        if task is None:
            return
        if task.pooled and task.task_id:
            with self._lock:
                self._cancelled_request_ids.add(int(task.task_id))
        try:
            if hasattr(task.worker, "request_cancel"):
                task.worker.request_cancel()
        except Exception:
            pass
        try:
            if task.thread is not None:
                task.thread.requestInterruption()
        except Exception:
            pass

    def dispose(self, task: WorkerTaskHandle | None) -> None:
        if task is None:
            return
        with self._lock:
            if task.task_id:
                self._legacy_threads.pop(int(task.task_id), None)
                self._requests_by_id.pop(int(task.task_id), None)
                self._completed_request_ids.discard(int(task.task_id))
                self._cancelled_request_ids.discard(int(task.task_id))
        try:
            task.worker.deleteLater()
        except Exception:
            pass
        try:
            if task.thread is not None:
                task.thread.deleteLater()
        except Exception:
            pass
