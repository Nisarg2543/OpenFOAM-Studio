"""Non-Blocking Asynchronous Worker Pool (`QThreadPool` / `QRunnable`) for OpenFOAM Studio.

Offloads CPU- and I/O-bound CAE tasks (Gmsh 3D tetrahedral meshing, 30-case benchmark
verification, 25-point Pareto response surfaces, and OpenFOAM ASCII field parsing) off
the main Qt GUI thread while streaming progress percentages to the status bar so the
3D PyVista/VTK viewport stays responsive at 60 FPS.
"""

import inspect
import traceback
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot


class WorkerSignals(QObject):
    """Qt signals emitted by background QRunnable tasks back onto the main GUI thread."""
    started = Signal(str)
    progress = Signal(int, str)
    result_ready = Signal(object)
    error = Signal(str)
    finished = Signal(str)


class AsyncTaskRunnable(QRunnable):
    """Generic QRunnable wrapper executing a callable on QThreadPool with progress reporting."""

    def __init__(self, task_name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any):
        super().__init__()
        self.setAutoDelete(True)
        self.task_name = task_name
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        self.signals.started.emit(self.task_name)
        try:
            sig = inspect.signature(self.fn)
            if "progress_cb" in sig.parameters:
                result = self.fn(
                    *self.args,
                    progress_cb=lambda pct, msg="": self.signals.progress.emit(int(pct), str(msg)),
                    **self.kwargs,
                )
            else:
                self.signals.progress.emit(25, f"Running {self.task_name}...")
                result = self.fn(*self.args, **self.kwargs)
            self.signals.progress.emit(100, f"{self.task_name} complete")
            self.signals.result_ready.emit(result)
        except Exception as exc:
            tb = traceback.format_exc()
            self.signals.error.emit(f"{exc}\n{tb}")
        finally:
            self.signals.finished.emit(self.task_name)


class AsyncWorkerManager(QObject):
    """Centralized background task scheduler backed by a dedicated QThreadPool."""

    task_started = Signal(str)
    task_progress = Signal(int, str)
    task_error = Signal(str)
    task_finished = Signal(str)

    def __init__(self, parent: Optional[QObject] = None, max_threads: int = 4):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(max(1, max_threads))
        self._active_runnables: list[AsyncTaskRunnable] = []

    @property
    def active_thread_count(self) -> int:
        return self.pool.activeThreadCount()

    def submit(
        self,
        task_name: str,
        fn: Callable[..., Any],
        on_result: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncTaskRunnable:
        """Submit a background task to the thread pool and connect result/progress callbacks."""
        runnable = AsyncTaskRunnable(task_name, fn, *args, **kwargs)
        self._active_runnables.append(runnable)

        runnable.signals.started.connect(self.task_started.emit)
        runnable.signals.progress.connect(self.task_progress.emit)
        runnable.signals.error.connect(self.task_error.emit)
        if on_result is not None:
            runnable.signals.result_ready.connect(on_result)
        if on_error is not None:
            runnable.signals.error.connect(on_error)

        def _cleanup(name: str, r: AsyncTaskRunnable = runnable) -> None:
            if r in self._active_runnables:
                self._active_runnables.remove(r)
            self.task_finished.emit(name)

        runnable.signals.finished.connect(_cleanup)
        self.pool.start(runnable)
        return runnable

    def wait_for_done(self, timeout_ms: int = 30000) -> bool:
        """Wait until all queued QRunnables finish (used for clean shutdown and deterministic tests)."""
        return self.pool.waitForDone(timeout_ms)
