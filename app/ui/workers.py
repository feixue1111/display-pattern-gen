"""Background rendering and export workers.

Uses :class:`QRunnable` with the global :class:`QThreadPool` rather than
hand-managed ``QThread`` + ``moveToThread``.

Why: on PySide6 6.8.1.1 (Windows, Python 3.12) a manually owned QThread
aborts the process in ``Qt6Core.dll`` with ``c0000409``
(FAST_FAIL_STACK_COOKIE_CHECK_FAILURE) during interpreter shutdown, even when
the thread is joined and all work completed.  A minimal three-line QThread
reproducer shows the same crash, so it is an environment defect rather than
an application one.  QRunnable tasks are owned by the pool, which Qt tears
down correctly, and the identical workload runs cleanly.

Signals live on a separate QObject because QRunnable is not a QObject.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from app.core.config import ProjectConfig
from app.core.export.filename import build_filename
from app.core.export.writer import ExportJob, export
from app.core.pipeline import render_project
from app.utils.errors import AppError, PipelineCancelled

logger = logging.getLogger(__name__)


class _RenderSignals(QObject):
    finished = Signal(object)  # npt.NDArray[np.uint16]
    failed = Signal(str, str)  # message, suggestion
    elapsed = Signal(float)


class _ExportSignals(QObject):
    progress = Signal(float, str)
    finished = Signal(list)  # list[ExportResult]
    failed = Signal(str, str)


class RenderWorker(QRunnable):
    """Renders one project off the UI thread."""

    def __init__(self, config: ProjectConfig) -> None:
        super().__init__()
        self._config = config
        self._cancelled = False
        self.signals = _RenderSignals()
        #: Compatibility aliases so callers can connect either name.
        self.finished = self.signals.finished
        self.failed = self.signals.failed
        self.elapsed = self.signals.elapsed
        self.setAutoDelete(False)

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            if self._cancelled:
                raise PipelineCancelled()
            result = render_project(self._config)
            if self._cancelled:
                raise PipelineCancelled()
            self.signals.elapsed.emit(result.elapsed_s)
            self.signals.finished.emit(result.image)
        except PipelineCancelled:
            self.signals.failed.emit("渲染已取消。", "")
        except AppError as exc:
            logger.warning("render failed: %s", exc)
            self.signals.failed.emit(exc.message, exc.suggestion)
        except Exception as exc:
            logger.exception("unexpected render failure")
            self.signals.failed.emit(
                f"渲染时发生未预期的错误：{exc}",
                "请查看 logs/app.log 获取详细信息，并尝试简化图层后重试。",
            )


class ExportWorker(QRunnable):
    """Writes a rendered image in every requested format."""

    def __init__(self, job: ExportJob) -> None:
        super().__init__()
        self._job = job
        self._cancelled = False
        self.signals = _ExportSignals()
        self.progress = self.signals.progress
        self.finished = self.signals.finished
        self.failed = self.signals.failed
        self.setAutoDelete(False)

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            results = export(
                self._job,
                progress=lambda fraction, message: self.signals.progress.emit(
                    fraction, message
                ),
                cancel=lambda: self._cancelled,
            )
            self.signals.finished.emit(results)
        except PipelineCancelled:
            self.signals.failed.emit("导出已取消。", "")
        except AppError as exc:
            logger.warning("export failed: %s", exc)
            self.signals.failed.emit(exc.message, exc.suggestion)
        except Exception as exc:
            logger.exception("unexpected export failure")
            self.signals.failed.emit(
                f"导出时发生未预期的错误：{exc}",
                "请查看 logs/app.log，并确认输出目录可写。",
            )


class WorkerHandle:
    """Tracks a pool task so the caller can cancel it and wait on shutdown."""

    _pool = QThreadPool.globalInstance()

    def __init__(self, worker: QRunnable) -> None:
        self.worker = worker
        self._done = False
        worker.finished.connect(self._mark_done)  # type: ignore[attr-defined]
        worker.failed.connect(self._mark_done)  # type: ignore[attr-defined]

    def _mark_done(self, *_args: object) -> None:
        self._done = True

    def start(self) -> None:
        self.__class__._pool.start(self.worker)

    def cancel(self) -> None:
        cancel = getattr(self.worker, "cancel", None)
        if callable(cancel):
            cancel()

    def is_running(self) -> bool:
        return not self._done

    def wait(self, msecs: int = 5000) -> bool:
        """Ask the task to stop and block until the pool reports completion."""
        self.cancel()
        return self.__class__._pool.waitForDone(msecs)


def make_export_job(
    image: npt.NDArray[np.uint16],
    config: ProjectConfig,
    out_dir: Path,
    *,
    index: int = 1,
) -> ExportJob:
    """Construct an :class:`ExportJob` from a rendered image and a project."""
    pattern_id = next(
        (layer.type for layer in config.layers if layer.visible), "solid"
    )
    base_name = build_filename(
        config.export.filename_template,
        pattern=pattern_id,
        width=config.resolution.width,
        height=config.resolution.height,
        bit_depth=config.bit_depth,
        index=index,
        seed=config.random_seed,
    )
    return ExportJob(
        image=image,
        out_dir=out_dir,
        base_name=base_name,
        bit_depth=config.bit_depth,
        color_mode=config.color_mode,
        formats=tuple(config.export.formats),
        jpeg_quality=config.export.jpeg_quality,
        png_compress=config.export.png_compress,
        sixteen_bit_align=config.export.sixteen_bit_align,
    )


def elapsed_since(started: float) -> float:
    return time.perf_counter() - started
