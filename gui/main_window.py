"""Main application window and navigation."""

from __future__ import annotations

import collections
from typing import List

from PySide6 import QtCore, QtGui, QtWidgets

from config import AppConfig
from core.arena import ArenaCalibration
from core.pipeline import ProcessingPipeline, SessionResults
from .arena_calibrator import ArenaCalibratorView
from .video_selector import VideoSelectorView


class MainWindow(QtWidgets.QMainWindow):
    """Top-level window containing navigation between screens."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.setWindowTitle("Gerbil OFT")
        self.resize(1280, 720)

        self.stack = QtWidgets.QStackedWidget()
        self.setCentralWidget(self.stack)

        self.video_queue: list[str] = []
        self.current_index: int = -1

        self.pipeline = ProcessingPipeline(self.config)
        self._pipeline_threads: List[QtCore.QThread] = []
        self._pipeline_workers: List["PipelineWorker"] = []
        self._pending_calibrations: collections.deque[ArenaCalibration] = collections.deque()
        self._pipeline_running: bool = False

        self.video_selector = VideoSelectorView(self.on_videos_selected, self.config)
        self.arena_calibrator = ArenaCalibratorView(self.config, self.on_calibration_confirmed)
        self.analyze_view = AnalyzeView()

        self.stack.addWidget(self.video_selector)
        self.stack.addWidget(self.arena_calibrator)
        self.stack.addWidget(self.analyze_view)

    def on_videos_selected(self, video_paths: list[str]) -> None:
        """Handle transition from video selection to arena calibration."""
        self.video_queue = video_paths
        self.current_index = -1
        self._open_next_video()

    def _open_next_video(self) -> None:
        self.current_index += 1
        if self.current_index >= len(self.video_queue):
            self.analyze_view.set_summary(len(self.video_queue))
            self.stack.setCurrentWidget(self.analyze_view)
            return

        video_path = self.video_queue[self.current_index]
        frame = self._extract_preview_frame(video_path)
        if frame is None:
            self.current_index -= 1
            QtWidgets.QMessageBox.critical(
                self,
                "Failed to load video",
                f"Could not read a frame from:\n{video_path}\nPlease choose another file.",
            )
            self.stack.setCurrentWidget(self.video_selector)
            return

        self.arena_calibrator.load_video(
            video_path,
            frame,
            (self.current_index + 1, len(self.video_queue)),
        )
        self.stack.setCurrentWidget(self.arena_calibrator)

    def _extract_preview_frame(self, video_path: str):
        """Grab the first frame for calibration preview.

        Reading frame 0 is always fast (it is a keyframe for any codec).
        Seeking to a middle frame in long H.264 recordings forces OpenCV to
        decode every preceding frame on macOS/AVFoundation, which freezes the
        UI for potentially minutes.
        """
        try:
            import cv2
        except ImportError:
            QtWidgets.QMessageBox.critical(
                self,
                "OpenCV missing",
                "OpenCV is required to read videos. Install opencv-python and retry.",
            )
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None

        # Convert BGR OpenCV frame → RGB QImage
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        from PySide6.QtGui import QImage

        return QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()

    def on_calibration_confirmed(self, calibration: ArenaCalibration) -> None:
        """Queue calibration for processing and move to the next video."""
        self._pending_calibrations.append(calibration)
        self._try_start_next_pipeline()
        self._open_next_video()

    def _try_start_next_pipeline(self) -> None:
        """Start the next queued pipeline job only if none is currently running."""
        if self._pipeline_running or not self._pending_calibrations:
            return
        calibration = self._pending_calibrations.popleft()
        self._pipeline_running = True
        pending = len(self._pending_calibrations)
        video_name = calibration.video_path.name if calibration.video_path else "video"
        if pending:
            self.statusBar().showMessage(f"Обрабатываем: {video_name}… (в очереди ещё {pending})")
        self._start_pipeline(calibration)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Warn user and wait for running pipeline before closing."""
        if self._pipeline_running or self._pending_calibrations:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Обработка в процессе",
                "DLC inference ещё работает. Закрыть и прервать обработку?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            )
            if reply == QtWidgets.QMessageBox.No:
                event.ignore()
                return
        self._pending_calibrations.clear()
        for thread in list(self._pipeline_threads):
            thread.quit()
            thread.wait(5000)
            if thread.isRunning():
                thread.terminate()
                thread.wait()
        super().closeEvent(event)

    def _start_pipeline(self, calibration: ArenaCalibration) -> None:
        video_name = calibration.video_path.name if calibration.video_path else "video"
        self.statusBar().showMessage(f"Обрабатываем: {video_name}…")

        worker = PipelineWorker(self.pipeline, calibration)
        thread = QtCore.QThread()  # без родителя — lifetime управляем вручную
        worker.moveToThread(thread)

        dispatcher = _PipelineDispatcher(self, thread, worker)
        worker.finished.connect(dispatcher.on_success)
        worker.failed.connect(dispatcher.on_failure)
        thread.started.connect(worker.run)
        thread.start()
        self._pipeline_threads.append(thread)
        self._pipeline_workers.append(worker)

    def _teardown_thread(self, thread: QtCore.QThread, worker: "PipelineWorker") -> None:
        thread.quit()
        thread.wait()
        if thread in self._pipeline_threads:
            self._pipeline_threads.remove(thread)
        if worker in self._pipeline_workers:
            self._pipeline_workers.remove(worker)
        self._pipeline_running = False
        self._try_start_next_pipeline()


class AnalyzeView(QtWidgets.QWidget):
    """Placeholder screen shown after calibrating all videos."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout()
        self.summary = QtWidgets.QLabel("Nothing to analyze yet.")
        self.summary.setAlignment(QtCore.Qt.AlignCenter)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        hint = QtWidgets.QLabel("You can now run downstream analysis or return to video selection.")
        hint.setAlignment(QtCore.Qt.AlignCenter)
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.setLayout(layout)

    def set_summary(self, total_videos: int) -> None:
        self.summary.setText(
            f"Calibrated {total_videos} video(s). Proceed to analysis from the main menu or rerun selection."
        )


class GerbilOFTApp:
    """Application bootstrapper for the Gerbil OFT GUI."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.qt_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.window = MainWindow(self.config)

    def run(self) -> None:
        """Enter the Qt event loop."""
        self.window.show()
        self.qt_app.exec()


class _PipelineDispatcher(QtCore.QObject):
    """Receives worker signals in the main thread.

    This object is created in the main thread (as a child of MainWindow) and
    never moved elsewhere.  Because it has proper QObject thread affinity,
    AutoConnection correctly routes queued calls from the worker thread into
    the main-thread event loop — plain Python lambdas lack this affinity and
    end up running inside the worker thread's own QThread::exec, which crashes
    macOS when UI code (NSAlert / QMessageBox) is invoked there.
    """

    def __init__(
        self,
        window: "MainWindow",
        thread: QtCore.QThread,
        worker: "PipelineWorker",
    ) -> None:
        super().__init__(window)  # parent = MainWindow → lives in main thread
        self._window = window
        self._thread = thread
        self._worker = worker

    @QtCore.Slot(object)
    def on_success(self, result: SessionResults) -> None:
        self._window.statusBar().showMessage(f"Готово: {result.session_dir}", 8000)
        self._window._teardown_thread(self._thread, self._worker)
        self.deleteLater()

    @QtCore.Slot(str)
    def on_failure(self, message: str) -> None:
        self._window.statusBar().showMessage("Ошибка обработки — см. детали", 0)
        QtWidgets.QMessageBox.critical(
            self._window,
            "Ошибка обработки",
            message,
        )
        self._window._teardown_thread(self._thread, self._worker)
        self.deleteLater()


class PipelineWorker(QtCore.QObject):
    """Background runner for the processing pipeline to keep the UI responsive."""

    finished = QtCore.Signal(SessionResults)
    failed = QtCore.Signal(str)

    def __init__(self, pipeline: ProcessingPipeline, calibration: ArenaCalibration) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.calibration = calibration

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self.pipeline.run(self.calibration)
            self.finished.emit(result)
        except Exception as exc:  # pragma: no cover - surfaced to the UI
            self.failed.emit(str(exc))
