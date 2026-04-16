"""Arena calibration screen."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from config import AppConfig
from core.arena import ArenaCalibration
from .widgets import CalibrationCanvas


class ArenaCalibratorView(QtWidgets.QWidget):
    """UI for marking arena corners and rotation."""

    def __init__(self, config: AppConfig, on_confirm: Optional[Callable[[ArenaCalibration], None]] = None) -> None:
        super().__init__()
        self.config = config
        self.on_confirm = on_confirm
        self.calibration = ArenaCalibration()
        self.video_path: Path | None = None
        self.video_position: tuple[int, int] | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout()
        header = QtWidgets.QLabel("Calibrate the arena")
        header.setAlignment(QtCore.Qt.AlignCenter)
        header.setProperty("class", "title")
        layout.addWidget(header)

        self.context_label = QtWidgets.QLabel("Load a video to start marking arena corners.")
        self.context_label.setAlignment(QtCore.Qt.AlignCenter)
        self.context_label.setWordWrap(True)
        layout.addWidget(self.context_label)

        self.canvas = CalibrationCanvas()
        layout.addWidget(self.canvas)

        form_row = QtWidgets.QHBoxLayout()
        form = QtWidgets.QFormLayout()
        self.width_input = QtWidgets.QDoubleSpinBox()
        self.width_input.setRange(1, 1000)
        self.width_input.setSuffix(" cm")
        self.width_input.setValue(50)
        form.addRow("Arena width:", self.width_input)

        self.height_input = QtWidgets.QDoubleSpinBox()
        self.height_input.setRange(1, 1000)
        self.height_input.setSuffix(" cm")
        self.height_input.setValue(50)
        height_row = QtWidgets.QHBoxLayout()
        height_row.addWidget(self.height_input)
        self.apply_size_btn = QtWidgets.QPushButton("Apply size")
        self.apply_size_btn.clicked.connect(self._apply_size)
        height_row.addWidget(self.apply_size_btn)
        height_container = QtWidgets.QWidget()
        height_container.setLayout(height_row)
        form.addRow("Arena height:", height_container)

        angle_row = QtWidgets.QHBoxLayout()
        self.angle_down_btn = QtWidgets.QToolButton()
        self.angle_down_btn.setText("←")
        self.angle_down_btn.clicked.connect(lambda: self._nudge_angle(-1))
        angle_row.addWidget(self.angle_down_btn)

        self.angle_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.angle_slider.setRange(-180, 180)
        self.angle_slider.setTickInterval(10)
        self.angle_slider.setSingleStep(1)
        self.angle_slider.valueChanged.connect(self._angle_changed)
        angle_row.addWidget(self.angle_slider, stretch=1)

        self.angle_up_btn = QtWidgets.QToolButton()
        self.angle_up_btn.setText("→")
        self.angle_up_btn.clicked.connect(lambda: self._nudge_angle(1))
        angle_row.addWidget(self.angle_up_btn)

        self.angle_value = QtWidgets.QLabel("0°")
        angle_row.addWidget(self.angle_value)

        angle_container = QtWidgets.QWidget()
        angle_container.setLayout(angle_row)
        form.addRow("Угол наклона:", angle_container)

        self.center_group = QtWidgets.QGroupBox("Center zone")
        self.center_group.setVisible(False)
        center_form = QtWidgets.QFormLayout()
        self.center_width_input = QtWidgets.QDoubleSpinBox()
        self.center_width_input.setRange(0, 1000)
        self.center_width_input.setSuffix(" cm")
        self.center_width_input.valueChanged.connect(self._update_center_zone_size)
        center_form.addRow("Width:", self.center_width_input)

        self.center_height_input = QtWidgets.QDoubleSpinBox()
        self.center_height_input.setRange(0, 1000)
        self.center_height_input.setSuffix(" cm")
        self.center_height_input.valueChanged.connect(self._update_center_zone_size)
        center_form.addRow("Height:", self.center_height_input)

        hint = QtWidgets.QLabel("Zone follows arena angle and stays centered.")
        hint.setWordWrap(True)
        center_form.addRow(hint)
        self.center_group.setLayout(center_form)
        form.addRow(self.center_group)
        form_row.addLayout(form, stretch=1)

        controls = QtWidgets.QVBoxLayout()
        self.status_label = QtWidgets.QLabel("No video loaded")
        controls.addWidget(self.status_label)

        save_button = QtWidgets.QPushButton("Save calibration")
        save_button.clicked.connect(self._save_calibration)
        controls.addWidget(save_button)

        confirm_button = QtWidgets.QPushButton("Confirm & next")
        confirm_button.clicked.connect(self._confirm_and_continue)
        confirm_button.setDefault(True)
        controls.addWidget(confirm_button)

        form_row.addLayout(controls, stretch=1)
        layout.addLayout(form_row)

        self.setLayout(layout)

    def load_video(
        self, video_path: str, frame: QtGui.QImage, position: tuple[int, int] | None = None
    ) -> None:
        """Load a video for calibration using a prepared frame (as QImage)."""
        self.video_path = Path(video_path)
        self.video_position = position
        self.calibration = ArenaCalibration()
        self.calibration.video_path = self.video_path
        self.width_input.setValue(50)
        self.height_input.setValue(50)
        self.center_group.setVisible(False)
        self.canvas.load_frame_image(frame)
        self._set_angle(0)

        saved = self.config.paths.sessions / self.video_path.stem / "calibration.json"
        if saved.exists():
            self._load_existing_calibration(saved)

        self._update_status()

    def _load_existing_calibration(self, path: Path) -> None:
        """Restore UI and canvas from a previously saved calibration.json."""
        try:
            cal = ArenaCalibration.from_file(path)
        except Exception:
            return

        cal.video_path = self.video_path  # актуальный путь
        self.calibration = cal

        if cal.arena_size_cm:
            self.width_input.setValue(cal.arena_size_cm[0])
            self.height_input.setValue(cal.arena_size_cm[1])

        if cal.frame_rotation_deg is not None:
            self._set_angle(int(cal.frame_rotation_deg))

        if cal.frame_size_px and cal.points and len(cal.points) >= 4:
            w, h = cal.frame_size_px
            cx = sum(p[0] for p in cal.points[:4]) / 4
            cy = sum(p[1] for p in cal.points[:4]) / 4
            rot = cal.frame_rotation_deg or 0.0
            self.canvas.restore_frame_state(w, h, cx, cy, rot)

        if cal.center_zone_size_cm and cal.arena_size_cm:
            self.center_group.setVisible(True)
            with QtCore.QSignalBlocker(self.center_width_input):
                self.center_width_input.setValue(cal.center_zone_size_cm[0])
            with QtCore.QSignalBlocker(self.center_height_input):
                self.center_height_input.setValue(cal.center_zone_size_cm[1])
            self.canvas.set_center_zone_from_cm(cal.center_zone_size_cm, cal.arena_size_cm)

        self.context_label.setText(
            "Загружена сохранённая калибровка — проверь рамку и нажми Confirm & next."
        )

    def _apply_size(self) -> None:
        width = self.width_input.value()
        height = self.height_input.value()
        if height == 0:
            return
        aspect = width / height
        self.canvas.apply_aspect(aspect)
        self._init_center_defaults()

    def _update_status(self) -> None:
        parts = []
        if self.video_position:
            current, total = self.video_position
            parts.append(f"Video {current}/{total}")
        if self.video_path:
            parts.append(self.video_path.name)
        base = " - ".join(parts) if parts else "No video loaded"
        self.status_label.setText(f"{base} | Drag, resize, угол задайте ползунком.")
        self.context_label.setText(
            "Adjust the orange frame to match arena boundaries. Use the slider to set rotation, then confirm."
        )

    def _save_calibration(self, silent: bool = False):
        if not self.video_path:
            QtWidgets.QMessageBox.warning(self, "No video", "Load a video before saving.")
            return None
        frame_params = self.canvas.frame_parameters()
        corners = frame_params.get("corners", [])
        if len(corners) < 4:
            QtWidgets.QMessageBox.warning(
                self, "Not enough points", "Place the arena frame before saving."
            )
            return None

        self.calibration.video_path = self.video_path
        self.calibration.points = corners
        if frame_params:
            self.calibration.frame_size_px = (
                frame_params.get("width_px"),
                frame_params.get("height_px"),
            )
            self.calibration.frame_rotation_deg = frame_params.get("rotation")
        self.calibration.arena_size_cm = (self.width_input.value(), self.height_input.value())
        center_params = self.canvas.center_frame_parameters()
        if center_params:
            self.calibration.center_zone_size_cm = (
                self.center_width_input.value(),
                self.center_height_input.value(),
            )
            self.calibration.center_zone_points = center_params.get("corners", [])
        saved_path = self.calibration.save(self.config.paths.sessions)
        # Video copy is handled by the background pipeline worker to avoid blocking the UI.
        if not silent:
            QtWidgets.QMessageBox.information(self, "Saved", "Calibration saved to session folder.")
        return saved_path

    def _confirm_and_continue(self) -> None:
        saved_path = self._save_calibration(silent=True)
        if saved_path and self.on_confirm:
            self.on_confirm(self.calibration)

    def _init_center_defaults(self) -> None:
        """Show center zone controls and seed default size."""
        arena_w = self.width_input.value()
        arena_h = self.height_input.value()
        if arena_w <= 0 or arena_h <= 0:
            return
        self.center_group.setVisible(True)
        # Default to half of the arena dimensions (quarter of the area).
        with QtCore.QSignalBlocker(self.center_width_input):
            self.center_width_input.setValue(arena_w * 0.5)
        with QtCore.QSignalBlocker(self.center_height_input):
            self.center_height_input.setValue(arena_h * 0.5)
        self._update_center_zone_size()

    def _update_center_zone_size(self) -> None:
        """Update center zone overlay after user edits dimensions."""
        arena_w = self.width_input.value()
        arena_h = self.height_input.value()
        if arena_w <= 0 or arena_h <= 0:
            return
        self.canvas.set_center_zone_from_cm(
            (self.center_width_input.value(), self.center_height_input.value()),
            (arena_w, arena_h),
        )

    def _angle_changed(self, value: int) -> None:
        self.angle_value.setText(f"{value}°")
        self.canvas.set_rotation(float(value))

    def _set_angle(self, value: int) -> None:
        with QtCore.QSignalBlocker(self.angle_slider):
            self.angle_slider.setValue(int(value))
        self._angle_changed(int(value))

    def _nudge_angle(self, delta: int) -> None:
        current = self.angle_slider.value()
        self._set_angle(max(self.angle_slider.minimum(), min(self.angle_slider.maximum(), current + delta)))
