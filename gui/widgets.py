"""Custom widgets used across the GUI."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

from PySide6 import QtCore, QtGui, QtWidgets


class ArenaFrameItem(QtWidgets.QGraphicsObject):
    """Interactive frame used to mark the arena."""

    geometry_changed = QtCore.Signal()

    def __init__(
        self, width: float, height: float, rotation_handle_dist: float = 30, rotation_handle: bool = True
    ) -> None:
        super().__init__()
        self._rect = QtCore.QRectF(-width / 2, -height / 2, width, height)
        self._handle_size = 10.0
        self._min_size = 20.0
        self._show_rotation_handle = rotation_handle
        self._rotation_handle_dist = rotation_handle_dist if rotation_handle else 0.0
        self._active_handle: str | None = None
        self._press_rect = QtCore.QRectF(self._rect)
        self._press_item_pos = QtCore.QPointF()
        self._press_scene_pos = QtCore.QPointF()
        self._resize_anchor = QtCore.QPointF()
        self.setTransformOriginPoint(self._rect.center())
        self.setFlags(
            QtWidgets.QGraphicsItem.ItemIsMovable
            | QtWidgets.QGraphicsItem.ItemIsSelectable
            | QtWidgets.QGraphicsItem.ItemSendsGeometryChanges
        )

    def boundingRect(self) -> QtCore.QRectF:
        margin = self._handle_size * 1.5
        rotation_margin = self._rotation_handle_dist if self._show_rotation_handle else 0.0
        return self._rect.adjusted(
            -margin,
            -margin - rotation_margin,
            margin,
            margin,
        )

    def paint(self, painter: QtGui.QPainter, option, widget=None) -> None:  # type: ignore[override]
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        pen = QtGui.QPen(QtGui.QColor("#ff9800"))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(self._rect)

        # Draw rotation handle line and knob
        if self._show_rotation_handle:
            top_center = QtCore.QPointF(self._rect.center().x(), self._rect.top())
            rotation_handle = top_center + QtCore.QPointF(0, -self._rotation_handle_dist)
            painter.drawLine(top_center, rotation_handle)
            painter.setBrush(QtGui.QBrush(QtGui.QColor("#4caf50")))
            painter.drawEllipse(rotation_handle, self._handle_size / 2, self._handle_size / 2)

        # Corner handles
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#2196f3")))
        for corner in self._corner_points_local():
            rect = QtCore.QRectF(
                corner.x() - self._handle_size / 2,
                corner.y() - self._handle_size / 2,
                self._handle_size,
                self._handle_size,
            )
            painter.drawRect(rect)

    def _corner_points_local(self) -> List[QtCore.QPointF]:
        return [
            self._rect.topLeft(),
            self._rect.topRight(),
            self._rect.bottomRight(),
            self._rect.bottomLeft(),
        ]

    def corner_points_scene(self) -> List[QtCore.QPointF]:
        """Return corner positions in scene coordinates."""
        return [self.mapToScene(point) for point in self._corner_points_local()]

    def _detect_handle(self, pos: QtCore.QPointF) -> str | None:
        for name, corner in zip(
            ["nw", "ne", "se", "sw"],
            self._corner_points_local(),
        ):
            rect = QtCore.QRectF(
                corner.x() - self._handle_size,
                corner.y() - self._handle_size,
                self._handle_size * 2,
                self._handle_size * 2,
            )
            if rect.contains(pos):
                return name

        if self._show_rotation_handle:
            rotation_handle = QtCore.QPointF(
                self._rect.center().x(),
                self._rect.top() - self._rotation_handle_dist,
            )
            rotation_rect = QtCore.QRectF(
                rotation_handle.x() - self._handle_size,
                rotation_handle.y() - self._handle_size,
                self._handle_size * 2,
                self._handle_size * 2,
            )
            if rotation_rect.contains(pos):
                return "rotate"
        return None

    def mousePressEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:  # type: ignore[override]
        if event.button() != QtCore.Qt.LeftButton:
            super().mousePressEvent(event)
            return

        self._active_handle = self._detect_handle(event.pos())
        self._press_rect = QtCore.QRectF(self._rect)
        self._press_item_pos = QtCore.QPointF(self.pos())
        self._press_scene_pos = QtCore.QPointF(event.scenePos())
        self._resize_anchor = self._anchor_point(self._active_handle)
        if not self._active_handle:
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:  # type: ignore[override]
        if not (event.buttons() & QtCore.Qt.LeftButton):
            super().mouseMoveEvent(event)
            return
        if self._active_handle in {"nw", "ne", "se", "sw"}:
            self._resize(event.pos())
        elif self._active_handle == "rotate":
            self._rotate(event.pos())
        else:
            delta = event.scenePos() - self._press_scene_pos
            self.setPos(self._press_item_pos + delta)
        self.geometry_changed.emit()
        event.accept()

    def mouseReleaseEvent(self, event: QtWidgets.QGraphicsSceneMouseEvent) -> None:  # type: ignore[override]
        self._active_handle = None
        self.unsetCursor()
        self.geometry_changed.emit()
        super().mouseReleaseEvent(event)

    def _anchor_point(self, handle: str | None) -> QtCore.QPointF:
        if handle == "nw":
            return self._press_rect.bottomRight()
        if handle == "ne":
            return self._press_rect.bottomLeft()
        if handle == "se":
            return self._press_rect.topLeft()
        if handle == "sw":
            return self._press_rect.topRight()
        return QtCore.QPointF(self._press_rect.center())

    def _resize(self, pos: QtCore.QPointF) -> None:
        anchor = self._resize_anchor
        rect = QtCore.QRectF(anchor, pos).normalized()
        if rect.width() < self._min_size:
            if pos.x() >= anchor.x():
                rect.setRight(rect.left() + self._min_size)
            else:
                rect.setLeft(rect.right() - self._min_size)
        if rect.height() < self._min_size:
            if pos.y() >= anchor.y():
                rect.setBottom(rect.top() + self._min_size)
            else:
                rect.setTop(rect.bottom() - self._min_size)
        self.prepareGeometryChange()
        self._rect = rect
        self.setTransformOriginPoint(self._rect.center())
        self.update()

    def _rotate(self, pos: QtCore.QPointF) -> None:
        angle = math.degrees(math.atan2(pos.y(), pos.x())) + 90
        self.setRotation(angle)
        self.update()

    def apply_aspect_ratio(self, aspect: float) -> None:
        """Resize keeping the current center but enforcing aspect ratio."""
        if aspect <= 0:
            return
        current_center = self.mapToScene(self._rect.center())
        area = max(self._rect.width() * self._rect.height(), 1.0)
        new_height = math.sqrt(area / aspect)
        new_width = new_height * aspect
        self.prepareGeometryChange()
        self._rect = QtCore.QRectF(-new_width / 2, -new_height / 2, new_width, new_height)
        self.setTransformOriginPoint(self._rect.center())
        self.setPos(current_center)
        self.geometry_changed.emit()
        self.update()

    def set_rotation_deg(self, angle: float) -> None:
        """Rotate frame using an external control and sync listeners."""
        self.setRotation(angle)
        self.geometry_changed.emit()
        self.update()

    def frame_state(self) -> Dict[str, object]:
        return {
            "width_px": float(self._rect.width()),
            "height_px": float(self._rect.height()),
            "rotation": float(self.rotation()),
            "corners": [(p.x(), p.y()) for p in self.corner_points_scene()],
            "center": (self.scenePos().x(), self.scenePos().y()),
        }


class CalibrationCanvas(QtWidgets.QGraphicsView):
    """Graphics-based canvas with an interactive arena frame."""

    def __init__(self) -> None:
        super().__init__()
        self.setRenderHint(QtGui.QPainter.Antialiasing, True)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(640, 360)

        self.scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self.scene)
        self.pixmap_item: QtWidgets.QGraphicsPixmapItem | None = None
        self.frame_item: ArenaFrameItem | None = None
        self.center_frame_item: QtWidgets.QGraphicsRectItem | None = None
        self.points: List[Tuple[float, float]] = []
        self._view_padding = 60.0
        self._center_ratio: Tuple[float, float] | None = None

    def load_first_frame(self, video_path: Path) -> None:
        """Stub kept for compatibility; calibration now expects a prepared QImage frame."""
        _ = video_path

    def load_frame_image(self, frame: QtGui.QImage) -> None:
        """Render a QImage frame on the canvas."""
        self.scene.clear()
        self.points.clear()
        self.center_frame_item = None
        self._center_ratio = None
        if frame is None or frame.isNull():
            return
        pixmap = QtGui.QPixmap.fromImage(frame)
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.pixmap_item.setZValue(-1)

        initial_w = pixmap.width() * 0.5
        initial_h = pixmap.height() * 0.5
        self.frame_item = ArenaFrameItem(initial_w, initial_h, rotation_handle=False)
        self.frame_item.setPos(self.pixmap_item.boundingRect().center())
        self.frame_item.geometry_changed.connect(self._update_points_from_item)
        self.scene.addItem(self.frame_item)
        self._update_scene_rect()
        self._update_points_from_item()
        self._fit_to_view()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._fit_to_view()

    def _fit_to_view(self) -> None:
        if not self.pixmap_item:
            return
        target = self.pixmap_item.boundingRect().adjusted(
            -self._view_padding,
            -self._view_padding,
            self._view_padding,
            self._view_padding,
        )
        self.fitInView(target, QtCore.Qt.KeepAspectRatio)

    def _update_points_from_item(self) -> None:
        if not self.frame_item:
            return
        self.points = [(p.x(), p.y()) for p in self.frame_item.corner_points_scene()]
        self._update_scene_rect()
        self._sync_center_zone()

    def restore_frame_state(
        self,
        width_px: float,
        height_px: float,
        center_x: float,
        center_y: float,
        rotation_deg: float,
    ) -> None:
        """Restore arena frame to previously saved geometry."""
        if not self.frame_item:
            return
        self.frame_item.prepareGeometryChange()
        self.frame_item._rect = QtCore.QRectF(-width_px / 2, -height_px / 2, width_px, height_px)
        self.frame_item.setTransformOriginPoint(self.frame_item._rect.center())
        self.frame_item.setPos(center_x, center_y)
        self.frame_item.setRotation(rotation_deg)
        self.frame_item.update()
        self._update_points_from_item()
        self._fit_to_view()

    def apply_aspect(self, aspect: float) -> None:
        if self.frame_item:
            self.frame_item.apply_aspect_ratio(aspect)
            self._update_points_from_item()

    def set_rotation(self, angle_deg: float) -> None:
        if self.frame_item:
            self.frame_item.set_rotation_deg(angle_deg)

    def frame_parameters(self) -> Dict[str, object]:
        if not self.frame_item:
            return {}
        return self.frame_item.frame_state()

    def center_frame_parameters(self) -> Dict[str, object]:
        if not self.center_frame_item:
            return {}
        rect = self.center_frame_item.rect()
        corners_local = [
            rect.topLeft(),
            rect.topRight(),
            rect.bottomRight(),
            rect.bottomLeft(),
        ]
        corners = [self.center_frame_item.mapToScene(pt) for pt in corners_local]
        return {
            "width_px": float(rect.width()),
            "height_px": float(rect.height()),
            "rotation": float(self.center_frame_item.rotation()),
            "corners": [(p.x(), p.y()) for p in corners],
            "center": (
                self.center_frame_item.scenePos().x(),
                self.center_frame_item.scenePos().y(),
            ),
        }

    def set_center_zone_from_cm(
        self, center_size_cm: Tuple[float, float], arena_size_cm: Tuple[float, float]
    ) -> None:
        """Define center zone size using physical dimensions and sync overlay."""
        arena_w, arena_h = arena_size_cm
        if arena_w <= 0 or arena_h <= 0:
            return
        width_cm, height_cm = center_size_cm
        self._center_ratio = (max(width_cm, 0.0) / arena_w, max(height_cm, 0.0) / arena_h)
        self._sync_center_zone()

    def _update_scene_rect(self) -> None:
        if not self.scene or not self.pixmap_item:
            return
        bounds = self.scene.itemsBoundingRect()
        self.scene.setSceneRect(bounds)

    def _sync_center_zone(self) -> None:
        """Keep center zone overlay aligned with the arena frame."""
        if not self.frame_item or not self._center_ratio:
            return
        state = self.frame_item.frame_state()
        width_ratio, height_ratio = self._center_ratio
        width_px = max(state.get("width_px", 0.0) * width_ratio, 1.0)
        height_px = max(state.get("height_px", 0.0) * height_ratio, 1.0)
        center = QtCore.QPointF(*state.get("center", (0.0, 0.0)))
        rotation = float(state.get("rotation", 0.0))

        rect = QtCore.QRectF(-width_px / 2, -height_px / 2, width_px, height_px)
        if not self.center_frame_item:
            self.center_frame_item = QtWidgets.QGraphicsRectItem(rect)
            pen = QtGui.QPen(QtGui.QColor("#00bcd4"))
            pen.setWidth(2)
            pen.setStyle(QtCore.Qt.DashLine)
            self.center_frame_item.setPen(pen)
            self.center_frame_item.setBrush(QtCore.Qt.NoBrush)
            self.center_frame_item.setZValue(0.5)
            self.center_frame_item.setAcceptedMouseButtons(QtCore.Qt.NoButton)
            self.scene.addItem(self.center_frame_item)
        else:
            self.center_frame_item.setRect(rect)
        self.center_frame_item.setTransformOriginPoint(rect.center())
        self.center_frame_item.setPos(center)
        self.center_frame_item.setRotation(rotation)
        self._update_scene_rect()
