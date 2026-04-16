"""Arena calibration utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


Point = Tuple[float, float]


@dataclass
class ArenaCalibration:
    """Stores arena corner annotations and related transforms."""

    video_path: Path | None = None
    points: List[Point] = field(default_factory=list)
    arena_size_cm: Tuple[float, float] | None = None
    frame_size_px: Tuple[float, float] | None = None
    frame_rotation_deg: float | None = None
    center_zone_size_cm: Tuple[float, float] | None = None
    center_zone_points: List[Point] = field(default_factory=list)
    homography: List[List[float]] | None = None

    def compute_homography(self, target_size: Tuple[int, int]) -> None:
        """Compute homography from annotated points to a normalized arena."""
        if len(self.points) < 4:
            raise ValueError("At least four points are required to compute homography.")

        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("OpenCV and NumPy are required for homography.") from exc

        src = np.array(self.points[:4], dtype="float32")
        width, height = target_size
        dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype="float32")
        self.homography, _ = cv2.findHomography(src, dst)

    @classmethod
    def from_file(cls, path: Path) -> "ArenaCalibration":
        """Load a previously saved calibration from JSON."""
        data = json.loads(path.read_text())
        cal = cls()
        if data.get("video"):
            cal.video_path = Path(data["video"])
        cal.points = [tuple(p) for p in data.get("points") or []]
        raw_size = data.get("arena_size_cm")
        if raw_size:
            cal.arena_size_cm = (float(raw_size[0]), float(raw_size[1]))
        raw_frame = data.get("frame_size_px")
        if raw_frame:
            cal.frame_size_px = (float(raw_frame[0]), float(raw_frame[1]))
        rot = data.get("frame_rotation_deg")
        cal.frame_rotation_deg = float(rot) if rot is not None else None
        raw_center = data.get("center_zone_size_cm")
        if raw_center:
            cal.center_zone_size_cm = (float(raw_center[0]), float(raw_center[1]))
        cal.center_zone_points = [tuple(p) for p in data.get("center_zone_points") or []]
        cal.homography = data.get("homography")
        return cal

    def save(self, session_root: Path, filename: str = "calibration.json") -> Path:
        """Persist calibration metadata alongside the video session."""
        if not self.video_path:
            raise ValueError("video_path must be set before saving calibration.")
        session_dir = session_root / self.video_path.stem
        session_dir.mkdir(parents=True, exist_ok=True)
        output = session_dir / filename
        data = {
            "video": str(self.video_path),
            "points": self.points,
            "arena_size_cm": self.arena_size_cm,
            "frame_size_px": self.frame_size_px,
            "frame_rotation_deg": self.frame_rotation_deg,
            "center_zone_size_cm": self.center_zone_size_cm,
            "center_zone_points": self.center_zone_points,
            "homography": self.homography,
        }
        output.write_text(json.dumps(data, indent=2))
        return output
