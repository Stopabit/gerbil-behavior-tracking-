"""Video input utilities."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Generator, Sequence, Tuple

import numpy as np
import pandas as pd


def _mp4_fourcc():
    """Return the best available fourcc for .mp4 output on the current OS.

    Windows lacks the mp4v encoder in most OpenCV builds; avc1/H.264 via the
    Microsoft Media Foundation backend works reliably there.  On macOS/Linux
    mp4v is the safe default.
    """
    try:
        import cv2
    except ImportError:
        return None
    if sys.platform == "win32":
        # Try avc1 (H.264 via MF); fall back to XVID in an .avi container if
        # the caller cannot rename the file — the pipeline ignores a None return.
        return cv2.VideoWriter_fourcc(*"avc1")
    return cv2.VideoWriter_fourcc(*"mp4v")


class VideoReader:
    """Wrapper around OpenCV capture for consistent access."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fps: float | None = None
        self._frame_count: int | None = None

    def fps(self) -> float:
        """Return frames per second, falling back to 30.0 if unavailable."""
        try:
            import cv2
        except ImportError:
            return 30.0

        cap = cv2.VideoCapture(str(self.path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps or 30.0
        cap.release()
        return self._fps

    def frames(self) -> Generator[Tuple[int, "np.ndarray"], None, None]:
        """Yield (index, frame) tuples for the entire video."""
        try:
            import cv2
        except ImportError:
            raise RuntimeError("OpenCV is required to read frames.")

        cap = cv2.VideoCapture(str(self.path))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
        cap.release()
        self._frame_count = idx

    def frame_count(self) -> int:
        """Return the number of frames if known, otherwise read to compute."""
        if self._frame_count is not None:
            return self._frame_count
        count = 0
        for _idx, _frame in self.frames():
            count += 1
        self._frame_count = count
        return count

    def frame_at(self, index: int = 0) -> np.ndarray | None:
        """Return a single frame by index (BGR), or None if unavailable."""
        try:
            import cv2
        except ImportError:
            return None

        cap = cv2.VideoCapture(str(self.path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(index, 0))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return None
        return frame

    def first_frame(self) -> np.ndarray | None:
        """Return the first frame of the video (BGR), or None if unavailable."""
        return self.frame_at(0)


def render_keypoints_video(
    video_path: str | Path,
    tracks: pd.DataFrame,
    output_path: str | Path,
    keypoints: Sequence[str],
    fps: float | None = None,
    radius: int = 4,
) -> Path | None:
    """Draw tracked keypoints on top of the video and save a labeled copy."""
    try:
        import cv2
    except ImportError:
        return None

    video_path = Path(video_path)
    output_path = Path(output_path)

    cap = cv2.VideoCapture(str(video_path))
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = _mp4_fourcc()
    if fourcc is None:
        cap.release()
        return None
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )

    palette = _color_palette(len(keypoints))
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame_idx >= len(tracks):
            break
        for idx, keypoint in enumerate(keypoints):
            x_col, y_col = f"{keypoint}_x", f"{keypoint}_y"
            l_col = f"{keypoint}_likelihood"
            if x_col not in tracks or y_col not in tracks:
                continue
            x, y = tracks.at[frame_idx, x_col], tracks.at[frame_idx, y_col]
            likelihood = tracks.at[frame_idx, l_col] if l_col in tracks else 1.0
            if pd.isna(x) or pd.isna(y) or (isinstance(likelihood, float) and likelihood < 0.01):
                continue
            cv2.circle(frame, (int(x), int(y)), radius, palette[idx], thickness=-1)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    return output_path


def _color_palette(n: int) -> list[tuple[int, int, int]]:
    """Return distinct BGR colors for drawing keypoints."""
    base_colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 255),
        (255, 128, 0),
    ]
    colors = []
    for i in range(n):
        colors.append(base_colors[i % len(base_colors)])
    return colors
