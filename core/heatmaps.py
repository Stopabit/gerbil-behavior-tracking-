"""Heatmap generation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from scipy.ndimage import gaussian_filter

if TYPE_CHECKING:
    from .video_io import VideoReader


@dataclass
class HeatmapGenerator:
    """Generate occupancy and activity heatmaps."""

    bins: Tuple[int, int] = (50, 50)
    min_points: int = 10

    def _valid_xy(
        self, df: pd.DataFrame, x_col: str = "x_px", y_col: str = "y_px"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None]:
        """Return arrays and mask for valid coordinates or (None, None, None)."""
        if x_col not in df or y_col not in df:
            return None, None, None
        x = df[x_col].to_numpy(dtype=float)
        y = df[y_col].to_numpy(dtype=float)
        valid = (~np.isnan(x)) & (~np.isnan(y))
        if valid.sum() < self.min_points:
            return None, None, None
        return x, y, valid

    def occupancy(self, df: pd.DataFrame, x_col: str = "x_px", y_col: str = "y_px") -> Optional[np.ndarray]:
        """Compute a 2D histogram over valid coordinates."""
        x, y, valid = self._valid_xy(df, x_col=x_col, y_col=y_col)
        if x is None or y is None or valid is None:
            return None
        height = float(np.nanmax(y[valid])) if valid.any() else np.nan
        if not np.isfinite(height):
            return None
        y_flipped = height - y
        heatmap, _, _ = np.histogram2d(x[valid], y_flipped[valid], bins=self.bins)
        return heatmap

    def accumulated_presence(
        self,
        df: pd.DataFrame,
        frame_shape: tuple[int, int],
        sigma_px: float = 10.0,
        x_col: str = "x_px",
        y_col: str = "y_px",
    ) -> Optional[np.ndarray]:
        """Accumulate Gaussian-smoothed presence over video coordinates."""
        x, y, valid = self._valid_xy(df, x_col=x_col, y_col=y_col)
        if x is None or y is None or valid is None:
            return None
        height, width = frame_shape
        heatmap = np.zeros((height, width), dtype=float)
        x_idx = np.clip(np.rint(x[valid]).astype(int), 0, width - 1)
        y_idx = np.clip(np.rint(y[valid]).astype(int), 0, height - 1)
        np.add.at(heatmap, (y_idx, x_idx), 1.0)
        heatmap = gaussian_filter(heatmap, sigma=sigma_px)
        return heatmap

    def _estimate_body_sigma_px(
        self,
        tracks_df: pd.DataFrame | None,
        frame_shape: tuple[int, int],
        fallback: float = 12.0,
    ) -> float:
        """Estimate a reasonable Gaussian sigma for the body radius from DLC keypoints."""
        if tracks_df is None:
            return fallback

        x_cols = [c for c in tracks_df.columns if c.endswith("_x") and f"{c[:-2]}_y" in tracks_df.columns]
        if not x_cols:
            return fallback

        xs = np.vstack([tracks_df[col].to_numpy(dtype=float) for col in x_cols])
        ys = np.vstack([tracks_df[f"{col[:-2]}_y"].to_numpy(dtype=float) for col in x_cols])
        frames = xs.shape[1]
        # Sample up to 500 frames to avoid quadratic blow-up on long videos.
        sample_indices = np.linspace(0, frames - 1, num=min(frames, 500), dtype=int)
        estimates: list[float] = []
        for idx in sample_indices:
            x_frame = xs[:, idx]
            y_frame = ys[:, idx]
            valid = (~np.isnan(x_frame)) & (~np.isnan(y_frame))
            if np.count_nonzero(valid) < 2:
                continue
            x_valid = x_frame[valid]
            y_valid = y_frame[valid]
            width = np.nanmax(x_valid) - np.nanmin(x_valid)
            height = np.nanmax(y_valid) - np.nanmin(y_valid)
            diag = float(np.sqrt(width * width + height * height))
            if diag > 0:
                # Body radius is typically smaller than the head-tail length; shrink the diagonal.
                estimates.append(diag / 4.0)

        if estimates:
            return float(np.nanmedian(estimates))

        # Fall back to a small fraction of the frame if no DLC-derived size is available.
        frame_based = min(frame_shape) / 20.0
        return float(frame_based if frame_based > 1 else fallback)

    def motion_weighted_accumulation(
        self,
        df: pd.DataFrame,
        video_reader: "VideoReader",
        frame_shape: tuple[int, int],
        tracks_df: pd.DataFrame | None = None,
        body_sigma_px: float | None = None,
        x_col: str = "x_px",
        y_col: str = "y_px",
    ) -> Optional[np.ndarray]:
        """Accumulate motion-weighted activity restricted to the DLC body mask."""
        x, y, valid = self._valid_xy(df, x_col=x_col, y_col=y_col)
        if x is None or y is None or valid is None:
            return None

        try:
            import cv2  # noqa: F401
        except ImportError:
            print("[heatmap] OpenCV is required for motion-weighted accumulation.")
            return None

        height, width = frame_shape
        heatmap = np.zeros((height, width), dtype=float)
        sigma = body_sigma_px or self._estimate_body_sigma_px(tracks_df, frame_shape)
        sigma = max(float(sigma), 1.0)
        coords_x = x
        coords_y = y
        prev_gray: np.ndarray | None = None
        # Iterate over frames and accumulate only motion falling inside the Gaussian body mask.
        for idx, frame in video_reader.frames():
            if idx >= len(coords_x):
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is None:
                prev_gray = gray
                continue
            motion = cv2.absdiff(gray, prev_gray).astype(np.float32)
            prev_gray = gray

            cx = coords_x[idx]
            cy = coords_y[idx]
            if not np.isfinite(cx) or not np.isfinite(cy):
                continue
            cx_i = int(round(cx))
            cy_i = int(round(cy))
            half_size = int(max(3, round(sigma * 3)))
            x_start = max(cx_i - half_size, 0)
            x_end = min(cx_i + half_size + 1, width)
            y_start = max(cy_i - half_size, 0)
            y_end = min(cy_i + half_size + 1, height)
            if x_start >= x_end or y_start >= y_end:
                continue

            xs = np.arange(x_start, x_end, dtype=float) - cx
            ys = np.arange(y_start, y_end, dtype=float) - cy
            g_x = np.exp(-0.5 * np.square(xs / sigma))
            g_y = np.exp(-0.5 * np.square(ys / sigma))
            gaussian_patch = np.outer(g_y, g_x)

            heatmap[y_start:y_end, x_start:x_end] += motion[y_start:y_end, x_start:x_end] * gaussian_patch

        return heatmap

    def normalize(self, heatmap: np.ndarray) -> np.ndarray:
        """Normalize heatmap to [0,1]."""
        max_val = heatmap.max() or 1.0
        return heatmap / max_val

    def log_contrast(self, heatmap: np.ndarray, k: float = 50.0) -> np.ndarray:
        """Apply log-based contrast stretching to highlight low and high densities."""
        max_val = heatmap.max()
        if max_val <= 0:
            return np.zeros_like(heatmap)
        heatmap = heatmap / max_val
        heatmap = np.log1p(heatmap * k)
        max_log = heatmap.max() or 1.0
        return heatmap / max_log

    def save_heatmap(
        self,
        df: pd.DataFrame,
        output: str | Path,
        x_col: str = "x_px",
        y_col: str = "y_px",
    ) -> Path | None:
        """Create and persist a heatmap from trajectory coordinates."""
        heatmap = self.occupancy(df, x_col=x_col, y_col=y_col)
        if heatmap is None:
            print(f"[heatmap] Skipping heatmap, not enough valid points in columns {x_col}/{y_col}.")
            return None
        heatmap = self.normalize(heatmap)
        fig, ax = plt.subplots()
        ax.imshow(np.flipud(heatmap), cmap="inferno")
        ax.axis("off")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output

    def save_presence_heatmap(
        self,
        df: pd.DataFrame,
        output: str | Path,
        frame_shape: tuple[int, int],
        base_frame_rgb: Optional[np.ndarray] = None,
        sigma_px: float = 10.0,
        x_col: str = "x_px",
        y_col: str = "y_px",
        cmap: str = "inferno",
        video_reader: "VideoReader" | None = None,
        tracks_df: pd.DataFrame | None = None,
        body_sigma_px: float | None = None,
        gamma: float = 0.8,
        sharpen_amount: float = 0.35,
    ) -> Path | None:
        """Create a motion-weighted presence heatmap over a reference frame."""
        if video_reader is not None:
            heatmap = self.motion_weighted_accumulation(
                df,
                video_reader=video_reader,
                frame_shape=frame_shape,
                tracks_df=tracks_df,
                body_sigma_px=body_sigma_px,
                x_col=x_col,
                y_col=y_col,
            )
        else:
            # Fallback to the geometric accumulation if video frames are unavailable.
            heatmap = self.accumulated_presence(
                df,
                frame_shape=frame_shape,
                sigma_px=sigma_px,
                x_col=x_col,
                y_col=y_col,
            )
        if heatmap is None:
            print(f"[heatmap] Skipping accumulated presence heatmap, not enough valid points in {x_col}/{y_col}.")
            return None
        heatmap = self.normalize(heatmap)
        if gamma != 1.0:
            heatmap = np.power(heatmap, gamma)
        heatmap = self.normalize(heatmap)
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        heatmap = clahe.apply(heatmap_uint8).astype(np.float32) / 255.0
        if sharpen_amount > 0.0:
            # Light unsharp mask keeps motion pixels crisp without losing nonlinear contrast.
            blurred = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=0.8, sigmaY=0.8)
            heatmap = cv2.addWeighted(heatmap, 1.0 + sharpen_amount, blurred, -sharpen_amount, 0.0)
            heatmap = np.clip(heatmap, 0.0, 1.0, out=heatmap)
        h, w = frame_shape
        if base_frame_rgb is None:
            base_frame_rgb = np.full((h, w, 3), 240, dtype=np.uint8)
        cmap_fn = plt.get_cmap(cmap)
        heatmap_rgb = cmap_fn(heatmap)[..., :3]
        alpha = heatmap
        frame_float = base_frame_rgb.astype(float) / 255.0
        blended = frame_float * (1.0 - alpha[..., None]) + heatmap_rgb * alpha[..., None]
        blended = np.clip(blended, 0.0, 1.0)
        fig, ax = plt.subplots()
        ax.imshow(blended, origin="upper")
        ax.axis("off")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output
