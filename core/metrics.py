"""Open Field Test metric calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class MetricsComputer:
    """Compute behavioral metrics from processed tracks."""

    arena_width_cm: float = 100.0
    arena_height_cm: float = 100.0
    cm_per_px: float | None = None
    mm_per_px: float | None = None
    freeze_speed_threshold_mm_s: float = 20.0
    near_wall_threshold_mm: float = 50.0
    center_fraction: float = 0.5  # fallback center size relative to arena
    center_bounds_px: List[float] | None = None
    arena_bounds_px: List[float] | None = None

    @classmethod
    def from_calibration(cls, calibration: "ArenaCalibration | None") -> "MetricsComputer":
        """Construct a MetricsComputer using calibration-derived scale if available."""
        inst = cls()
        if not calibration:
            return inst
        if calibration.arena_size_cm:
            inst.arena_width_cm, inst.arena_height_cm = calibration.arena_size_cm
        if calibration.points and len(calibration.points) >= 4 and calibration.arena_size_cm:
            width_px = np.linalg.norm(np.array(calibration.points[1]) - np.array(calibration.points[0]))
            height_px = np.linalg.norm(np.array(calibration.points[3]) - np.array(calibration.points[0]))
            scales = []
            if width_px > 0:
                scales.append(inst.arena_width_cm / width_px)
            if height_px > 0:
                scales.append(inst.arena_height_cm / height_px)
            if scales:
                inst.cm_per_px = float(np.mean(scales))
                inst.mm_per_px = inst.cm_per_px * 10.0
        if calibration.points:
            xs, ys = zip(*calibration.points)
            inst.arena_bounds_px = [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
        if calibration.center_zone_points:
            xs, ys = zip(*calibration.center_zone_points)
            inst.center_bounds_px = [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
        return inst

    def summarize(self, trajectory: pd.DataFrame, fps: float) -> Dict[str, float]:
        """Compute one-row OFT summary metrics from a VBC trajectory."""
        x_px = trajectory["x_px"].to_numpy(dtype=float)
        y_px = trajectory["y_px"].to_numpy(dtype=float)
        valid = (~np.isnan(x_px)) & (~np.isnan(y_px))
        total_frames = len(trajectory)
        fps = fps or 0.0

        total_distance_mm = self._total_distance_mm(trajectory)
        speed = trajectory.get("speed_mm_s", trajectory.get("speed_px_s", pd.Series(dtype=float))).to_numpy(
            dtype=float
        )
        mean_speed = float(np.nanmean(speed)) if speed.size else np.nan
        median_speed = float(np.nanmedian(speed)) if speed.size else np.nan

        center_mask = self._center_mask(trajectory, valid)
        center_frames = int(center_mask.sum())
        periphery_frames = int(total_frames - center_frames)
        center_entries = self._count_entries(center_mask)
        latency_center = self._latency(center_mask, fps)

        freezing_mask = self._freezing_mask(speed, valid)
        freezing_time_s = freezing_mask.sum() / fps if fps else np.nan
        freezing_bouts = self._count_entries(freezing_mask)

        wall_dist_mm = self._wall_distance_mm(trajectory, valid)
        mean_wall_distance_mm = float(np.nanmean(wall_dist_mm)) if wall_dist_mm.size else np.nan
        near_wall_mask = (wall_dist_mm <= self.near_wall_threshold_mm) & (~np.isnan(wall_dist_mm))
        time_near_wall_s = near_wall_mask.sum() / fps if fps else np.nan

        result: Dict[str, float] = {
            "total_distance_mm": float(total_distance_mm),
            "mean_speed_mm_s": mean_speed,
            "median_speed_mm_s": median_speed,
            "center_entries": center_entries,
            "latency_first_center_entry_s": latency_center,
            "time_in_center_s": center_frames / fps if fps else np.nan,
            "time_in_center_fraction": center_frames / total_frames if total_frames else np.nan,
            "time_in_periphery_s": periphery_frames / fps if fps else np.nan,
            "time_in_periphery_fraction": periphery_frames / total_frames if total_frames else np.nan,
            "freezing_time_s": freezing_time_s,
            "number_of_freezing_bouts": freezing_bouts,
            "mean_wall_distance_mm": mean_wall_distance_mm,
            "time_near_wall_s": time_near_wall_s,
            "time_near_wall_fraction": time_near_wall_s / (total_frames / fps) if fps and total_frames else np.nan,
            "valid_frames": int(valid.sum()),
            "total_frames": total_frames,
            "fps_used": fps,
        }
        return result

    def framewise_metrics(self, trajectory: pd.DataFrame, fps: float) -> pd.DataFrame:
        """Optional framewise metrics for debugging."""
        x_px = trajectory["x_px"].to_numpy(dtype=float)
        y_px = trajectory["y_px"].to_numpy(dtype=float)
        valid = (~np.isnan(x_px)) & (~np.isnan(y_px))
        y_cart, _height = self._cartesian_y(trajectory, valid)
        speed = trajectory.get("speed_mm_s", trajectory.get("speed_px_s", pd.Series(dtype=float))).to_numpy(
            dtype=float
        )
        center_mask = self._center_mask(trajectory, valid)
        wall_dist_mm = self._wall_distance_mm(trajectory, valid)
        freezing_mask = self._freezing_mask(speed, valid)
        scale = self.mm_per_px if self.mm_per_px is not None else 1.0
        y_cart_mm = y_cart * scale
        df = pd.DataFrame(
            {
                "frame": trajectory["frame"],
                "x_mm": trajectory.get("x_mm", trajectory["x_px"]),
                "y_mm": y_cart_mm,
                "speed_mm_s": speed,
                "in_center": center_mask,
                "wall_distance_mm": wall_dist_mm,
                "near_wall": (wall_dist_mm <= self.near_wall_threshold_mm) & (~np.isnan(wall_dist_mm)),
                "freezing": freezing_mask,
            }
        )
        return df

    def _total_distance_mm(self, trajectory: pd.DataFrame) -> float:
        x_mm = trajectory.get("x_mm", trajectory["x_px"]).to_numpy(dtype=float)
        y_mm = trajectory.get("y_mm", trajectory["y_px"]).to_numpy(dtype=float)
        dx = np.diff(x_mm)
        dy = np.diff(y_mm)
        dist = np.sqrt(np.square(dx) + np.square(dy))
        dist[np.isnan(dist)] = 0.0
        return float(np.nansum(dist))

    def _center_mask(self, trajectory: pd.DataFrame, valid: np.ndarray) -> np.ndarray:
        y_cart, height = self._cartesian_y(trajectory, valid)
        bounds = self._resolve_center_bounds(trajectory, height=height, y_cart=y_cart)
        if bounds is None:
            return np.zeros(len(trajectory), dtype=bool)
        x0, y0, x1, y1 = bounds
        x = trajectory["x_px"].to_numpy(dtype=float)
        mask = (x >= x0) & (x <= x1) & (y_cart >= y0) & (y_cart <= y1) & valid
        return mask

    def _resolve_center_bounds(
        self, trajectory: pd.DataFrame, height: float | None = None, y_cart: np.ndarray | None = None
    ) -> List[float] | None:
        if self.center_bounds_px:
            height_for_flip = height if height is not None else (self.center_bounds_px[3] if len(self.center_bounds_px) >= 4 else None)
            return self._flip_bounds(self.center_bounds_px, height_for_flip)
        arena = self._resolve_arena_bounds(trajectory, height=height, y_cart=y_cart)
        if arena is None:
            return None
        x0, y0, x1, y1 = arena
        width = x1 - x0
        arena_height = y1 - y0
        cx0 = x0 + (1 - self.center_fraction) / 2 * width
        cx1 = x1 - (1 - self.center_fraction) / 2 * width
        cy0 = y0 + (1 - self.center_fraction) / 2 * arena_height
        cy1 = y1 - (1 - self.center_fraction) / 2 * arena_height
        return [cx0, cy0, cx1, cy1]

    def _resolve_arena_bounds(
        self, trajectory: pd.DataFrame, height: float | None = None, y_cart: np.ndarray | None = None
    ) -> List[float] | None:
        if self.arena_bounds_px:
            height_for_flip = height if height is not None else (self.arena_bounds_px[3] if len(self.arena_bounds_px) >= 4 else None)
            return self._flip_bounds(self.arena_bounds_px, height_for_flip)
        x = trajectory["x_px"].to_numpy(dtype=float)
        y = y_cart if y_cart is not None else self._cartesian_y(trajectory)[0]
        x_valid = x[~np.isnan(x)]
        y_valid = y[~np.isnan(y)]
        if not x_valid.size or not y_valid.size:
            return None
        return [float(np.nanmin(x_valid)), float(np.nanmin(y_valid)), float(np.nanmax(x_valid)), float(np.nanmax(y_valid))]

    def _count_entries(self, mask: np.ndarray) -> int:
        if mask.size == 0:
            return 0
        diff = np.diff(mask.astype(int))
        starts = (diff == 1).sum()
        if mask[0]:
            starts += 1
        return int(starts)

    def _latency(self, mask: np.ndarray, fps: float) -> float:
        if fps <= 0:
            return np.nan
        idx = np.argmax(mask) if mask.any() else -1
        return idx / fps if idx >= 0 else np.nan

    def _freezing_mask(self, speed: np.ndarray, valid: np.ndarray) -> np.ndarray:
        if speed.size == 0:
            return np.zeros_like(valid, dtype=bool)
        return (speed < self.freeze_speed_threshold_mm_s) & valid & (~np.isnan(speed))

    def _wall_distance_mm(self, trajectory: pd.DataFrame, valid: np.ndarray) -> np.ndarray:
        y_cart, height = self._cartesian_y(trajectory, valid)
        bounds = self._resolve_arena_bounds(trajectory, height=height, y_cart=y_cart)
        if bounds is None:
            return np.full(len(trajectory), np.nan)
        x0, y0, x1, y1 = bounds
        x = trajectory["x_px"].to_numpy(dtype=float)
        dist_px = np.vstack([x - x0, x1 - x, y_cart - y0, y1 - y_cart]).min(axis=0)
        dist_px[~valid] = np.nan
        scale = self.mm_per_px if self.mm_per_px is not None else 1.0
        return dist_px * scale

    def _cartesian_y(self, trajectory: pd.DataFrame, valid: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        """Return y in Cartesian coordinates (origin at arena bottom)."""
        y = trajectory["y_px"].to_numpy(dtype=float)
        return self._flip_to_cartesian(y, valid)

    def _flip_to_cartesian(self, values: np.ndarray, valid: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        """Flip y-axis from image coordinates (y down) to Cartesian (y up)."""
        finite_mask = np.isfinite(values)
        if valid is not None:
            finite_mask &= valid
        flipped = np.full_like(values, np.nan, dtype=float)
        if not finite_mask.any():
            return flipped, None
        height = float(np.nanmax(values[finite_mask]))
        flipped[finite_mask] = height - values[finite_mask]
        return flipped, height

    def _flip_bounds(self, bounds: List[float], height: float | None) -> List[float] | None:
        if height is None:
            return None
        x0, y0, x1, y1 = bounds
        return [x0, height - y1, x1, height - y0]
