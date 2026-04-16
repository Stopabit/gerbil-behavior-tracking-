"""Tracking post-processing utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class TrackPostProcessor:
    """Build a virtual body center (VBC) trajectory from DLC keypoints."""

    likelihood_threshold: float = 0.6
    vbc_parts: Tuple[str, ...] = ("body_mid", "tail_base", "tail_mid", "head_top", "tail_tip")
    min_visible: int = 2
    weight_power: float = 1.0
    max_gap_seconds: float = 2.0
    max_gap_frames: int = 60

    def load(self, csv_path: str | Path) -> pd.DataFrame:
        """Load DLC output CSV."""
        try:
            df = pd.read_csv(csv_path, header=[0, 1, 2])
        except ValueError:
            df = pd.read_csv(csv_path)
        if isinstance(df.columns, pd.MultiIndex):
            df = self._flatten_multiindex(df)
        return df

    def _flatten_multiindex(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert DLC multiindex columns to bodypart_x/y/likelihood names."""
        flat_df = df.copy()
        new_cols = []
        for col in flat_df.columns:
            if isinstance(col, tuple) and len(col) == 3:
                _, bodypart, coord = col
                suffix = "likelihood" if str(coord).startswith("likelihood") else coord
                new_cols.append(f"{bodypart}_{suffix}")
            else:
                new_cols.append("_".join([str(part) for part in col if part]) if isinstance(col, tuple) else str(col))
        flat_df.columns = new_cols
        return flat_df

    def process(self, csv_path: str | Path) -> pd.DataFrame:
        """Load and drop low-likelihood coordinates for all bodyparts."""
        df = self.load(csv_path)
        return self._filter_by_likelihood(df)

    def _filter_by_likelihood(self, df: pd.DataFrame) -> pd.DataFrame:
        filtered = df.copy()
        for col in df.columns:
            if col.endswith("likelihood"):
                mask = df[col].astype(float) < self.likelihood_threshold
                filtered.loc[mask, col.replace("likelihood", "x")] = pd.NA
                filtered.loc[mask, col.replace("likelihood", "y")] = pd.NA
        return filtered

    def _available_parts(self, df: pd.DataFrame) -> List[str]:
        parts = []
        for part in self.vbc_parts:
            if f"{part}_x" in df.columns and f"{part}_y" in df.columns:
                parts.append(part)
        return parts

    def build_virtual_center(
        self,
        df: pd.DataFrame,
        fps: float | None = None,
        mm_per_px: float | None = None,
        cm_per_px: float | None = None,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Compute VBC coordinates with interpolation, speed, and QC stats."""
        if mm_per_px is None and cm_per_px is not None:
            mm_per_px = cm_per_px * 10.0
        parts = self._available_parts(df)
        if not parts:
            # Fall back to any x/y pairs present
            parts = [c[:-2] for c in df.columns if c.endswith("_x") and f"{c[:-2]}_y" in df.columns]
        frames = len(df)
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        weights: List[np.ndarray] = []
        likelihoods: List[np.ndarray] = []
        for part in parts:
            x_col, y_col, l_col = f"{part}_x", f"{part}_y", f"{part}_likelihood"
            x = df[x_col].to_numpy(dtype=float)
            y = df[y_col].to_numpy(dtype=float)
            lik = df[l_col].to_numpy(dtype=float) if l_col in df.columns else np.ones_like(x)
            visible = lik >= self.likelihood_threshold
            w = np.where(visible, np.power(lik, self.weight_power), 0.0)
            xs.append(x)
            ys.append(y)
            weights.append(w)
            likelihoods.append(lik)

        if not xs:
            # Empty trajectory placeholder
            trajectory = pd.DataFrame(
                {
                    "frame": np.arange(frames, dtype=int),
                    "x_px": np.full(frames, np.nan),
                    "y_px": np.full(frames, np.nan),
                }
            )
            qc = {"frames_total": frames, "fraction_nan": 1.0, "fraction_interpolated": 0.0, "mean_likelihood": 0.0}
            return trajectory, qc

        xs_arr = np.vstack(xs)
        ys_arr = np.vstack(ys)
        w_arr = np.vstack(weights)
        lik_arr = np.vstack(likelihoods)

        w_sum = w_arr.sum(axis=0)
        points_used = (w_arr > 0).sum(axis=0)
        x_center = np.divide(
            (xs_arr * w_arr).sum(axis=0),
            w_sum,
            out=np.full_like(w_sum, np.nan),
            where=w_sum > 0,
        )
        y_center = np.divide(
            (ys_arr * w_arr).sum(axis=0),
            w_sum,
            out=np.full_like(w_sum, np.nan),
            where=w_sum > 0,
        )
        invalid = (w_sum <= 0) | (points_used < self.min_visible)
        x_center[invalid] = np.nan
        y_center[invalid] = np.nan

        mean_likelihood = np.nanmean(np.where(w_arr > 0, lik_arr, np.nan), axis=0)
        trajectory = pd.DataFrame(
            {
                "frame": np.arange(frames, dtype=int),
                "x_px": x_center,
                "y_px": y_center,
                "points_used": points_used,
                "mean_likelihood": mean_likelihood,
            }
        )

        trajectory, interp_mask = self._interpolate_short_gaps(trajectory, fps)
        trajectory = self._append_scaled_coords(trajectory, mm_per_px)
        trajectory = self._append_speed(trajectory, fps, mm_per_px)
        trajectory["flag"] = self._flag_frames(trajectory, interp_mask)
        qc = self._qc_stats(trajectory, interp_mask, mean_likelihood, mm_per_px, fps)
        return trajectory, qc

    def _interpolate_short_gaps(self, trajectory: pd.DataFrame, fps: float | None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        limit = self.max_gap_frames
        if fps and fps > 0:
            limit = int(self.max_gap_seconds * fps)
        coords = trajectory[["x_px", "y_px"]]
        interp = coords.interpolate(limit=limit, limit_area="inside")
        mask = coords.isna() & interp.notna()
        out = trajectory.copy()
        out[["x_px", "y_px"]] = interp
        return out, mask

    def _append_scaled_coords(self, trajectory: pd.DataFrame, mm_per_px: float | None) -> pd.DataFrame:
        if mm_per_px is None:
            trajectory["x_mm"] = trajectory["x_px"]
            trajectory["y_mm"] = trajectory["y_px"]
        else:
            trajectory["x_mm"] = trajectory["x_px"] * mm_per_px
            trajectory["y_mm"] = trajectory["y_px"] * mm_per_px
        return trajectory

    def _append_speed(self, trajectory: pd.DataFrame, fps: float | None, mm_per_px: float | None) -> pd.DataFrame:
        x = trajectory["x_px"].to_numpy(dtype=float)
        y = trajectory["y_px"].to_numpy(dtype=float)
        dx = np.diff(x)
        dy = np.diff(y)
        dist_px = np.sqrt(np.square(dx) + np.square(dy))
        speed_px_per_frame = np.insert(dist_px, 0, np.nan)
        if fps and fps > 0:
            speed_px_per_s = speed_px_per_frame * fps
        else:
            speed_px_per_s = np.full_like(speed_px_per_frame, np.nan)
        trajectory["speed_px_s"] = speed_px_per_s
        if mm_per_px is not None:
            trajectory["speed_mm_s"] = speed_px_per_s * mm_per_px
        else:
            trajectory["speed_mm_s"] = speed_px_per_s
        return trajectory

    def _flag_frames(self, trajectory: pd.DataFrame, interp_mask: pd.DataFrame) -> pd.Series:
        missing = trajectory[["x_px", "y_px"]].isna().any(axis=1)
        interpolated = interp_mask.any(axis=1)
        flags = np.where(missing, "missing", np.where(interpolated, "interpolated", "raw"))
        return pd.Series(flags, index=trajectory.index)

    def _qc_stats(
        self,
        trajectory: pd.DataFrame,
        interp_mask: pd.DataFrame,
        mean_likelihood: np.ndarray,
        mm_per_px: float | None,
        fps: float | None,
    ) -> Dict[str, float]:
        missing_fraction = float(trajectory[["x_px", "y_px"]].isna().any(axis=1).mean())
        interp_fraction = float(interp_mask.any(axis=1).mean())
        mean_lh = float(np.nanmean(mean_likelihood)) if mean_likelihood.size else 0.0
        speed = trajectory["speed_px_s"].to_numpy(dtype=float)
        threshold = np.nanmedian(speed) + 5 * np.nanstd(speed)
        outliers = int(np.count_nonzero(speed > threshold)) if not np.isnan(threshold) else 0
        points_used = trajectory.get("points_used", pd.Series(dtype=float)).to_numpy(dtype=float)
        median_points_used = float(np.nanmedian(points_used)) if points_used.size else 0.0
        return {
            "frames_total": int(len(trajectory)),
            "fraction_nan": missing_fraction,
            "fraction_interpolated": interp_fraction,
            "mean_likelihood": mean_lh,
            "median_points_used": median_points_used,
            "outlier_frames": outliers,
            "mm_per_px": float(mm_per_px) if mm_per_px is not None else np.nan,
            "fps_used": fps if fps is not None else np.nan,
        }

    def export(self, df: pd.DataFrame, output_path: str | Path) -> Path:
        """Save processed bodypart tracks to disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return output_path

    def export_trajectory(self, df: pd.DataFrame, output_path: str | Path) -> Path:
        """Save VBC trajectory to disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return output_path

    def export_qc(self, qc: Dict[str, float], output_path: str | Path) -> Path:
        """Persist QC summary."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(qc, indent=2))
        return output_path
