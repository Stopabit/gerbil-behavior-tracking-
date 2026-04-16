"""Plotting helpers for the OFT pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class PlotFactory:
    """Create trajectory and metric plots."""

    min_points: int = 10

    def trajectory(
        self,
        df: pd.DataFrame,
        x_col: str = "x_px",
        y_col: str = "y_px",
        output: Optional[str | Path] = None,
    ) -> Path | None:
        """Plot XY trajectory from VBC coordinates and save to disk."""
        if x_col not in df or y_col not in df:
            return None
        x = df[x_col].to_numpy(dtype=float)
        y = df[y_col].to_numpy(dtype=float)
        valid = (~pd.isna(x)) & (~pd.isna(y))
        if valid.sum() < self.min_points:
            print(f"[plot] Skipping trajectory plot, not enough valid points in {x_col}/{y_col}.")
            return None
        height = float(np.nanmax(y[valid])) if valid.any() else np.nan
        if not np.isfinite(height):
            print(f"[plot] Skipping trajectory plot, could not resolve arena height from {y_col}.")
            return None
        fig, ax = plt.subplots()
        ax.plot(x[valid], height - y[valid], linewidth=1)
        unit = "mm" if x_col.endswith("_mm") else "pixels"
        ax.set_xlabel(f"X ({unit})")
        ax.set_ylabel(f"Y ({unit})")
        ax.set_title("Trajectory")
        output_path = Path(output) if output else None
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            return output_path
        plt.close(fig)
        return None

    def track_on_frame(
        self,
        df: pd.DataFrame,
        frame_rgb: Optional[np.ndarray],
        output: Optional[str | Path] = None,
        x_col: str = "x_px",
        y_col: str = "y_px",
    ) -> Path | None:
        """Overlay trajectory on top of a reference frame."""
        if frame_rgb is None:
            print("[plot] Skipping track-on-frame plot because no frame is available.")
            return None
        if x_col not in df or y_col not in df:
            return None
        x = df[x_col].to_numpy(dtype=float)
        y = df[y_col].to_numpy(dtype=float)
        valid = (~pd.isna(x)) & (~pd.isna(y))
        if valid.sum() < self.min_points:
            print(f"[plot] Skipping track-on-frame, not enough valid points in {x_col}/{y_col}.")
            return None

        fig, ax = plt.subplots()
        ax.imshow(frame_rgb, origin="upper")
        ax.plot(x[valid], y[valid], linewidth=2, color="deepskyblue")
        ax.axis("off")
        output_path = Path(output) if output else None
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            return output_path
        plt.close(fig)
        return None
