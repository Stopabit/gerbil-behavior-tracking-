"""End-to-end processing pipeline tying DLC inference to downstream outputs."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from config import AppConfig
from .arena import ArenaCalibration
from .dlc_engine import DLCEngine
from .heatmaps import HeatmapGenerator
from .metrics import MetricsComputer
from .plots import PlotFactory
from .tracking import TrackPostProcessor
from .video_io import VideoReader, render_keypoints_video


@dataclass
class SessionResults:
    """Container for the generated artifacts of one session."""

    session_dir: Path
    source_video: Path
    calibration_path: Path
    raw_dlc_csv: Path
    processed_tracks_csv: Path
    trajectory_csv: Path
    qc_path: Path
    labeled_video: Path | None
    heatmap_geometric_png: Path | None
    heatmap_presence_png: Path | None
    trajectory_png: Path | None
    track_on_frame_png: Path | None
    metrics_summary_csv: Path
    metrics_framewise_csv: Path | None


class ProcessingPipeline:
    """Coordinates DLC inference and downstream artifact creation for a single video."""

    def __init__(
        self,
        config: AppConfig,
        dlc_engine: DLCEngine | None = None,
        post_processor: TrackPostProcessor | None = None,
        heatmaps: HeatmapGenerator | None = None,
        plot_factory: PlotFactory | None = None,
        primary_keypoint: str | None = None,
    ) -> None:
        self.config = config
        self.dlc_engine = dlc_engine or DLCEngine(self.config.paths.dlc_config)
        self.post = post_processor or TrackPostProcessor()
        self.heatmaps = heatmaps or HeatmapGenerator()
        self.plot_factory = plot_factory or PlotFactory()
        self.primary_keypoint = primary_keypoint or self._default_keypoint()

    def _default_keypoint(self) -> str:
        parts = self.dlc_engine.list_bodyparts()
        return parts[0] if parts else "nose"

    def run(self, calibration: ArenaCalibration) -> SessionResults:
        """Execute inference, filtering, visualization and metrics for one video."""
        if not calibration.video_path:
            raise ValueError("Calibration must include video_path.")

        session_dir, subdirs = self._prepare_session(calibration.video_path)
        calibration_path = calibration.save(self.config.paths.sessions, filename="arena.json")

        video_reader = VideoReader(calibration.video_path)

        raw_csv = self.dlc_engine.run_inference(calibration.video_path, subdirs["dlc"])
        processed_df = self.post.process(raw_csv)
        processed_csv = self.post.export(processed_df, subdirs["dlc"] / "tracks_processed.csv")

        fps = video_reader.fps()
        metrics = MetricsComputer.from_calibration(calibration)
        trajectory_df, qc = self.post.build_virtual_center(
            processed_df, fps=fps, mm_per_px=metrics.mm_per_px, cm_per_px=metrics.cm_per_px
        )
        trajectory_csv = self.post.export_trajectory(trajectory_df, subdirs["tracking"] / "trajectory_framewise.csv")
        qc_path = self.post.export_qc(qc, subdirs["tracking"] / "qc.json")

        keypoints = self._infer_keypoints(processed_df)
        labeled_video = render_keypoints_video(
            calibration.video_path,
            processed_df,
            subdirs["dlc"] / "labeled.mp4",
            keypoints=keypoints,
            fps=fps,
        )

        coord_x = "x_mm" if "x_mm" in trajectory_df.columns else "x_px"
        coord_y = "y_mm" if "y_mm" in trajectory_df.columns else "y_px"
        coord_x_px, coord_y_px = "x_px", "y_px"
        heatmap_geometric_png = self.heatmaps.save_heatmap(
            trajectory_df,
            subdirs["figures"] / "heatmap_geometric.png",
            x_col=coord_x,
            y_col=coord_y,
        )

        first_frame_bgr = video_reader.first_frame()
        frame_shape = None
        base_frame_rgb = None
        if first_frame_bgr is not None:
            import cv2  # imported lazily to avoid dependency errors

            base_frame_rgb = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = base_frame_rgb.shape
            frame_shape = (h, w)
        elif coord_x_px in trajectory_df and coord_y_px in trajectory_df:
            x_vals = trajectory_df[coord_x_px].to_numpy(dtype=float)
            y_vals = trajectory_df[coord_y_px].to_numpy(dtype=float)
            max_x = np.nanmax(x_vals)
            max_y = np.nanmax(y_vals)
            if np.isfinite(max_x) and np.isfinite(max_y):
                frame_shape = (int(max_y) + 1, int(max_x) + 1)
                base_frame_rgb = np.full((frame_shape[0], frame_shape[1], 3), 240, dtype=np.uint8)

        heatmap_presence_png = None
        if frame_shape:
            heatmap_presence_png = self.heatmaps.save_presence_heatmap(
                trajectory_df,
                subdirs["figures"] / "heatmap_accumulated.png",
                frame_shape=frame_shape,
                base_frame_rgb=base_frame_rgb,
                video_reader=video_reader,
                tracks_df=processed_df,
                x_col=coord_x_px,
                y_col=coord_y_px,
            )

        trajectory_png = self.plot_factory.trajectory(
            trajectory_df, x_col=coord_x, y_col=coord_y, output=subdirs["figures"] / "track.png"
        )
        track_on_frame_png = None
        if base_frame_rgb is not None:
            track_on_frame_png = self.plot_factory.track_on_frame(
                trajectory_df,
                frame_rgb=base_frame_rgb,
                x_col=coord_x_px,
                y_col=coord_y_px,
                output=subdirs["figures"] / "track_on_frame.png",
            )

        summary_metrics = metrics.summarize(trajectory_df, fps=fps)
        metrics_summary_csv = subdirs["metrics"] / "metrics_summary.csv"
        pd.DataFrame([summary_metrics]).to_csv(metrics_summary_csv, index=False)
        framewise_metrics = metrics.framewise_metrics(trajectory_df, fps=fps)
        metrics_framewise_csv = subdirs["metrics"] / "metrics_framewise.csv"
        framewise_metrics.to_csv(metrics_framewise_csv, index=False)

        return SessionResults(
            session_dir=session_dir,
            source_video=session_dir / calibration.video_path.name,
            calibration_path=calibration_path,
            raw_dlc_csv=raw_csv,
            processed_tracks_csv=processed_csv,
            trajectory_csv=trajectory_csv,
            qc_path=qc_path,
            labeled_video=labeled_video,
            heatmap_geometric_png=heatmap_geometric_png,
            heatmap_presence_png=heatmap_presence_png,
            trajectory_png=trajectory_png,
            track_on_frame_png=track_on_frame_png,
            metrics_summary_csv=metrics_summary_csv,
            metrics_framewise_csv=metrics_framewise_csv,
        )

    def _prepare_session(self, video_path: Path) -> tuple[Path, Dict[str, Path]]:
        session_dir = self.config.paths.sessions / video_path.stem
        session_dir.mkdir(parents=True, exist_ok=True)
        subdirs = {
            "dlc": session_dir / "dlc",
            "tracking": session_dir / "tracking",
            "metrics": session_dir / "metrics",
            "figures": session_dir / "figures",
        }
        for path in subdirs.values():
            path.mkdir(parents=True, exist_ok=True)
        dest_video = session_dir / video_path.name
        if not dest_video.exists():
            shutil.copy2(video_path, dest_video)
        return session_dir, subdirs

    def _infer_keypoints(self, df: pd.DataFrame) -> List[str]:
        candidates = []
        for col in df.columns:
            if col.endswith("_x"):
                base = col[:-2]
                if f"{base}_y" in df.columns:
                    candidates.append(base)
        return candidates or [self.primary_keypoint]
