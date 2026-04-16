"""Batch processing utilities for folders of videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from config import AppConfig
from .dlc_engine import DLCEngine
from .tracking import TrackPostProcessor


@dataclass
class BatchProcessor:
    """Coordinate DLC inference and post-processing across many videos."""

    config: AppConfig
    dlc_engine: DLCEngine
    post: TrackPostProcessor

    def discover_videos(self, folder: str | Path) -> List[Path]:
        """Return a list of video files in the target folder."""
        folder = Path(folder)
        return sorted([p for p in folder.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}])

    def process(self, folder: str | Path) -> List[Path]:
        """Run the full pipeline over all videos in a folder."""
        outputs: List[Path] = []
        for video in self.discover_videos(folder):
            session_dir = self.config.paths.sessions / video.stem
            session_dir.mkdir(parents=True, exist_ok=True)

            dlc_output = self.dlc_engine.run_inference(video, session_dir)
            tracks = self.post.process(dlc_output)
            processed_path = self.post.export(tracks, session_dir / "tracks_processed.csv")
            outputs.append(processed_path)
        return outputs
