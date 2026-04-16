"""Thin wrapper around DeepLabCut inference."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
try:  # Python 3.8/3.9 compatibility
    from importlib import metadata as importlib_metadata
except ImportError:  # pragma: no cover - fallback for older interpreters
    import importlib_metadata  # type: ignore


class DLCEngine:
    """Manage loading and running a trained DeepLabCut model."""

    def __init__(self, config_path: str | Path) -> None:
        config_path = Path(config_path)
        self.config_path = config_path / "config.yaml" if config_path.is_dir() else config_path

    def run_inference(self, video_path: str | Path, output_dir: str | Path) -> Path:
        """Run DLC inference on a video and return path to the CSV output."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"DLC config not found: {self.config_path}")
        try:
            import deeplabcut
        except ImportError as exc:
            raise RuntimeError(
                "DeepLabCut is required for inference. Install deeplabcut to run the model."
            ) from exc

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = Path(video_path)

        analyze_fn = self._resolve_analyze_videos(deeplabcut)
        analyze_fn(
            str(self.config_path),
            [str(video_path)],
            destfolder=str(output_dir),
            save_as_csv=True,
            videotype=video_path.suffix,
        )
        candidates = sorted(output_dir.glob(f"{video_path.stem}*filtered.csv"))
        if not candidates:
            candidates = sorted(output_dir.glob(f"{video_path.stem}*csv"))
        if not candidates:
            raise FileNotFoundError(f"No DLC CSV outputs found in {output_dir}")
        return candidates[-1]

    def list_bodyparts(self) -> List[str]:
        """Return model bodyparts defined in the DLC config (placeholder)."""
        if not self.config_path.exists():
            return []
        try:
            import yaml
        except ImportError:
            return []
        config: Dict[str, object] = yaml.safe_load(self.config_path.read_text()) or {}
        bodyparts = config.get("bodyparts") or config.get("multianimalbodyparts") or []
        if isinstance(bodyparts, dict):
            bodyparts = list(bodyparts.values())
        return list(bodyparts) if isinstance(bodyparts, list) else []

    def _resolve_analyze_videos(self, deeplabcut):
        """Return the correct analyze_videos callable or raise a helpful error."""
        analyze_fn = getattr(deeplabcut, "analyze_videos", None)
        if analyze_fn and callable(analyze_fn):
            return analyze_fn

        try:
            from deeplabcut.core import analyze_videos as core_analyze_videos  # type: ignore
        except Exception:
            core_analyze_videos = None
        if core_analyze_videos and callable(core_analyze_videos):
            return core_analyze_videos

        try:
            version = importlib_metadata.version("deeplabcut")
        except importlib_metadata.PackageNotFoundError:
            version = None
        version_msg = f"Detected deeplabcut {version}" if version else "deeplabcut is not installed"
        raise RuntimeError(
            f"DeepLabCut installation is missing analyze_videos ({version_msg}). "
            "Install a full DeepLabCut release (e.g. `pip install 'deeplabcut>=2.3'`) "
            "and ensure it is on PYTHONPATH."
        )
