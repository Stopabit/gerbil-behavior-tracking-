"""Global configuration for the Gerbil OFT toolkit."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# Default DLC project provided by the user; falls back to the local stub if missing.
DEFAULT_DLC_PROJECT = Path("/Users/stopabit/Documents/Lab Population Ecology/DLC_projects/GerbilOFT-Stopabit-2025-11-23")


@dataclass
class Paths:
    """Convenience container for frequently used project paths."""

    data_root: Path = PROJECT_ROOT / "data"
    temp_frames: Path = data_root / "temp_frames"
    sessions: Path = data_root / "sessions"
    models: Path = PROJECT_ROOT / "models"
    dlc_project: Path = DEFAULT_DLC_PROJECT if DEFAULT_DLC_PROJECT.exists() else models / "DLC"
    dlc_config: Path = dlc_project / "config.yaml"


@dataclass
class AppConfig:
    """Top-level configuration values."""

    fps_override: float | None = None
    cache_temp_frames: bool = True
    default_session_name: str = "session_001"
    paths: Paths = field(default_factory=Paths)

    def ensure_directories(self) -> None:
        """Create required directories if they do not yet exist."""
        for path in (
            self.paths.data_root,
            self.paths.temp_frames,
            self.paths.sessions,
            self.paths.models,
            self.paths.dlc_project,
        ):
            path.mkdir(parents=True, exist_ok=True)
