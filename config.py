"""Global configuration for the Gerbil OFT toolkit."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# DLC project path: set GERBIL_DLC_PROJECT env var to override.
# Falls back to the bundled stub under models/DLC if nothing is configured.
def _resolve_dlc_project() -> Path:
    env = os.environ.get("GERBIL_DLC_PROJECT")
    if env:
        return Path(env)
    # Legacy macOS path — kept for convenience on the original machine.
    legacy = Path("/Users/stopabit/Documents/Lab Population Ecology/DLC_projects/GerbilOFT-Stopabit-2025-11-23")
    if legacy.exists():
        return legacy
    return PROJECT_ROOT / "models" / "DLC"


@dataclass
class Paths:
    """Convenience container for frequently used project paths."""

    data_root: Path = PROJECT_ROOT / "data"
    temp_frames: Path = data_root / "temp_frames"
    sessions: Path = data_root / "sessions"
    models: Path = PROJECT_ROOT / "models"
    dlc_project: Path = field(default_factory=_resolve_dlc_project)
    dlc_config: Path = field(init=False)

    def __post_init__(self) -> None:
        self.dlc_config = self.dlc_project / "config.yaml"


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
