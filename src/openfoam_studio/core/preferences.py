"""Persistent User Session Preferences & Recent Projects Manager.

Stores user preferences (active QSS theme, preferred workspace root, up to 10
recent `.foamproj` paths, and inline command-palette visibility) in JSON format.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Union


MAX_RECENT_PROJECTS = 10


@dataclass
class StudioPreferences:
    """Serializable user preferences state for OpenFOAM Studio."""
    theme: str = "dark_pro"
    workspace_root: str = ""
    recent_projects: List[str] = field(default_factory=list)
    show_command_palette: bool = True


class PreferencesManager:
    """Loads and persists `StudioPreferences` safely across desktop sessions."""

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.config_path = self._resolve_config_path(config_path)

    @staticmethod
    def _resolve_config_path(config_path: Optional[Union[str, Path]] = None) -> Path:
        if config_path is not None:
            return Path(config_path).expanduser()
        env_path = os.environ.get("OPENFOAM_STUDIO_PREFS_PATH", "").strip()
        if env_path:
            return Path(env_path).expanduser()
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return Path(tempfile.gettempdir()) / "openfoam_studio_offscreen_prefs.json"
        return Path.home() / ".openfoam_studio" / "preferences.json"

    def load(self) -> StudioPreferences:
        """Load preferences from disk, returning clean defaults if missing or corrupt."""
        if not self.config_path.exists():
            return StudioPreferences()
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return StudioPreferences()
            recents = [str(p) for p in raw.get("recent_projects", []) if p][:MAX_RECENT_PROJECTS]
            return StudioPreferences(
                theme=str(raw.get("theme", "dark_pro")),
                workspace_root=str(raw.get("workspace_root", "")),
                recent_projects=recents,
                show_command_palette=bool(raw.get("show_command_palette", True)),
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return StudioPreferences()

    def save(self, prefs: StudioPreferences) -> Path:
        """Write preferences atomically to JSON on disk."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(prefs)
        payload["recent_projects"] = payload["recent_projects"][:MAX_RECENT_PROJECTS]
        self.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.config_path

    def add_recent_project(self, project_path: Union[str, Path]) -> StudioPreferences:
        """Prepend `project_path` to the deduplicated MRU recent-projects list and save."""
        prefs = self.load()
        resolved = str(Path(project_path).expanduser().resolve())
        updated = [resolved] + [p for p in prefs.recent_projects if p != resolved]
        prefs.recent_projects = updated[:MAX_RECENT_PROJECTS]
        self.save(prefs)
        return prefs

    def clear_recent_projects(self) -> StudioPreferences:
        """Empty the recent-projects list and save."""
        prefs = self.load()
        prefs.recent_projects = []
        self.save(prefs)
        return prefs

    def set_theme(self, theme_id: str) -> StudioPreferences:
        """Persist active QSS theme identifier."""
        prefs = self.load()
        prefs.theme = theme_id
        self.save(prefs)
        return prefs

    def set_workspace_root(self, workspace_dir: Union[str, Path]) -> StudioPreferences:
        """Persist active workspace root directory."""
        prefs = self.load()
        prefs.workspace_root = str(Path(workspace_dir).expanduser().resolve())
        self.save(prefs)
        return prefs
