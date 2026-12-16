"""Safe Per-Study Writable Workspace Manager for OpenFOAM Studio.

Ensures packaged desktop bundles (e.g. macOS `.app` launched with `cwd == /`) and
multi-study sessions always write OpenFOAM case files into a verified writable
per-case directory (`~/Documents/OpenFOAM_Studio_Workspace/<case_name>/`) with
graceful fallback for restricted or CI environments.
"""

import os
import re
import tempfile
from pathlib import Path
from typing import List, Optional, Union


class WorkspaceManager:
    """Resolves and validates writable OpenFOAM Studio workspace directories."""

    DEFAULT_FOLDER_NAME = "OpenFOAM_Studio_Workspace"

    @staticmethod
    def sanitize_case_folder_name(case_name: str) -> str:
        """Convert an arbitrary study title into a clean filesystem directory name."""
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (case_name or "").strip())
        cleaned = cleaned.strip("._-")
        return cleaned or "OpenFOAM_Study"

    @staticmethod
    def is_writable_directory(directory: Path) -> bool:
        """Verify that `directory` can be created and written to on the host filesystem."""
        try:
            directory = Path(directory).expanduser()
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / ".ofs_write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return True
        except OSError:
            return False

    @classmethod
    def candidate_workspace_roots(
        cls, preferred: Optional[Union[str, Path]] = None
    ) -> List[Path]:
        """Return ordered candidate workspace roots from most preferred to guaranteed fallback."""
        candidates: List[Path] = []
        if preferred:
            candidates.append(Path(preferred).expanduser())

        env_ws = os.environ.get("OPENFOAM_STUDIO_WORKSPACE", "").strip()
        if env_ws:
            candidates.append(Path(env_ws).expanduser())

        # Offscreen CI/unit-test isolation so automated tests never clutter ~/Documents
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen" and not preferred and not env_ws:
            candidates.append(Path(tempfile.gettempdir()) / "openfoam_studio_test_workspace")

        home = Path.home()
        candidates.append(home / "Documents" / cls.DEFAULT_FOLDER_NAME)
        candidates.append(home / f".{cls.DEFAULT_FOLDER_NAME.lower()}")
        candidates.append(Path(tempfile.gettempdir()) / cls.DEFAULT_FOLDER_NAME)
        return candidates

    @classmethod
    def ensure_writable_workspace(
        cls, preferred: Optional[Union[str, Path]] = None
    ) -> Path:
        """Return the first verified writable workspace root directory."""
        for candidate in cls.candidate_workspace_roots(preferred):
            if cls.is_writable_directory(candidate):
                return candidate.resolve()
        fallback = Path(tempfile.mkdtemp(prefix="openfoam_studio_ws_"))
        return fallback.resolve()

    @classmethod
    def resolve_case_dir(
        cls,
        case_name: str,
        workspace_root: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Resolve `<workspace_root>/<sanitized_case_name>` without overwriting sibling studies."""
        root = cls.ensure_writable_workspace(workspace_root)
        safe_name = cls.sanitize_case_folder_name(case_name)
        return root / safe_name

    @staticmethod
    def list_workspace_studies(workspace_root: Union[str, Path]) -> List[Path]:
        """Return sorted OpenFOAM case directories inside `workspace_root`."""
        root = Path(workspace_root).expanduser()
        if not root.exists() or not root.is_dir():
            return []
        studies: List[Path] = []
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "system" / "controlDict").exists():
                studies.append(child)
        return studies
