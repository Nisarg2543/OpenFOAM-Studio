"""QSS Theme & Vector Icon Loader for OpenFOAM Studio.

Loads bundled Qt Style Sheets (`dark_pro.qss`, `light_clean.qss`, `high_contrast.qss`)
and `app_icon.svg` from `openfoam_studio/themes/`, supporting both standard Python
packages and frozen PyInstaller desktop bundles (`sys._MEIPASS`).
"""

import sys
from pathlib import Path
from typing import Dict


class ThemeManager:
    """Manages packaged QSS themes and vector branding assets."""

    AVAILABLE_THEMES: Dict[str, str] = {
        "dark_pro": "Dark Pro (Engineering Default)",
        "light_clean": "Light Clean (Daylight Studio)",
        "high_contrast": "High Contrast (Accessibility)",
    }

    @staticmethod
    def themes_directory() -> Path:
        """Locate the `openfoam_studio/themes` asset directory in source or PyInstaller mode."""
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            frozen_dir = Path(meipass) / "openfoam_studio" / "themes"
            if frozen_dir.exists():
                return frozen_dir
        return Path(__file__).resolve().parent.parent / "themes"

    @classmethod
    def stylesheet_path(cls, theme_id: str) -> Path:
        """Return the `.qss` file path for `theme_id` (defaulting to `dark_pro`)."""
        key = theme_id if theme_id in cls.AVAILABLE_THEMES else "dark_pro"
        return cls.themes_directory() / f"{key}.qss"

    @classmethod
    def load_stylesheet(cls, theme_id: str = "dark_pro") -> str:
        """Read and return the QSS stylesheet text for `theme_id`."""
        qss_path = cls.stylesheet_path(theme_id)
        if qss_path.exists():
            return qss_path.read_text(encoding="utf-8")
        return ""

    @classmethod
    def diagnostics_inline_style(cls, theme_id: str = "dark_pro") -> str:
        """Return matching QTextEdit CSS for the docked Diagnostics & Verification inspector."""
        if theme_id == "light_clean":
            return (
                "background-color: #FFFFFF; color: #1F2328; "
                "border: 1px solid #D0D7DE; padding: 6px; font-size: 12px;"
            )
        if theme_id == "high_contrast":
            return (
                "background-color: #000000; color: #FFFFFF; "
                "border: 2px solid #FFD600; padding: 6px; font-size: 12px;"
            )
        return (
            "background-color: #141418; color: #E0E0E0; "
            "border: 1px solid #2A2A34; padding: 6px; font-size: 12px;"
        )

    @classmethod
    def app_icon_path(cls) -> Path:
        """Return path to the bundled vector SVG application icon."""
        return cls.themes_directory() / "app_icon.svg"
