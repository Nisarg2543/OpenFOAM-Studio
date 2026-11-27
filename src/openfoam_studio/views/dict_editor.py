"""Docked OpenFOAM Dictionary IDE & Syntax-Highlighted Live Editor."""

from pathlib import Path
from typing import Optional
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QPlainTextEdit,
    QPushButton, QLabel, QSplitter
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QSyntaxHighlighter, QTextCharFormat, QColor
import re

from openfoam_studio.core.dict_validator import OpenFOAMDictValidator


class OpenFOAMHighlighter(QSyntaxHighlighter):
    """Syntax highlighter tailored for OpenFOAM ASCII dictionaries."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rules = []

        kw_fmt = QTextCharFormat()
        kw_fmt.setForeground(QColor("#569CD6"))
        kw_fmt.setFontWeight(QFont.Bold)
        keywords = [
            "FoamFile", "version", "format", "class", "location", "object",
            "dimensions", "internalField", "boundaryField", "uniform", "nonuniform",
            "type", "value", "fixedValue", "zeroGradient", "noSlip", "empty",
            "symmetry", "slip", "movingWallVelocity", "waveTransmissive",
            "totalPressure", "pressureInletOutletVelocity", "application",
            "startFrom", "startTime", "stopAt", "endTime", "deltaT", "writeControl",
            "writeInterval", "vertices", "blocks", "edges", "boundary", "hex",
            "simpleGrading", "transportModel", "simulationType", "RAS", "RASModel",
            "functions", "forceCoeffs", "regions", "boxToCell",
        ]
        for kw in keywords:
            self.rules.append((re.compile(rf"\b{kw}\b"), kw_fmt))

        num_fmt = QTextCharFormat()
        num_fmt.setForeground(QColor("#B5CEA8"))
        self.rules.append((re.compile(r"\b[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\b"), num_fmt))

        str_fmt = QTextCharFormat()
        str_fmt.setForeground(QColor("#CE9178"))
        self.rules.append((re.compile(r'"[^"]*"'), str_fmt))

        dim_fmt = QTextCharFormat()
        dim_fmt.setForeground(QColor("#DCDCAA"))
        self.rules.append((re.compile(r"\[[^\]]+\]"), dim_fmt))

        comment_fmt = QTextCharFormat()
        comment_fmt.setForeground(QColor("#6A9955"))
        self.rules.append((re.compile(r"//[^\n]*"), comment_fmt))

    def highlightBlock(self, text: str):
        for pattern, fmt in self.rules:
            for match in pattern.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), fmt)


class DictionaryEditorWidget(QWidget):
    """Docked OpenFOAM Dictionary Inspector, Validator, and Live Editor."""

    dictionary_saved = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.case_dir: Optional[Path] = None
        self.active_rel_path: Optional[str] = None

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)

        # Toolbar
        bar = QHBoxLayout()
        self.btn_refresh = QPushButton("Reload Files")
        self.btn_refresh.clicked.connect(self.refresh_file_list)
        bar.addWidget(self.btn_refresh)

        self.btn_validate = QPushButton("Validate Syntax")
        self.btn_validate.clicked.connect(self.validate_current_buffer)
        bar.addWidget(self.btn_validate)

        self.btn_save = QPushButton("Save Dictionary")
        self.btn_save.clicked.connect(self.save_current_buffer)
        bar.addWidget(self.btn_save)

        self.status_label = QLabel("Generate dictionaries to inspect 0/, constant/, and system/ files.")
        self.status_label.setStyleSheet("color: #B0BEC5; padding-left: 8px;")
        bar.addWidget(self.status_label)
        bar.addStretch()
        root_layout.addLayout(bar)

        # Split view: file list (left) + syntax-highlighted editor (right)
        splitter = QSplitter(Qt.Horizontal)

        self.file_list = QListWidget()
        self.file_list.setMaximumWidth(250)
        self.file_list.setStyleSheet(
            "QListWidget { background-color: #1A1A20; color: #E0E0E0; border: 1px solid #2E2E38; }"
            "QListWidget::item:selected { background-color: #094771; color: #FFF; }"
        )
        self.file_list.currentTextChanged.connect(self._on_file_selected)
        splitter.addWidget(self.file_list)

        self.editor = QPlainTextEdit()
        self.editor.setFont(QFont("Courier New", 11))
        self.editor.setStyleSheet(
            "QPlainTextEdit { background-color: #121216; color: #D4D4D4; border: 1px solid #2E2E38; }"
        )
        self.highlighter = OpenFOAMHighlighter(self.editor.document())
        splitter.addWidget(self.editor)
        splitter.setStretchFactor(1, 3)

        root_layout.addWidget(splitter)

    def set_case_directory(self, case_dir: Path):
        """Point the editor at an OpenFOAM case directory and refresh its file list."""
        self.case_dir = Path(case_dir)
        self.refresh_file_list()

    def refresh_file_list(self):
        """Scan 0/, constant/, and system/ subdirectories for OpenFOAM dictionaries."""
        self.file_list.clear()
        if not self.case_dir or not self.case_dir.exists():
            return

        rel_paths = []
        for sub in ("0", "constant", "system"):
            sub_dir = self.case_dir / sub
            if sub_dir.exists():
                for f in sorted(sub_dir.iterdir()):
                    if f.is_file() and not f.name.startswith("."):
                        rel_paths.append(f"{sub}/{f.name}")

        for script_name in ("Allrun", "Allclean", "submit_slurm.sh", "submit_pbs.pbs"):
            if (self.case_dir / script_name).is_file():
                rel_paths.append(script_name)

        for rp in rel_paths:
            self.file_list.addItem(rp)

        if rel_paths:
            self.file_list.setCurrentRow(0)
            self.status_label.setText(f"Loaded {len(rel_paths)} OpenFOAM dictionaries from {self.case_dir.name}/")
        else:
            self.editor.clear()
            self.status_label.setText("No dictionaries found yet — click 'Generate Dictionaries' in the toolbar.")

    def _on_file_selected(self, rel_path: str):
        if not rel_path or not self.case_dir:
            return
        full_path = self.case_dir / rel_path
        if full_path.exists():
            self.active_rel_path = rel_path
            self.editor.setPlainText(full_path.read_text(encoding="utf-8", errors="ignore"))
            self.validate_current_buffer()

    def validate_current_buffer(self) -> bool:
        """Run OpenFOAMDictValidator (or POSIX/HPC script check) on the active buffer."""
        fname = self.active_rel_path or "dictionary"
        txt = self.editor.toPlainText()
        if fname in ("Allrun", "Allclean") or fname.endswith((".sh", ".pbs")):
            has_shebang = txt.lstrip().startswith("#!/bin/")
            if has_shebang:
                self.status_label.setStyleSheet("color: #00E676; padding-left: 8px;")
                self.status_label.setText(f"✓ {fname}: Valid POSIX / HPC execution script")
                return True
            self.status_label.setStyleSheet("color: #FF5252; padding-left: 8px;")
            self.status_label.setText(f"✗ {fname}: Missing #!/bin/sh or #!/bin/bash shebang header")
            return False
        res = OpenFOAMDictValidator.validate_text(txt, fname)
        if res.is_valid and res.warning_count == 0:
            self.status_label.setStyleSheet("color: #00E676; padding-left: 8px;")
            self.status_label.setText(f"✓ {fname}: Valid OpenFOAM syntax (0 errors, 0 warnings)")
        elif res.is_valid:
            first_w = res.issues[0]
            self.status_label.setStyleSheet("color: #FFD54F; padding-left: 8px;")
            self.status_label.setText(f"⚠ {fname}: {res.warning_count} warning(s) — Line {first_w.line}: {first_w.message}")
        else:
            first_e = next(i for i in res.issues if i.severity == "ERROR")
            self.status_label.setStyleSheet("color: #FF5252; padding-left: 8px;")
            self.status_label.setText(f"✗ {fname}: {res.error_count} error(s) — Line {first_e.line}: {first_e.message}")
        return res.is_valid

    def save_current_buffer(self) -> bool:
        """Validate and save edited dictionary text back to disk."""
        if not self.case_dir or not self.active_rel_path:
            return False
        full_path = self.case_dir / self.active_rel_path
        full_path.write_text(self.editor.toPlainText(), encoding="utf-8")
        ok = self.validate_current_buffer()
        self.dictionary_saved.emit(self.active_rel_path)
        return ok
