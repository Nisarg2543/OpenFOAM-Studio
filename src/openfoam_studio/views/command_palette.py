"""Docked Inline `Ctrl+K` Fuzzy Command & Asset Quick-Launcher.

Provides zero-popup, keyboard-driven fuzzy search and instant execution across all
30 canonical CFD benchmarks, 28 ParaView+ 3D filters, 28 engineering materials,
5 multiphysics setup wizards, themes, and studio diagnostic/export commands.
"""

from dataclasses import dataclass
from typing import Callable, List, Sequence

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


@dataclass
class CommandPaletteItem:
    """Single searchable entry in the docked command palette."""
    item_id: str
    category: str       # Benchmark | 3D Filter | Material | Wizard | Action | Theme
    title: str
    subtitle: str = ""
    keywords: str = ""
    callback: Callable[[], None] | None = None


def score_palette_item(query: str, item: CommandPaletteItem) -> int:
    """Return a non-negative fuzzy relevance score (0 = no match, higher = stronger match)."""
    tokens = [tok for tok in query.lower().strip().split() if tok]
    if not tokens:
        return 1

    title_l = item.title.lower()
    cat_l = item.category.lower()
    sub_l = item.subtitle.lower()
    kw_l = item.keywords.lower()
    haystack = f"{cat_l} {title_l} {sub_l} {kw_l}"

    total_score = 0
    for tok in tokens:
        if title_l.startswith(tok):
            total_score += 120
        elif f" {tok}" in f" {title_l}":
            total_score += 95
        elif tok in title_l:
            total_score += 75
        elif tok in cat_l:
            total_score += 55
        elif tok in kw_l or tok in sub_l:
            total_score += 45
        else:
            # Subsequence character match across title + category
            target = f"{cat_l} {title_l}"
            pos = 0
            matched = True
            for ch in tok:
                found = target.find(ch, pos)
                if found < 0:
                    matched = False
                    break
                pos = found + 1
            if matched and len(tok) >= 2:
                total_score += 20
            else:
                return 0
    return total_score


def fuzzy_filter_items(
    query: str,
    items: Sequence[CommandPaletteItem],
    limit: int = 14,
) -> List[CommandPaletteItem]:
    """Rank and filter `items` against multi-token `query`."""
    if not query.strip():
        return list(items[:limit])

    scored = []
    for idx, item in enumerate(items):
        sc = score_palette_item(query, item)
        if sc > 0:
            scored.append((-sc, idx, item))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored[:limit]]


class CommandPaletteBar(QWidget):
    """Docked inline `Ctrl+K` fuzzy command and asset search bar (zero floating popups)."""

    command_executed = Signal(str, str)  # (item_id, title)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._items: List[CommandPaletteItem] = []
        self._filtered: List[CommandPaletteItem] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 2)
        root.setSpacing(3)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.badge_label = QLabel("⌘K / Ctrl+K")
        self.badge_label.setStyleSheet(
            "font-size: 11px; font-weight: 700; padding: 2px 6px; "
            "border: 1px solid #007ACC; border-radius: 3px; color: #4FC3F7;"
        )
        top_row.addWidget(self.badge_label)

        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText(
            "Quick Launch (Ctrl+K): Search 30 benchmarks, 28 3D filters, 28 materials, 5 wizards, preflight & exports..."
        )
        self.search_input.setClearButtonEnabled(True)
        self.search_input.installEventFilter(self)
        top_row.addWidget(self.search_input, stretch=1)

        self.match_label = QLabel("")
        self.match_label.setStyleSheet("font-size: 11px; color: #90A4AE;")
        top_row.addWidget(self.match_label)

        self.btn_run = QPushButton("Run", self)
        self.btn_run.setToolTip("Execute highlighted Command Palette result (Enter)")
        self.btn_run.clicked.connect(self.execute_current_selection)
        top_row.addWidget(self.btn_run)

        root.addLayout(top_row)

        self.results_list = QListWidget(self)
        self.results_list.setMaximumHeight(175)
        self.results_list.hide()
        self.results_list.itemActivated.connect(lambda _: self.execute_current_selection())
        self.results_list.itemClicked.connect(lambda _: self.execute_current_selection())
        root.addWidget(self.results_list)

        self.search_input.textChanged.connect(self._on_query_changed)
        self.search_input.returnPressed.connect(self.execute_current_selection)

    def set_items(self, items: Sequence[CommandPaletteItem]) -> None:
        """Register the full catalog of searchable studio commands and assets."""
        self._items = list(items)
        self.match_label.setText(f"{len(self._items)} commands indexed")

    def focus_palette(self) -> None:
        """Focus the inline search box and expand top suggestions (`Ctrl+K` handler)."""
        self.show()
        self.search_input.setFocus()
        self.search_input.selectAll()
        self._refresh_results(self.search_input.text(), force_visible=True)

    def collapse_results(self) -> None:
        """Collapse the inline suggestion list without floating/closing any dock."""
        self.results_list.hide()

    def _on_query_changed(self, text: str) -> None:
        show_list = bool(text.strip())
        self._refresh_results(text, force_visible=show_list)

    def _refresh_results(self, query: str, force_visible: bool = False) -> None:
        self._filtered = fuzzy_filter_items(query, self._items, limit=14)
        self.results_list.clear()
        for entry in self._filtered:
            suffix = f"  —  {entry.subtitle}" if entry.subtitle else ""
            row = QListWidgetItem(f"[{entry.category}]  {entry.title}{suffix}")
            self.results_list.addItem(row)

        if self._filtered:
            self.results_list.setCurrentRow(0)

        if query.strip():
            self.match_label.setText(f"{len(self._filtered)} match(es)")
        else:
            self.match_label.setText(f"{len(self._items)} commands indexed")

        if force_visible and self._filtered:
            self.results_list.show()
        elif not query.strip():
            self.results_list.hide()

    def execute_current_selection(self) -> bool:
        """Execute the currently highlighted item and collapse the inline list."""
        if not self._filtered:
            q = self.search_input.text().strip()
            if not q:
                return False
            self._filtered = fuzzy_filter_items(q, self._items, limit=14)
            if not self._filtered:
                return False

        idx = self.results_list.currentRow()
        if idx < 0 or idx >= len(self._filtered):
            idx = 0

        chosen = self._filtered[idx]
        self.results_list.hide()
        self.search_input.blockSignals(True)
        self.search_input.clear()
        self.search_input.blockSignals(False)
        self.match_label.setText(f"{len(self._items)} commands indexed")

        if chosen.callback is not None:
            chosen.callback()
        self.command_executed.emit(chosen.item_id, chosen.title)
        return True

    def eventFilter(self, watched, event) -> bool:
        if watched is self.search_input and event.type() == QEvent.KeyPress:
            key = event.key()
            if key == Qt.Key_Down:
                if self.results_list.isHidden():
                    self._refresh_results(self.search_input.text(), force_visible=True)
                elif self.results_list.count() > 0:
                    nxt = min(self.results_list.currentRow() + 1, self.results_list.count() - 1)
                    self.results_list.setCurrentRow(nxt)
                return True
            if key == Qt.Key_Up and not self.results_list.isHidden() and self.results_list.count() > 0:
                prv = max(self.results_list.currentRow() - 1, 0)
                self.results_list.setCurrentRow(prv)
                return True
            if key == Qt.Key_Escape:
                self.search_input.clear()
                self.collapse_results()
                return True
        return super().eventFilter(watched, event)
