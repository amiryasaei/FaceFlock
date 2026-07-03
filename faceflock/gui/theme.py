"""Light UI theme (white backgrounds) regardless of system dark mode.

A Fusion palette provides sane base colors; a global QSS stylesheet is layered
on top to give the app a clean, friendly, modern look around the church's navy
brand accent. Designed for non-technical users on ordinary Windows laptops:
generous spacing, readable fonts, touch-friendly controls, high contrast.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

# --- Brand palette -------------------------------------------------------
NAVY = "#21346B"          # primary brand accent
NAVY_DARK = "#1B2A5B"     # pressed / deep accent
NAVY_HOVER = "#2A4189"    # hover accent
NAVY_SOFT = "#E8ECF6"     # tinted fills (selected tab, light chips)

INK = "#1F2533"           # primary text
MUTED = "#5B6373"         # secondary text
BORDER = "#D4D9E3"        # control borders
BORDER_FOCUS = NAVY
SURFACE = "#FFFFFF"        # cards / inputs
CANVAS = "#F5F7FB"         # window background
ALT_ROW = "#F3F6FC"        # alternating table row
HEADER_BG = "#EEF1F8"      # table header / group title
SUCCESS = "#1E7A46"        # GPU available green


def _stylesheet() -> str:
    return f"""
/* ---------- Base ---------- */
* {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}}
QWidget {{
    color: {INK};
    font-size: 14px;
}}
QMainWindow, QDialog, QWizard {{
    background: {CANVAS};
}}

/* ---------- Headings ---------- */
QLabel[heading="true"] {{
    font-size: 18px;
    font-weight: 700;
    color: {NAVY};
    padding: 2px 0 2px 0;
}}
QLabel[subheading="true"] {{
    font-size: 13px;
    color: {MUTED};
    padding-bottom: 2px;
}}
QLabel[hint="true"] {{
    color: {MUTED};
    font-size: 13px;
}}
QLabel[caption="true"] {{
    font-weight: 600;
    color: {INK};
}}

/* ---------- Tabs ---------- */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    background: {SURFACE};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 10px 22px;
    margin-right: 4px;
    font-size: 15px;
    font-weight: 600;
    border: 1px solid transparent;
    border-top-left-radius: 9px;
    border-top-right-radius: 9px;
}}
QTabBar::tab:hover {{
    color: {NAVY};
    background: {NAVY_SOFT};
}}
QTabBar::tab:selected {{
    color: {NAVY};
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-bottom: 3px solid {NAVY};
}}

/* ---------- Buttons ---------- */
QPushButton {{
    background: {SURFACE};
    color: {INK};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 9px 18px;
    min-height: 20px;
    font-size: 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    border-color: {NAVY_HOVER};
    background: {NAVY_SOFT};
}}
QPushButton:pressed {{
    background: #DCE2F2;
}}
QPushButton:disabled {{
    color: #9AA1AF;
    background: #F0F1F4;
    border-color: #E2E5EC;
}}

/* Primary action buttons (navy, filled) */
QPushButton[primary="true"] {{
    background: {NAVY};
    color: #FFFFFF;
    border: 1px solid {NAVY};
    padding: 10px 22px;
    font-size: 15px;
}}
QPushButton[primary="true"]:hover {{
    background: {NAVY_HOVER};
    border-color: {NAVY_HOVER};
}}
QPushButton[primary="true"]:pressed {{
    background: {NAVY_DARK};
    border-color: {NAVY_DARK};
}}
QPushButton[primary="true"]:disabled {{
    background: #A9B2CC;
    border-color: #A9B2CC;
    color: #F2F4FA;
}}

/* ---------- Text & number inputs ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {{
    background: {SURFACE};
    color: {INK};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 7px 10px;
    selection-background-color: {NAVY};
    selection-color: #FFFFFF;
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: #B8C0D2;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QComboBox:focus, QPlainTextEdit:focus {{
    border: 2px solid {BORDER_FOCUS};
    padding: 6px 9px;
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background: #F0F1F4;
    color: #9AA1AF;
}}
QComboBox::drop-down {{
    border: none;
    width: 26px;
}}
QComboBox::down-arrow {{
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid {MUTED};
    margin-right: 10px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    selection-background-color: {NAVY};
    selection-color: #FFFFFF;
    outline: none;
    padding: 4px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 20px;
    border-left: 1px solid {BORDER};
    background: {HEADER_BG};
}}
QSpinBox::up-button {{ border-top-right-radius: 7px; }}
QSpinBox::down-button {{ border-bottom-right-radius: 7px; }}
QDoubleSpinBox::up-button {{ border-top-right-radius: 7px; }}
QDoubleSpinBox::down-button {{ border-bottom-right-radius: 7px; }}

/* ---------- Group boxes ---------- */
QGroupBox {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 14px;
    padding: 14px 14px 10px 14px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 2px 8px;
    color: {NAVY};
    background: {NAVY_SOFT};
    border-radius: 6px;
}}

/* ---------- Tables ---------- */
QTableWidget, QTableView {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    gridline-color: #EAEDF4;
    alternate-background-color: {ALT_ROW};
    selection-background-color: {NAVY};
    selection-color: #FFFFFF;
    outline: none;
}}
QTableWidget::item, QTableView::item {{
    padding: 6px 8px;
}}
QTableWidget::item:selected, QTableView::item:selected {{
    background: {NAVY};
    color: #FFFFFF;
}}
QHeaderView::section {{
    background: {HEADER_BG};
    color: {NAVY};
    padding: 8px 8px;
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    font-weight: 700;
}}
QHeaderView::section:last {{
    border-right: none;
}}
QTableCornerButton::section {{
    background: {HEADER_BG};
    border: none;
}}

/* ---------- Plain text (log) ---------- */
QPlainTextEdit {{
    font-family: "Consolas", "Menlo", monospace;
    font-size: 13px;
}}

/* ---------- Splitter ---------- */
QSplitter::handle {{
    background: {BORDER};
    margin: 2px;
    border-radius: 2px;
}}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QSplitter::handle:hover {{ background: {NAVY_HOVER}; }}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {{
    background: transparent;
    width: 12px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #C3CADA;
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: {NAVY_HOVER}; }}
QScrollBar:horizontal {{
    background: transparent;
    height: 12px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #C3CADA;
    border-radius: 5px;
    min-width: 30px;
}}
QScrollBar::handle:horizontal:hover {{ background: {NAVY_HOVER}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* ---------- Status pills ---------- */
QLabel#progressLabel {{
    background: {HEADER_BG};
    color: {NAVY};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
}}
QLabel#gpuBadge {{
    border-radius: 9px;
    padding: 5px 12px;
    font-weight: 700;
    font-size: 13px;
}}
QLabel#gpuBadge[gpu="true"] {{
    color: {SUCCESS};
    background: #E4F2E9;
    border: 1px solid #BFE0CB;
}}
QLabel#gpuBadge[gpu="false"] {{
    color: {MUTED};
    background: {HEADER_BG};
    border: 1px solid {BORDER};
}}
QLabel#searchStatus {{
    color: {MUTED};
    font-style: italic;
}}

/* ---------- Tooltips ---------- */
QToolTip {{
    background: {INK};
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
}}

/* ---------- Message / wizard ---------- */
QMessageBox, QWizard {{
    background: {CANVAS};
}}
"""


def apply_light_theme(app: QApplication) -> None:
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyle("Fusion")

    white = QColor(SURFACE)
    canvas = QColor(CANVAS)
    text = QColor(INK)
    button = QColor("#f0f0f0")
    alt = QColor(ALT_ROW)
    highlight = QColor(NAVY)
    muted = QColor(MUTED)

    palette = QPalette()
    for group in (
        QPalette.ColorGroup.Active,
        QPalette.ColorGroup.Inactive,
        QPalette.ColorGroup.Disabled,
    ):
        palette.setColor(group, QPalette.ColorRole.Window, canvas)
        palette.setColor(group, QPalette.ColorRole.WindowText, text)
        palette.setColor(group, QPalette.ColorRole.Base, white)
        palette.setColor(group, QPalette.ColorRole.AlternateBase, alt)
        palette.setColor(group, QPalette.ColorRole.Text, text)
        palette.setColor(group, QPalette.ColorRole.Button, button)
        palette.setColor(group, QPalette.ColorRole.ButtonText, text)
        palette.setColor(group, QPalette.ColorRole.ToolTipBase, white)
        palette.setColor(group, QPalette.ColorRole.ToolTipText, text)
        palette.setColor(group, QPalette.ColorRole.PlaceholderText, muted)
        if group != QPalette.ColorGroup.Disabled:
            palette.setColor(group, QPalette.ColorRole.Highlight, highlight)
            palette.setColor(group, QPalette.ColorRole.HighlightedText, white)

    app.setPalette(palette)
    app.setStyleSheet(_stylesheet())
