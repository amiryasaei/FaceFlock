"""Open photos or their containing folder (volunteer-facing)."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget


def open_local_file(photo_path: str, parent: QWidget | None = None) -> bool:
    """Open the photo itself in the default viewer (if it exists)."""
    file_path = Path(photo_path).expanduser().resolve()
    if not file_path.is_file():
        return False
    if QDesktopServices.openUrl(QUrl.fromLocalFile(str(file_path))):
        return True
    win = parent or (QApplication.instance().activeWindow() if QApplication.instance() else None)
    QMessageBox.warning(win, "Could not open photo", str(file_path))
    return False


def open_photo_directory(photo_path: str, parent: QWidget | None = None) -> None:
    fld = Path(photo_path).expanduser().resolve().parent
    if QDesktopServices.openUrl(QUrl.fromLocalFile(str(fld))):
        return
    win = parent or (QApplication.instance().activeWindow() if QApplication.instance() else None)
    QMessageBox.warning(win, "Could not open folder", str(fld))
