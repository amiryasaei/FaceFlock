"""Modal progress while InsightFace models download on first use."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QEventLoop, QThread, Qt
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from faceflock.gui.workers import ModelBootstrapWorker
from faceflock.model_bootstrap import models_present
from faceflock.user_messages import friendly_model_download_error


def ensure_models_with_progress(parent: QWidget | None, model_root: Path) -> bool:
    """
    Download buffalo_l models if missing, showing a blocking progress dialog.

    Returns True when models are ready; False if download failed or was cancelled.
    """
    if models_present(model_root):
        return True

    from PyQt6.QtWidgets import QProgressDialog

    dlg = QProgressDialog(
        "Downloading FaceFlock components…\n\n"
        "One-time download. Please keep your internet connection on.",
        None,
        0,
        0,
        parent,
    )
    dlg.setWindowTitle("FaceFlock")
    dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
    dlg.setMinimumDuration(0)
    dlg.setCancelButton(None)
    dlg.show()
    QApplication.processEvents()

    thread = QThread()
    worker = ModelBootstrapWorker(model_root)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)

    loop = QEventLoop()
    error_msg: list[str] = []

    def _done() -> None:
        dlg.close()
        loop.quit()

    def _fail(msg: str) -> None:
        error_msg.append(msg)
        dlg.close()
        loop.quit()

    worker.finished.connect(_done)
    worker.failed.connect(_fail)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)

    thread.start()
    loop.exec()

    if error_msg:
        win = parent or (QApplication.activeWindow() if QApplication.instance() else None)
        QMessageBox.critical(
            win,
            "Download failed",
            friendly_model_download_error(RuntimeError(error_msg[0])),
        )
        return False
    return models_present(model_root)
