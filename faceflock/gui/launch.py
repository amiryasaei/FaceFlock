"""Start the pastoral desktop GUI."""

from __future__ import annotations

import os
import sys

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QWizard

from faceflock.gui.branding import APP_NAME, LOGO_PATH
from faceflock.gui.main_window import MainWindow
from faceflock.gui.theme import apply_light_theme
from faceflock.user_paths import app_support_dir


def run_gui() -> int:
    os.environ.setdefault("MPLCONFIGDIR", str(app_support_dir() / ".matplotlib"))
    (app_support_dir() / ".matplotlib").mkdir(parents=True, exist_ok=True)

    from faceflock.user_paths import is_setup_complete
    from faceflock.gui.setup_wizard import SetupWizard

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    if LOGO_PATH.is_file():
        app.setWindowIcon(QIcon(str(LOGO_PATH)))
    apply_light_theme(app)

    if not is_setup_complete():
        wiz = SetupWizard()
        if wiz.exec() != int(QWizard.DialogCode.Accepted):
            pass

    mw = MainWindow()
    mw.show()
    return app.exec()
