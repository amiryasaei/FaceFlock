"""First-run setup wizard for non-technical users."""

from __future__ import annotations

from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWizard, QWizardPage

from faceflock.gui.path_fields import FolderFields
from faceflock.user_paths import mark_setup_complete


class IntroPage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Welcome to Church Vision")
        self.setSubTitle("This short setup stores your folder locations on this computer only.")
        v = QVBoxLayout(self)
        v.addWidget(
            QLabel(
                "You will pick:\n"
                "• Where your event photos live\n"
                "• Where member portraits live\n\n"
                "All processing stays on this machine. You can change folders later from the main window."
            )
        )


class FoldersPage(QWizardPage):
    def __init__(self, fields: FolderFields) -> None:
        super().__init__()
        self.setTitle("Choose folders")
        self.setSubTitle("Use Browse for each folder, then click Finish to save.")
        self._fields = fields
        v = QVBoxLayout(self)
        v.addWidget(fields)

    def validatePage(self) -> bool:
        wiz = self.wizard()
        parent = wiz if wiz is not None else self
        ok = self._fields.persist(parent)
        if ok:
            mark_setup_complete()
        return ok


class SetupWizard(QWizard):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Church Vision — Quick setup")
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)

        self._fields = FolderFields()
        self.addPage(IntroPage())
        self.addPage(FoldersPage(self._fields))
