"""Browse… widgets for folders; saved under ~/Library/Application Support/FaceFlock (etc.)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PyQt6.QtWidgets import QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget

from faceflock.runtime_config import resolved_config
from faceflock.settings import AppConfig
from faceflock.user_paths import load_folder_settings, save_folder_settings

def browse_dir(owner: QWidget, dlg: str) -> str | None:
    return QFileDialog.getExistingDirectory(owner, dlg) or None

class FolderFields(QWidget):
    """Volunteer-facing folder picker.

    Catalogue and model locations stay automatic so non-technical users only
    choose the two folders they already understand: event photos and member portraits.
    """

    def __init__(self) -> None:
        super().__init__()
        self.events = QLineEdit()
        self.registration = QLineEdit()

        self.catalogue = QLineEdit()
        self.ai_models = QLineEdit()
        self.events.setPlaceholderText("Church snapshots—subfolders scanned automatically.")

        self.registration.setPlaceholderText('Each member photo: e.g. "742.png" or "742.jpg".')
        grp = QGroupBox("Folders (Browse…)")

        vz = QVBoxLayout(grp)
        spec = (
            (self.events, "Event-photo root folder", "Select event-photo folder"),
            (self.registration, "Registration portraits folder", "Select registrations"),
        )

        for field, headline, dlg in spec:

            vz.addWidget(self._lane(field, headline, dlg))

        QVBoxLayout(self).addWidget(grp)

        self._hydrate()

    def _lane(self, field: QLineEdit, headline: str, dlg_title: str) -> QWidget:

        slab = QWidget()
        col = QVBoxLayout(slab)

        col.setContentsMargins(0, 0, 0, 0)

        col.addWidget(QLabel(headline))

        row = QHBoxLayout()

        row.addWidget(field)

        btn = QPushButton("Browse…")

        btn.clicked.connect(lambda: self._stuff(field, dlg_title))

        row.addWidget(btn)

        col.addLayout(row)

        return slab

    def _stuff(self, field: QLineEdit, dlg_title: str) -> None:

        sel = browse_dir(self, dlg_title)

        if sel:

            field.setText(sel)

    def _hydrate(self) -> None:

        baseline = resolved_config()

        stash = load_folder_settings()

        self.events.setText(stash.get("events_dir", "") or str(baseline.events_dir.expanduser().resolve()))

        self.registration.setText(stash.get("registration_dir", "") or str(baseline.registration_dir.expanduser().resolve()))

        self.catalogue.setText(stash.get("lancedb_dir", "") or str(baseline.lancedb_dir.expanduser().resolve()))

        self.ai_models.setText(stash.get("model_root", "") or str(baseline.model_root.expanduser().resolve()))

    def persist(self, parent: QWidget) -> bool:

        blobs: dict[str, str] = {}

        for key, fld in (
            ("events_dir", self.events),
            ("registration_dir", self.registration),
        ):

            trimmed = fld.text().strip()

            if not trimmed:

                QMessageBox.warning(parent, 'Missing folder', 'Event photos and member portraits each need a path.')

                return False

            blobs[key] = trimmed

        baseline = resolved_config()
        blobs["lancedb_dir"] = self.catalogue.text().strip() or str(baseline.lancedb_dir)
        extras = self.ai_models.text().strip()

        ev = Path(blobs["events_dir"]).expanduser()

        rg = Path(blobs["registration_dir"]).expanduser()

        if not ev.is_dir() or not rg.is_dir():

            QMessageBox.warning(parent, 'Cannot access', 'Event or registration folder missing.')

            return False

        Path(blobs["lancedb_dir"]).expanduser().mkdir(parents=True, exist_ok=True)

        if extras:

            blobs["model_root"] = extras

        save_folder_settings(blobs)

        QMessageBox.information(parent, 'Stored', 'Choices reload next launch.')

        return True

    def baked_config(self) -> AppConfig | None:
        stash = load_folder_settings()
        live = {
            "events_dir": self.events.text().strip(),
            "registration_dir": self.registration.text().strip(),
            "lancedb_dir": self.catalogue.text().strip(),
            "model_root": self.ai_models.text().strip(),
        }
        fused: dict[str, Path] = {}

        for key in ("events_dir", "registration_dir", "lancedb_dir", "model_root"):
            combo = live.get(key) or stash.get(key)
            if key != "model_root" and not combo:
                QMessageBox.warning(self, "Folders incomplete", 'Use the "Setup" tab first.')
                return None
            if combo:
                fused[key] = Path(combo).expanduser()
        fused["lancedb_dir"].mkdir(parents=True, exist_ok=True)
        baseline = resolved_config()

        return replace(
            baseline,

            events_dir=fused["events_dir"],

            registration_dir=fused["registration_dir"],

            lancedb_dir=fused["lancedb_dir"],

            model_root=fused.get("model_root", baseline.model_root),
        )


