"""PyQt main window: folders, scan, search with previews and export."""

from __future__ import annotations

import os
from pathlib import Path

from PyQt6.QtCore import Qt, QThread
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from faceflock.database_manager import DatabaseManager, SearchHit
from faceflock.face_engine import (
    FaceEngine,
    best_providers,
    gpu_diagnostics_report,
    is_gpu_available,
    provider_display_name,
)
from faceflock.file_ops import CollisionPolicy, copy_file_to_dir
from faceflock.filename_dates import parse_date_from_filename
from faceflock.gui.branding import APP_NAME, LOGO_PATH
from faceflock.gui.desktop_open import open_local_file, open_photo_directory
from faceflock.gui.model_bootstrap_dialog import ensure_models_with_progress
from faceflock.gui.path_fields import FolderFields
from faceflock.gui.preview_utils import AspectFitLabel, bgr_to_pixmap, crop_face_bgr, load_preview_pixmap
from faceflock.gui.scan_summary import format_scan_summary
from faceflock.gui.workers import spawn_index_worker, spawn_search_worker
from faceflock.hit_sorting import HitSortMode, sort_hits
from faceflock.image_pipeline import imread_unicode
from faceflock.member_store import MemberPhotoError, MemberStore
from faceflock.settings import CONFIG
from faceflock.user_messages import (
    friendly_face_read_error,
    friendly_scan_error,
    no_matches_message,
    no_search_index_message,
)


class MainWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(900, 560)
        self.resize(1180, 740)

        self._folders = FolderFields()
        self._prog = QLabel("Idle — ready when you are.")
        self._prog.setObjectName("progressLabel")
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("Scan progress will appear here. Run a Quick scan to begin.")

        # Scan thread state
        self._thr: QThread | None = None
        self._wrk: object | None = None

        # Search thread state
        self._search_thr: QThread | None = None
        self._search_wrk: object | None = None

        # Cached FaceEngine — created once, reused for all searches.
        # Loading the model takes 1-3 s; we pay that cost once at first
        # search and hold it for the session.
        self._face_engine: FaceEngine | None = None

        self._hits_raw: list[SearchHit] = []
        self._hits_view: list[SearchHit] = []
        self._current_member_id: str = ""

        tabs = QTabWidget()
        tabs.addTab(self._mk_setup_tab(), "Setup")
        tabs.addTab(self._mk_scan_tab(), "Scan pictures")
        tabs.addTab(self._mk_find_tab(), "Find someone")

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)
        self._add_logo_row(root)
        root.addWidget(tabs, 1)
        self._add_tips_row(root)

    # ------------------------------------------------------------------
    # Window lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """
        Guard against closing while a scan/search thread is running.

        Without this, Qt destroys a live QThread on window close and the app
        dies with a hard crash ("QThread: Destroyed while thread is still
        running"). The inference threads cannot be interrupted safely
        mid-image, so if the user insists on closing we exit the whole process
        immediately instead. Scan progress is checkpointed to the manifest
        every few hundred images, so an interrupted scan resumes from near
        where it stopped on the next run.
        """
        scanning = self._thr is not None and self._thr.isRunning()
        searching = self._search_thr is not None and self._search_thr.isRunning()
        if not scanning and not searching:
            event.accept()
            return

        work = "scan" if scanning else "search"
        resp = QMessageBox.question(
            self,
            "Work in progress",
            f"A {work} is still running.\n\n"
            "If you close now it will stop, and the next scan will continue "
            "from roughly where this one left off.\n\nClose anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if resp != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        event.accept()
        # Hard exit: skips Qt teardown of the still-running worker thread,
        # which would otherwise abort with a crash dialog.
        os._exit(0)

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    def _add_logo_row(self, root: QVBoxLayout) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(2, 0, 2, 4)
        title = QLabel(APP_NAME)
        title.setProperty("heading", True)
        row.addWidget(title, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row.addStretch()
        row.addWidget(self._logo_label(), 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        root.addLayout(row)

    def _add_tips_row(self, root: QVBoxLayout) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(0, 8, 0, 0)
        tips = QPushButton("Tips")
        tips.clicked.connect(self._show_tips)
        row.addWidget(tips, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        row.addStretch()

        # GPU status badge — shown in the bottom bar so it's always visible
        self._gpu_badge = QLabel(self._gpu_status_text())
        self._gpu_badge.setObjectName("gpuBadge")
        self._gpu_badge.setToolTip(
            "The AI inference engine being used.\n"
            "GPU is ~15× faster than CPU for scanning large photo libraries.\n"
            "Click for diagnostics."
        )
        self._gpu_badge.setProperty("gpu", "true" if is_gpu_available() else "false")
        self._gpu_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gpu_badge.mousePressEvent = lambda _ev: self._show_gpu_diagnostics()  # type: ignore[method-assign]
        row.addWidget(self._gpu_badge, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        root.addLayout(row)

    @staticmethod
    def _gpu_status_text() -> str:
        # Capability-based label shown at startup, before any model has loaded.
        # Note: this reflects what hardware is *available*, not what actually
        # bound — the badge is corrected to the real provider via
        # _set_gpu_badge() once an engine loads or a scan completes.
        providers = best_providers()
        label = provider_display_name(providers)
        return f"Acceleration: {label}"

    def _show_gpu_diagnostics(self) -> None:
        """Show provider diagnostics — readable over the phone for support."""
        report = gpu_diagnostics_report(self._face_engine)
        box = QMessageBox(self)
        box.setWindowTitle("Acceleration diagnostics")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("AI acceleration status on this computer:")
        box.setInformativeText(report)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.exec()

    def _set_gpu_badge(self, provider_label: str, *, is_gpu: bool) -> None:
        """Update the footer badge to reflect the provider actually in use."""
        if not hasattr(self, "_gpu_badge") or self._gpu_badge is None:
            return
        self._gpu_badge.setText(f"Acceleration: {provider_label}")
        self._gpu_badge.setProperty("gpu", "true" if is_gpu else "false")
        # Re-polish so the QSS state selector ([gpu="true"]/[gpu="false"]) repaints.
        style = self._gpu_badge.style()
        style.unpolish(self._gpu_badge)
        style.polish(self._gpu_badge)

    @staticmethod
    def _logo_label() -> QLabel:
        logo = QLabel()
        logo.setContentsMargins(0, 0, 0, 0)
        if LOGO_PATH.is_file():
            pix = QPixmap(str(LOGO_PATH))
            if not pix.isNull():
                logo.setPixmap(
                    pix.scaledToHeight(72, Qt.TransformationMode.SmoothTransformation)
                )
        return logo

    # ------------------------------------------------------------------
    # Setup tab
    # ------------------------------------------------------------------

    def _mk_setup_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(18, 18, 18, 18)
        v.setSpacing(12)
        heading = QLabel("Set up your folders")
        heading.setProperty("heading", True)
        v.addWidget(heading)
        hint = QLabel(
            'Tap "Browse…" for each folder, then Save. Paths stay on this computer only. '
            "If you skipped the first-time wizard, fill these in before scanning."
        )
        hint.setProperty("hint", True)
        hint.setWordWrap(True)
        v.addWidget(hint)
        v.addWidget(self._folders)
        pb = QPushButton("Save folders")
        pb.setProperty("primary", True)
        pb.setDefault(True)
        pb.clicked.connect(lambda: self._folders.persist(self))
        save_row = QHBoxLayout()
        save_row.addStretch(3)
        save_row.addWidget(pb, 1)
        v.addLayout(save_row)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------------
    # Scan tab
    # ------------------------------------------------------------------

    def _mk_scan_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(18, 18, 18, 18)
        v.setSpacing(12)
        heading = QLabel("Scan your photos")
        heading.setProperty("heading", True)
        v.addWidget(heading)
        hint = QLabel(
            "Use Quick scan after adding new event photos. "
            "Use Rebuild all only when results look stale/wrong, photos were deleted or moved, "
            "or you want to start the catalogue over."
        )
        hint.setProperty("hint", True)
        hint.setWordWrap(True)
        v.addWidget(hint)
        row = QHBoxLayout()
        row.setSpacing(10)
        q = QPushButton("Quick scan")
        q.setProperty("primary", True)
        f = QPushButton("Rebuild all")
        q.clicked.connect(lambda: self._go_scan(False))
        f.clicked.connect(lambda: self._go_scan(True))
        row.addWidget(q)
        row.addWidget(f)
        row.addStretch(1)
        vw = QWidget()
        vw.setLayout(row)
        v.addWidget(vw)
        v.addWidget(self._prog)
        v.addWidget(self._log, 1)
        footnote = QLabel(
            "First scan may download AI face models if they are not present yet. "
            "Keep the computer online once, or ask your tech helper to pre-install models."
        )
        footnote.setProperty("hint", True)
        footnote.setWordWrap(True)
        v.addWidget(footnote)
        return w

    def _go_scan(self, full: bool) -> None:
        cfg = self._folders.baked_config()
        if cfg is None:
            QMessageBox.warning(self, "Pick folders", 'Use the "Setup" tab first.')
            return
        if self._thr is not None and self._thr.isRunning():
            QMessageBox.information(self, "Busy", "Wait for the current scan to finish.")
            return
        if self._search_thr is not None and self._search_thr.isRunning():
            # Scanning and searching share the AI model and the photo catalogue;
            # running both at once doubles memory and can drop the table a
            # search is reading ("Rebuild all"). Keep them mutually exclusive.
            QMessageBox.information(
                self, "Busy", "A search is still running. Wait for it to finish, then scan."
            )
            return
        if not ensure_models_with_progress(self, cfg.model_root):
            return
        # Invalidate the cached engine — a rescan may have changed the model root.
        self._face_engine = None
        self._log.clear()
        self._prog.setText("Scanning…")
        tt, ww = spawn_index_worker(cfg, force_rescan=full)
        ww.progress.connect(self._pulse)
        ww.finished.connect(self._finish_scan)
        ww.failed.connect(self._fail_scan)
        ww.finished.connect(tt.quit)
        ww.failed.connect(tt.quit)
        tt.finished.connect(ww.deleteLater)
        tt.finished.connect(self._clear_scan_thread)
        tt.start()
        self._thr = tt
        self._wrk = ww

    def _clear_scan_thread(self) -> None:
        self._thr = None
        self._wrk = None

    def _pulse(self, path: str, faces: int, _sec: float) -> None:
        nm = Path(path).name
        self._prog.setText(f"{nm}: {faces} face(s) found")
        self._log.appendPlainText(nm)

    def _finish_scan(self, summary: dict) -> None:
        errs = summary.get("errors") or []
        msg = format_scan_summary(summary)
        self._log.appendPlainText("\nDONE\n" + msg)
        # Update the footer badge with the provider the scan actually used.
        provider = str(summary.get("active_provider") or "")
        if provider:
            is_gpu = any(tag in provider for tag in ("GPU", "CUDA", "DirectML"))
            self._set_gpu_badge(provider, is_gpu=is_gpu)
        if errs:
            QMessageBox.warning(self, "Scan had errors", msg)
        elif int(summary.get("face_rows_written") or 0) == 0:
            QMessageBox.warning(
                self,
                "No faces stored",
                msg
                + "\n\nNo faces were saved. Check that photos contain clear faces, "
                "or contact support with the error details above.",
            )
        else:
            QMessageBox.information(self, "Scan finished", msg)
        self._prog.setText("Idle.")

    def _fail_scan(self, txt: str) -> None:
        self._prog.setText("Failed.")
        self._log.appendPlainText("ERROR:\n" + txt)
        QMessageBox.critical(self, "Scan stopped", friendly_scan_error(RuntimeError(txt)))

    # ------------------------------------------------------------------
    # Find tab
    # ------------------------------------------------------------------

    def _mk_find_tab(self) -> QWidget:
        wg = QWidget()
        outer = QVBoxLayout(wg)
        outer.setContentsMargins(18, 18, 18, 18)
        outer.setSpacing(10)

        heading = QLabel("Find someone in your photos")
        heading.setProperty("heading", True)
        outer.addWidget(heading)

        top = QHBoxLayout()
        top.setSpacing(8)
        self._mid = QLineEdit()
        self._mid.setPlaceholderText("Member ID (same as portrait file name before the extension)")
        top.addWidget(QLabel("Member ID"))
        top.addWidget(self._mid)

        hk = QSpinBox()
        hk.setRange(5, 400)
        hk.setValue(25)
        self._hits_cap = hk
        top.addWidget(QLabel("Max"))
        top.addWidget(hk)

        mn = QDoubleSpinBox()
        mn.setRange(0.1, 0.99)
        mn.setDecimals(2)
        mn.setSingleStep(0.05)
        mn.setValue(CONFIG.similarity_threshold)
        self._sim_cut = mn
        top.addWidget(QLabel("Min match"))
        top.addWidget(mn)

        self._search_btn = QPushButton("Search")
        self._search_btn.setProperty("primary", True)
        self._search_btn.clicked.connect(self._find_member)
        top.addWidget(self._search_btn)
        outer.addLayout(top)

        # Status line shown during/after search
        self._search_status = QLabel("Enter a Member ID and click Search to find their photos.")
        self._search_status.setObjectName("searchStatus")
        outer.addWidget(self._search_status)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Sort by"))
        self._sort_combo = QComboBox()
        for mode, label in (
            (HitSortMode.match_desc, "Match score (high first)"),
            (HitSortMode.det_score_desc, "Detection confidence"),
            (HitSortMode.date_desc, "Date (newest first)"),
            (HitSortMode.date_asc, "Date (oldest first)"),
            (HitSortMode.filename_asc, "File name (A–Z)"),
        ):
            self._sort_combo.addItem(label, mode)
        self._sort_combo.currentIndexChanged.connect(self._refresh_hit_table)
        controls.addWidget(self._sort_combo)

        controls.addWidget(QLabel("Filter"))
        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("Optional text filter on file name or path")
        self._filter_edit.textChanged.connect(lambda _t: self._refresh_hit_table())
        controls.addWidget(self._filter_edit, 1)
        outer.addLayout(controls)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        lv = QVBoxLayout(left)
        self._grid = QTableWidget(0, 5)
        self._grid.setHorizontalHeaderLabels(["Match", "Picture", "Face #", "Det.", "Date"])
        hdr = self._grid.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self._grid.verticalHeader().setVisible(False)
        self._grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._grid.cellDoubleClicked.connect(self._open_clicked_row)
        self._grid.currentCellChanged.connect(self._on_row_changed)
        results_lbl = QLabel("Results — select a row to preview; double-click opens the photo")
        results_lbl.setProperty("caption", True)
        lv.addWidget(results_lbl)
        lv.addWidget(self._grid)

        btn_row = QGridLayout()
        o_file = QPushButton("Open photo")
        o_file.clicked.connect(self._open_selected_file)
        o_folder = QPushButton("Show in folder")
        o_folder.clicked.connect(self._open_selected_folder)
        btn_row.addWidget(o_file, 0, 0)
        btn_row.addWidget(o_folder, 0, 1)

        copy_row = QHBoxLayout()
        copy_btn = QPushButton("Copy selected photos to…")
        copy_btn.clicked.connect(self._copy_selected_to_folder)
        copy_row.addWidget(copy_btn)

        lv.addLayout(btn_row)
        lv.addLayout(copy_row)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self._lbl_member = QLabel("Member portrait")
        self._pix_member = AspectFitLabel(min_side=80)
        self._lbl_event = QLabel("Event photo")
        self._pix_event = AspectFitLabel(min_side=100)
        self._lbl_crop = QLabel("Detected face crop")
        self._pix_crop = AspectFitLabel(min_side=80)
        for lbl in (self._lbl_member, self._lbl_event, self._lbl_crop):
            lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            lbl.setProperty("caption", True)
        rv.addWidget(self._lbl_member)
        rv.addWidget(self._pix_member, 3)
        rv.addWidget(self._lbl_event)
        rv.addWidget(self._pix_event, 4)
        rv.addWidget(self._lbl_crop)
        rv.addWidget(self._pix_crop, 3)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([680, 460])
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)
        return wg

    # ------------------------------------------------------------------
    # Engine management
    # ------------------------------------------------------------------

    def _get_or_create_engine(self, cfg) -> FaceEngine | None:
        """
        Return the cached FaceEngine, creating it on first call.

        The model is loaded once and held for the lifetime of the window,
        eliminating the 1–3 s model-load penalty on every search.
        Uses auto-detected best providers (CUDA → DirectML → CPU).
        """
        if self._face_engine is None:
            try:
                self._face_engine = FaceEngine(
                    cfg.model_root,
                    providers=best_providers(),
                )
                # Correct the footer badge to the provider that actually bound
                # (CUDA may be listed but fall back to CPU at load time).
                self._set_gpu_badge(
                    self._face_engine.active_provider,
                    is_gpu=self._face_engine.using_gpu,
                )
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "Model load failed",
                    f"Could not load the AI face model:\n{exc}\n\n"
                    "Try running a Quick Scan first to ensure models are downloaded.",
                )
                return None
        return self._face_engine

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _find_member(self) -> None:
        cfg = self._folders.baked_config()
        if cfg is None:
            QMessageBox.warning(self, "Folders", 'Choose folders on the "Setup" tab.')
            return
        member = self._mid.text().strip()
        if not member:
            QMessageBox.warning(self, "Member ID", "Type the membership ID that matches a portrait file.")
            return
        if self._search_thr is not None and self._search_thr.isRunning():
            QMessageBox.information(self, "Busy", "Wait for the current search to finish.")
            return
        if self._thr is not None and self._thr.isRunning():
            # Mutually exclusive with scanning — see _go_scan for rationale.
            QMessageBox.information(
                self,
                "Scan in progress",
                "Photos are still being scanned. Search will work as soon as the scan finishes.",
            )
            return

        db = DatabaseManager(cfg)
        if not db.table_exists():
            QMessageBox.warning(self, "No catalogue yet", no_search_index_message())
            return
        if not ensure_models_with_progress(self, cfg.model_root):
            return

        engine = self._get_or_create_engine(cfg)
        if engine is None:
            return

        # Disable the button and show status so the user knows search is running
        self._search_btn.setEnabled(False)
        self._search_status.setText("Searching…")
        self._current_member_id = member

        tt, ww = spawn_search_worker(
            cfg,
            member,
            self._hits_cap.value(),
            float(self._sim_cut.value()),
            engine,
        )
        ww.finished.connect(self._on_search_finished)
        ww.failed.connect(self._on_search_failed)
        ww.finished.connect(tt.quit)
        ww.failed.connect(tt.quit)
        tt.finished.connect(ww.deleteLater)
        tt.finished.connect(self._clear_search_thread)
        tt.start()
        self._search_thr = tt
        self._search_wrk = ww

        # Load the member portrait preview while search runs (fast, no model needed)
        self._load_member_preview(cfg, engine)

    def _on_search_finished(self, hits: list) -> None:
        self._search_btn.setEnabled(True)
        self._hits_raw = list(hits)
        count = len(hits)
        self._search_status.setText(
            f"Found {count} match(es)." if count else "No matches found."
        )
        if not hits:
            QMessageBox.information(self, "No matches", no_matches_message())
        self._refresh_hit_table()

    def _on_search_failed(self, txt: str) -> None:
        self._search_btn.setEnabled(True)
        self._search_status.setText("Search failed.")
        from faceflock.member_store import MemberPhotoError
        # Determine whether this is a portrait-not-found error vs a deeper failure
        if "registration" in txt.lower() or "no detectable" in txt.lower():
            QMessageBox.warning(self, "Registration portrait", txt)
        else:
            QMessageBox.critical(self, "Could not read face", friendly_face_read_error(RuntimeError(txt)))

    def _clear_search_thread(self) -> None:
        self._search_thr = None
        self._search_wrk = None

    def _load_member_preview(self, cfg, engine: FaceEngine) -> None:
        """Load the registration portrait thumbnail (no inference needed)."""
        try:
            path = MemberStore(engine, cfg).registration_path(self._current_member_id)
        except Exception:
            self._pix_member.setSourcePixmap(None)
            return
        pix = load_preview_pixmap(path, max_side=720)
        self._pix_member.setSourcePixmap(pix)

    # ------------------------------------------------------------------
    # Results table
    # ------------------------------------------------------------------

    def _filter_hits(self, hits: list[SearchHit]) -> list[SearchHit]:
        needle = self._filter_edit.text().strip().lower()
        if not needle:
            return hits
        out: list[SearchHit] = []
        for h in hits:
            p = Path(h.image_path)
            if needle in p.name.lower() or needle in str(p).lower():
                out.append(h)
        return out

    def _refresh_hit_table(self) -> None:
        if not self._hits_raw:
            self._hits_view = []
            self._grid.setRowCount(0)
            self._clear_preview_panes()
            return
        mode = self._sort_combo.currentData()
        if not isinstance(mode, HitSortMode):
            mode = HitSortMode.match_desc
        ordered = sort_hits(list(self._hits_raw), mode)
        self._hits_view = self._filter_hits(ordered)
        tbl = self._grid
        tbl.setRowCount(len(self._hits_view))
        for r, hi in enumerate(self._hits_view):
            tbl.setItem(r, 0, QTableWidgetItem(f"{hi.similarity:.3f}"))
            cell = QTableWidgetItem(Path(hi.image_path).name)
            cell.setData(Qt.ItemDataRole.UserRole, hi.image_path)
            cell.setToolTip(str(hi.image_path))
            tbl.setItem(r, 1, cell)
            tbl.setItem(r, 2, QTableWidgetItem(str(hi.face_index)))
            tbl.setItem(r, 3, QTableWidgetItem(f"{hi.det_score:.2f}"))
            p = Path(hi.image_path)
            parsed = parse_date_from_filename(p)
            tbl.setItem(r, 4, QTableWidgetItem(parsed.date().isoformat() if parsed else ""))
        if self._hits_view:
            self._grid.selectRow(0)

    def _clear_preview_panes(self) -> None:
        self._pix_event.setSourcePixmap(None)
        self._pix_crop.setSourcePixmap(None)

    def _on_row_changed(self, cur_row: int, _cur_col: int, _pr: int, _pc: int) -> None:
        if cur_row < 0 or cur_row >= len(self._hits_view):
            self._clear_preview_panes()
            return
        hit = self._hits_view[cur_row]
        path = Path(hit.image_path)
        bgr = imread_unicode(path)
        if bgr is None:
            self._pix_event.setSourcePixmap(None)
            self._pix_crop.setSourcePixmap(None)
            return
        self._pix_event.setSourcePixmap(bgr_to_pixmap(bgr, max_side=1200))
        crop = crop_face_bgr(bgr, hit.bbox)
        self._pix_crop.setSourcePixmap(bgr_to_pixmap(crop, max_side=520))

    # ------------------------------------------------------------------
    # Row/file helpers
    # ------------------------------------------------------------------

    def _path_cell(self, row: int) -> str | None:
        it = self._grid.item(row, 1)
        if it is None:
            return None
        data = it.data(Qt.ItemDataRole.UserRole)
        return str(data) if data else None

    def _open_clicked_row(self, row: int, _col: int) -> None:
        fp = self._path_cell(row)
        if fp:
            open_local_file(fp, self)

    def _selected_rows(self) -> list[int]:
        return sorted({ix.row() for ix in self._grid.selectedIndexes()})

    def _open_selected_file(self) -> None:
        rows = self._selected_rows()
        if not rows:
            QMessageBox.information(self, "Nothing selected", "Click a result row first.")
            return
        fp = self._path_cell(rows[0])
        if fp:
            open_local_file(fp, self)

    def _open_selected_folder(self) -> None:
        rows = self._selected_rows()
        if not rows:
            QMessageBox.information(self, "Nothing selected", "Click a result row first.")
            return
        fp = self._path_cell(rows[0])
        if fp:
            open_photo_directory(fp, self)

    def _copy_selected_to_folder(self) -> None:
        rows = self._selected_rows()
        if not rows:
            QMessageBox.information(self, "Nothing selected", "Select one or more rows.")
            return
        dest = QFileDialog.getExistingDirectory(self, "Choose folder for copies")
        if not dest:
            return
        policy = CollisionPolicy.rename
        copied = skipped = overwritten = 0
        for r in rows:
            fp = self._path_cell(r)
            if not fp:
                continue
            src = Path(fp)
            if not src.is_file():
                continue
            res = copy_file_to_dir(src, Path(dest), policy)
            if res.status == "skipped_exists":
                skipped += 1
            elif res.status == "overwritten":
                overwritten += 1
            else:
                copied += 1
        QMessageBox.information(
            self,
            "Copy finished",
            f"New copies: {copied}\nOverwritten: {overwritten}\nSkipped (already there): {skipped}\n\nDestination:\n{dest}",
        )

    # ------------------------------------------------------------------
    # Tips
    # ------------------------------------------------------------------

    def _show_tips(self) -> None:
        QMessageBox.information(
            self,
            "Tips",
            "1) Save folders, then run Quick scan.\n"
            "2) Member portraits can be PNG, JPG, HEIC, and more — the file name before the extension is the ID.\n"
            "3) Quick scan is for normal use after adding new photos.\n"
            "4) Rebuild all is slower; use it when results seem stale/wrong or photos were deleted or moved.\n"
            "5) Lower 'Min match' if you get no results.\n"
            "6) Use 'Copy selected photos' to gather matches into one folder for printing or sharing.\n"
            f"7) {self._gpu_status_text()}",
        )
