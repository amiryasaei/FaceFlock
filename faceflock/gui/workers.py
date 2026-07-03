"""Background workers so the PyQt UI stays responsive."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from faceflock.indexer import index_events
from faceflock.model_bootstrap import ensure_models
from faceflock.settings import AppConfig


class ModelBootstrapWorker(QObject):
    """Download InsightFace buffalo_l weights on a background thread."""

    finished = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, model_root: Path) -> None:
        super().__init__()
        self._model_root = model_root

    def run(self) -> None:
        try:
            ensure_models(self._model_root)
            self.finished.emit()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class IndexWorker(QObject):
    """Runs ``index_events`` without tqdm; signals back to the GUI thread."""

    finished = pyqtSignal(dict)
    progress = pyqtSignal(str, int, float)  # path, face_count, seconds
    failed = pyqtSignal(str)

    def __init__(self, cfg: AppConfig, *, force_rescan: bool) -> None:
        super().__init__()
        self._cfg = cfg
        self._force = force_rescan

    def run(self) -> None:
        try:
            def on_done(path: str, faces: int, elapsed: float) -> None:
                self.progress.emit(path, faces, elapsed)

            summary = index_events(
                self._cfg,
                force_rescan=self._force,
                progress=False,
                on_image_done=on_done,
            )
            self.finished.emit(summary)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def spawn_index_worker(cfg: AppConfig, *, force_rescan: bool) -> tuple[QThread, IndexWorker]:
    thread = QThread()
    worker = IndexWorker(cfg, force_rescan=force_rescan)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    return thread, worker


class SearchWorker(QObject):
    """
    Run face search on a background thread so the UI stays fully responsive.

    Accepts a pre-created FaceEngine instance so the expensive model load
    only happens once (at app startup) rather than on every search.
    """

    finished = pyqtSignal(list)   # list[SearchHit]
    failed = pyqtSignal(str)

    def __init__(
        self,
        cfg: AppConfig,
        member_id: str,
        top_k: int,
        min_similarity: float,
        engine,  # FaceEngine — typed loosely to avoid circular import at module level
    ) -> None:
        super().__init__()
        self._cfg = cfg
        self._member_id = member_id
        self._top_k = top_k
        self._min_similarity = min_similarity
        self._engine = engine

    def run(self) -> None:
        try:
            from faceflock.database_manager import DatabaseManager
            from faceflock.member_store import MemberPhotoError, MemberStore

            store = MemberStore(self._engine, self._cfg)
            emb = store.embedding_for_member(self._member_id)

            db = DatabaseManager(self._cfg)
            hits = db.search_cosine(
                emb,
                top_k=self._top_k,
                min_similarity=self._min_similarity,
            )
            self.finished.emit(list(hits))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def spawn_search_worker(
    cfg: AppConfig,
    member_id: str,
    top_k: int,
    min_similarity: float,
    engine,
) -> tuple[QThread, SearchWorker]:
    thread = QThread()
    worker = SearchWorker(cfg, member_id, top_k, min_similarity, engine)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    return thread, worker
