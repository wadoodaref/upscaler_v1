"""Face-model manager dialog: download the SCRFD detector, GFPGAN v1.4 and
CodeFormer from inside the app, with SHA-256 verification.

Before this dialog existed the only way to get these models was copying
them from the dev machine's sibling face-swap projects, so on any other
machine face restoration just said "Missing in models folder".
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (QDialog, QFormLayout, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QVBoxLayout,
                               QWidget)

from ..core.face_models import FACE_MODELS, FaceModelSpec, download_face_model
from ..util.config import MODELS_DIR

log = logging.getLogger(__name__)


def _size_mb(n: int) -> str:
    return f"{n / (1 << 20):.0f} MB"


class _DownloadWorker(QObject):
    progress = Signal(int, int)          # downloaded, total
    finished = Signal(str)               # filename
    failed = Signal(str)                 # error message

    def __init__(self, spec: FaceModelSpec, models_dir: Path) -> None:
        super().__init__()
        self.spec = spec
        self.models_dir = models_dir

    def run(self) -> None:
        try:
            download_face_model(self.spec, self.models_dir,
                                progress_cb=lambda d, t: self.progress.emit(d, t))
            self.finished.emit(self.spec.filename)
        except Exception as e:                                     # noqa: BLE001
            log.warning("Face model download failed for %s: %s", self.spec.filename, e)
            self.failed.emit(str(e))


class FaceModelsDialog(QDialog):
    """One row per face model: name, size, status, Download button."""

    def __init__(self, parent: QWidget | None = None, models_dir: Path = MODELS_DIR) -> None:
        super().__init__(parent)
        self.models_dir = models_dir
        self.setWindowTitle("Download Face Models")
        self.setMinimumWidth(480)
        self._threads: list[QThread] = []
        self._rows: dict[str, tuple[QLabel, QPushButton, QProgressBar]] = {}

        layout = QVBoxLayout(self)
        intro = QLabel("Face restoration needs these models (downloaded once, "
                       "verified with SHA-256, stored in the models folder).")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        for spec in FACE_MODELS:
            row = QVBoxLayout()
            name = QLabel(f"<b>{spec.display_name}</b> — {_size_mb(spec.size_bytes)}")
            name.setWordWrap(True)
            status = QLabel("")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setVisible(False)
            btn = QPushButton("Download")
            btn.clicked.connect(lambda _c=False, s=spec: self._start_download(s))
            btn_row = QHBoxLayout()
            btn_row.addWidget(btn)
            btn_row.addStretch()
            row.addWidget(name)
            row.addWidget(QLabel(spec.description))
            row.addWidget(status)
            row.addWidget(bar)
            row.addLayout(btn_row)
            form.addRow(row)
            self._rows[spec.filename] = (status, btn, bar)
        layout.addLayout(form)

        close_row = QHBoxLayout()
        close_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

        self._refresh()

    def _refresh(self) -> None:
        for spec in FACE_MODELS:
            status, btn, bar = self._rows[spec.filename]
            if (self.models_dir / spec.filename).is_file():
                status.setText("Installed ✓")
                btn.setEnabled(False)
                btn.setText("Installed")
                bar.setVisible(False)
            else:
                status.setText("Not downloaded")
                btn.setEnabled(True)
                btn.setText("Download")

    def _start_download(self, spec: FaceModelSpec) -> None:
        status, btn, bar = self._rows[spec.filename]
        btn.setEnabled(False)
        btn.setText("Downloading…")
        bar.setVisible(True)
        bar.setValue(0)
        status.setText("Downloading…")

        thread = QThread(self)
        worker = _DownloadWorker(spec, self.models_dir)
        worker.moveToThread(thread)
        worker.progress.connect(lambda d, t: bar.setValue(int(d * 100 / max(1, t))))
        worker.progress.connect(
            lambda d, t: status.setText(f"Downloading… {_size_mb(d)} / {_size_mb(t)}"))
        worker.finished.connect(lambda _f: self._on_done(spec, True, ""))
        worker.failed.connect(lambda err: self._on_done(spec, False, err))
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.started.connect(worker.run)
        thread.finished.connect(worker.deleteLater)
        self._threads.append(thread)
        thread.start()

    def _on_done(self, spec: FaceModelSpec, ok: bool, err: str) -> None:
        status, btn, bar = self._rows[spec.filename]
        bar.setVisible(False)
        if ok:
            status.setText("Installed ✓ (SHA-256 verified)")
            btn.setEnabled(False)
            btn.setText("Installed")
        else:
            status.setText(f"Download failed: {err}")
            btn.setEnabled(True)
            btn.setText("Retry download")
