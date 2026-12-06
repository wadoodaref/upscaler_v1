"""Face-model registry and downloader.

The face-restoration models (SCRFD detector, GFPGAN v1.4, CodeFormer) are
not in the repo and were never downloadable from inside the app: the old
``fetch_models.ps1`` only copied them from the dev machine's sibling
``face_swap_v1``/``face_swap_v2`` folders, so on any other machine face
restoration just reported "Missing in models folder".

Every entry here was verified on 2026-12-06 by downloading the file and
running it in ONNX Runtime: the detector's 9 outputs match the SCRFD decode
in ``restorer.py``, GFPGAN takes a single ``[1, 3, 512, 512]`` float input,
and CodeFormer takes ``input`` plus a scalar double ``weight`` (the fidelity
control). The SHA-256 values below are the hashes of those verified files.

Sources: ``facefusion/models-3.0.0`` on Hugging Face (already the source of
the Real-ESRGAN models in ``models_registry.py``) for GFPGAN and CodeFormer;
``maze/faceX`` for the InsightFace ``det_10g.onnx`` (SCRFD-10GF from the
``buffalo_l`` pack). Both are community re-hosts of the upstream weights —
GFPGAN is TencentARC's, CodeFormer is sczhou's (S-Lab License 1.0), the
detector is InsightFace's — there is no official ONNX download for any of
the three, which is why the registry pins exact hashes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceModelSpec:
    id: str
    filename: str
    display_name: str
    size_bytes: int
    sha256: str
    download_url: str
    description: str


FACE_MODELS: list[FaceModelSpec] = [
    FaceModelSpec(
        id="det_10g",
        filename="det_10g.onnx",
        display_name="Face detector (SCRFD det_10g)",
        size_bytes=16_923_827,
        sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        download_url="https://huggingface.co/maze/faceX/resolve/main/det_10g.onnx",
        description="Finds faces and their 5 landmarks. Needed by both restorers.",
    ),
    FaceModelSpec(
        id="gfpgan_1.4",
        filename="gfpgan_1.4.onnx",
        display_name="GFPGAN v1.4",
        size_bytes=340_299_087,
        sha256="accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
        download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
        description="Fast face restorer, best for keeping the person's identity.",
    ),
    FaceModelSpec(
        id="codeformer",
        filename="codeformer.onnx",
        display_name="CodeFormer",
        size_bytes=376_951_650,
        sha256="21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f",
        download_url="https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx",
        description="Stronger on badly damaged faces, with a fidelity control.",
    ),
]

# Restorers the user can pick in the UI: id -> display name.
RESTORERS: tuple[tuple[str, str], ...] = (
    ("gfpgan_1.4", "GFPGAN v1.4 (fast, true to the person)"),
    ("codeformer", "CodeFormer (stronger, fidelity slider)"),
)


def get_face_model(model_id: str) -> FaceModelSpec:
    for m in FACE_MODELS:
        if m.id == model_id:
            return m
    raise KeyError(f"Unknown face model: {model_id}")


def face_model_status(models_dir: Path) -> dict[str, bool]:
    """filename -> True when the file is present in ``models_dir``."""
    return {m.filename: (models_dir / m.filename).is_file() for m in FACE_MODELS}


def verify_file(path: Path, sha256: str) -> bool:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == sha256


def download_face_model(spec: FaceModelSpec, models_dir: Path,
                        progress_cb: Callable[[int, int], None] | None = None) -> Path:
    """Download ``spec`` into ``models_dir`` with SHA-256 verification.

    A partial download resumes from the ``.part`` file. A checksum mismatch
    deletes the download and raises ``ValueError`` — a bad model file must
    never silently sit in the models folder.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec.filename
    if target.is_file() and verify_file(target, spec.sha256):
        log.info("Face model already present and verified: %s", spec.filename)
        return target
    if target.is_file():
        log.warning("Face model %s present but checksum mismatch; re-downloading", spec.filename)
        target.unlink()

    part = models_dir / (spec.filename + ".part")
    done = part.stat().st_size if part.is_file() else 0
    req = urllib.request.Request(spec.download_url)
    if done:
        req.add_header("Range", f"bytes={done}-")
    log.info("Downloading face model %s (%d MB)", spec.filename, spec.size_bytes // (1 << 20))
    with urllib.request.urlopen(req, timeout=120) as resp, open(part, "ab") as f:
        total = spec.size_bytes
        if progress_cb:
            progress_cb(done, total)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress_cb:
                progress_cb(done, total)
    if not verify_file(part, spec.sha256):
        part.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {spec.filename} — download removed, please retry.")
    shutil.move(str(part), str(target))
    log.info("Downloaded and verified face model: %s", spec.filename)
    return target
