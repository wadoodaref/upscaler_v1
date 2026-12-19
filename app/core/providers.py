"""Hardware and execution provider detection (ONNX Runtime & Vulkan CLI)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

CPU_PROVIDER = "CPUExecutionProvider"
DML_PROVIDER = "DmlExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"


def get_available_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception as e:
        log.warning("Could not query ONNX Runtime providers: %s", e)
        return [CPU_PROVIDER]


def resolve_onnx_providers(preference: str = "auto") -> list[str]:
    """Return provider list in priority order based on user selection."""
    have = set(get_available_onnx_providers())
    chain: list[str] = []

    pref = preference.lower()
    if pref == "cpu":
        return [CPU_PROVIDER]

    if pref in ("auto", "gpu", "directml", "cuda"):
        # Prefer CUDA if present and specifically requested or available, otherwise DirectML
        if pref in ("auto", "cuda") and CUDA_PROVIDER in have:
            chain.append(CUDA_PROVIDER)
        elif pref in ("auto", "directml", "gpu") and DML_PROVIDER in have:
            chain.append(DML_PROVIDER)
        elif DML_PROVIDER in have:
            chain.append(DML_PROVIDER)

    if CPU_PROVIDER not in chain:
        chain.append(CPU_PROVIDER)
    return chain


def find_ncnn_executable(models_dir: Path) -> Path | None:
    """Check if realesrgan-ncnn-vulkan.exe exists in models/bin or on PATH."""
    candidates = [
        models_dir / "bin" / "realesrgan-ncnn-vulkan.exe",
        models_dir / "realesrgan-ncnn-vulkan.exe",
        models_dir / "realesrgan-ncnn-vulkan",
    ]
    for c in candidates:
        if c.is_file():
            return c

    which = shutil.which("realesrgan-ncnn-vulkan")
    if which:
        return Path(which)
    return None


# Internal registry id -> the model name realesrgan-ncnn-vulkan expects for
# ``-n``. The CLI ships a fixed set of converted .param/.bin pairs
# (realesrgan-x4plus, realesrgan-x4plus-anime, realesrnet-x4plus,
# realesr-animevideov3, realesr-general-x4v3); passing an internal id such
# as "realesrgan-x4plus-anime-6b" makes it fail to find any model file.
# Ids with no NCNN counterpart map to None: NCNN must not silently run a
# different network than the one the user picked.
NCNN_MODEL_NAMES: dict[str, str | None] = {
    "realesr-general-x4v3": "realesr-general-x4v3",
    "realesrgan-x4plus": "realesrgan-x4plus",
    "realesrgan-x2plus": None,               # no x2plus NCNN conversion ships
    "realesrgan-x4plus-anime-6b": "realesrgan-x4plus-anime",
    "realesrgan-x4plus-anime-4b": None,      # no 4B NCNN conversion ships
    "fast-lanczos": None,
    "fast-bicubic": None,
}


def ncnn_model_name(model_id: str) -> str | None:
    """NCNN ``-n`` name for an internal model id, or None if unsupported."""
    return NCNN_MODEL_NAMES.get(model_id)


def _ncnn_pair_ok(folder: Path, name: str) -> bool:
    """A usable NCNN model is a non-empty .param + .bin pair side by side."""
    try:
        return all(
            (folder / f"{name}{ext}").is_file()
            and (folder / f"{name}{ext}").stat().st_size > 0
            for ext in (".param", ".bin")
        )
    except OSError:
        return False


def find_ncnn_models_dir(models_dir: Path, model_name: str,
                         exe: Path | None = None) -> Path | None:
    """Folder holding the .param/.bin pair for ``model_name``, or None.

    The CLI's own layout is ``<exe folder>/models``; this app's layout puts
    the sidecar under ``models/`` (optionally ``models/bin/``), so the pair
    may live in ``models/ncnn``, ``models/models`` or ``models`` itself.
    """
    candidates = [models_dir / "ncnn", models_dir / "models", models_dir]
    if exe is not None:
        candidates += [exe.parent / "models", exe.parent]
    seen: set[Path] = set()
    for folder in candidates:
        if folder in seen:
            continue
        seen.add(folder)
        if _ncnn_pair_ok(folder, model_name):
            return folder
    return None


def ncnn_status(models_dir: Path, model_id: str | None = None) -> dict:
    """Whether NCNN can actually run, and if not, exactly why not.

    Ready means all three: the executable exists, the picked model has an
    NCNN counterpart, and that model's .param/.bin pair is on disk. The
    executable alone is NOT enough -- that was the old auto-mode hijack:
    dropping the exe next to the app sent every job to a CLI that then
    failed for want of model files. With ``model_id=None`` the status is
    ready when any mapped model's pair is present (for status displays).
    """
    exe = find_ncnn_executable(models_dir)
    status: dict = {
        "ready": False,
        "executable": str(exe) if exe else None,
        "model_name": None,
        "models_dir": None,
        "models": [],
        "reason": "",
    }
    if exe is None:
        status["reason"] = "realesrgan-ncnn-vulkan executable not found in models/"
        return status

    if model_id is not None:
        name = ncnn_model_name(model_id)
        status["model_name"] = name
        if name is None:
            status["reason"] = f"model '{model_id}' has no NCNN-Vulkan counterpart"
            return status
        folder = find_ncnn_models_dir(models_dir, name, exe)
        if folder is None:
            status["reason"] = (
                f"NCNN model files {name}.param/.bin not found "
                f"(looked in models/ncnn, models/models, models/)"
            )
            return status
        status.update(ready=True, models_dir=str(folder), models=[name],
                      reason=f"NCNN ready: {name} in {folder}")
        return status

    present: list[str] = []
    folder_found: Path | None = None
    for name in sorted({n for n in NCNN_MODEL_NAMES.values() if n}):
        folder = find_ncnn_models_dir(models_dir, name, exe)
        if folder is not None:
            present.append(name)
            folder_found = folder_found or folder
    status["models"] = present
    if not present:
        status["reason"] = (
            "NCNN executable found but no .param/.bin model pair is installed "
            "(expected under models/ncnn/)"
        )
        return status
    status.update(ready=True, models_dir=str(folder_found),
                  reason=f"NCNN ready: {', '.join(present)}")
    return status


def choose_engine(engine_type: str, *, algorithmic: bool, onnx_available: bool,
                  ncnn_ready: bool) -> str:
    """Pure engine-selection rule, kept separate so it is unit-testable.

    Returns "fast_cpu", "onnx", "ncnn" or "fallback" (algorithmic with a
    logged reason). Auto picks ONNX when its model file is present, NCNN
    only when fully ready (exe + mapped model pair), otherwise fallback --
    never NCNN merely because the executable exists.
    """
    if algorithmic or engine_type == "fast_cpu":
        return "fast_cpu"
    if engine_type == "onnx":
        return "onnx" if onnx_available else "fallback"
    if engine_type == "ncnn":
        return "ncnn" if ncnn_ready else "fallback"
    # auto (and anything unknown, already sanitized upstream)
    if onnx_available:
        return "onnx"
    if ncnn_ready:
        return "ncnn"
    return "fallback"


def get_system_summary(models_dir: Path) -> dict:
    ort_providers = get_available_onnx_providers()
    ncnn_exe = find_ncnn_executable(models_dir)

    has_dml = DML_PROVIDER in ort_providers
    has_cuda = CUDA_PROVIDER in ort_providers
    ncnn = ncnn_status(models_dir)

    recommended_engine = "onnx" if (has_dml or has_cuda) else ("ncnn" if ncnn["ready"] else "fast_cpu")

    return {
        "ort_providers": ort_providers,
        "has_directml": has_dml,
        "has_cuda": has_cuda,
        "ncnn_executable": str(ncnn_exe) if ncnn_exe else None,
        "ncnn_ready": ncnn["ready"],
        "ncnn_models": ncnn["models"],
        "ncnn_reason": ncnn["reason"],
        "recommended_engine": recommended_engine,
        "recommended_provider": DML_PROVIDER if has_dml else (CUDA_PROVIDER if has_cuda else CPU_PROVIDER),
    }
