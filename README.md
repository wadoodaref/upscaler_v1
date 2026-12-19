# Image Upscaler Desktop v1

A modern, offline **desktop application to upscale images and restore portrait faces** on Windows (Python and PySide6), with the same dark interface style as Face Swap v1.

## Features

- **Multi-engine, offline:**
  - ONNX Runtime with DirectML or CPU - hardware acceleration on any DirectX 12 GPU (NVIDIA, AMD, Intel), CPU otherwise.
  - Optional NCNN-Vulkan command-line sidecar for Vulkan GPUs. To enable it, put `realesrgan-ncnn-vulkan.exe` in `models/` (or `models/bin/`) and the model's `.param`/`.bin` pair in `models/ncnn/`; auto mode uses NCNN only when both are present, and only for models with an NCNN counterpart (Compact v3, Photo 4x, Anime 6B).
  - A fast algorithmic engine (Lanczos4 and bicubic interpolation with edge-preserving sharpening) that needs no model download and runs in under a second on weak CPUs.
- **Tiling with seam blending** (200, 256 or 400 px) to avoid out-of-memory errors on small GPUs or low RAM.
- **Face restoration** for portraits: SCRFD face detection + a choice of
  restorer — **GFPGAN v1.4** (fast, true to the person) or **CodeFormer**
  (stronger on badly damaged faces, with a fidelity slider: higher keeps
  the face closer to the original). The three face models are downloaded
  from inside the app ("Download face models…") or with
  `.\fetch_models.ps1`; each download is SHA-256 verified.
- Nothing is uploaded; all processing is local.

## Layout

| Path | Purpose |
|---|---|
| `app/main.py`, `app/ui/` | PySide6 application and interface. |
| `app/core/` | Engines, tiling pipeline and face restoration. |
| `app/util/` | Helpers. |
| `fetch_models.ps1` | Downloads the model files (not stored in git). |
| `build_portable.ps1`, `upscaler.spec` | Portable PyInstaller build. |

## Run

```powershell
.\run.ps1               # from source
.\fetch_models.ps1      # optional neural models
.\build_portable.ps1    # portable folder with the launcher at its root
```

Developed on Python 3.14 with PySide6. State: `HANDOFF_CONTINUATION_PROMPT.md`; the earlier README is `README2.md`.
