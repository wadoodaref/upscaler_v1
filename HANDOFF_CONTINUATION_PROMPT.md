# Handoff - Image Upscaler Desktop v1

Authoritative current state. Updated 2026-12-19 (session 9, NCNN fix). Read
`general_rules_read_first_v7.md` first, then the tail of `chat.md`.

## State
- Python 3.14 + PySide6 desktop app, offline. Works from source (`.\run.ps1`)
  and as a portable build (`.\build_portable.ps1`).
- Portable deliverable on DR-WADOOD-HP15:
  `E:\projects\1output\UPSCALER_V1_PORTABLE` - `Upscaler 1.exe` at the
  root, everything else in `app\`. Its exe dates to 2026-11-16, so it is
  BEHIND the laptop source (2026-12-08 edits) and further behind `main`
  (2026-12-17/19): rebuild it before judging current behaviour.
- There is no local `.venv`; `run.ps1` and `build_portable.ps1` fall back to
  `E:\projects\face_swap_v1\.venv` (this machine only). PyInstaller 6.22.3 is
  installed there.
- Session 6 face-restore work + session 7 (2026-12-17) are on `main`:
  detect-on-original fallback when upscaled detection finds no face, and the
  laptop's relative sibling-venv edits to run.ps1/build_portable.ps1.
  Laptop copy `E:\projects\Pic editors\upscaler_v1` needs `git pull`.

## What works (verified)
- Models: Compact 4x, Photo 4x fp16, Photo 2x fp16, Anime 6B, Anime Light, Fast Lanczos/Bicubic. Packaged `--selftest` passes all on "auto" and CPU, plus the face restorer.
- "Auto" device: Photo models on DirectML (640x444 -> 4x: 147 s first / 104 s next image, vs 279 s / 273 s on CPU); small models and GFPGAN on CPU (DirectML start-up/compile costs 10-25 s and they run as fast on CPU).
- Photo models are fp16 (54 dB PSNR vs fp32, 1.8x faster). A 2x request on the 4x Photo model switches to the dedicated 2x model.
- DirectML rules learned the hard way: `enable_mem_pattern=False`, sequential execution, explicit `device_id` (without them the Photo model hung the GPU, 887A0006, and fell back to CPU silently); every new input shape recompiles kernels (7-25 s), so DirectML tiles are padded to one fixed size (`fixed_shape` in `tiler.py`).
- CPU sessions use the physical-core count (4 beats 8 logical threads).
- Face restoration: SCRFD `det_10g.onnx` -> FFHQ-512 alignment -> `gfpgan_1.4.onnx` -> feathered paste-back (about 3.3 s/face on CPU).
- Face models are downloadable from inside the app ("Download face models…")
  or `.\fetch_models.ps1`, SHA-256 verified (registry in
  `app/core/face_models.py`). Second restorer: **CodeFormer** with a fidelity
  slider (0 = generative, 1 = closest to the original face); ~18 s/face on
  CPU vs ~9.5 s for GFPGAN. No official ONNX download exists for these three
  models — all are community re-hosts, hence the pinned hashes.

## Not done / not verified
- NCNN-Vulkan engine: code fixed 2026-12-19 (session 9) - registry ids are
  mapped to real CLI model names (`realesrgan-x4plus-anime-6b` ->
  `realesrgan-x4plus-anime`; Photo 2x and Anime Light have no NCNN
  counterpart and never route there), the CLI gets `-m <folder with the
  .param/.bin pair>`, and auto mode picks NCNN only when the exe AND the
  picked model's pair are present (before, the exe alone hijacked auto
  into a CLI that then failed). Still no binary or NCNN model pairs on
  disk: to enable, exe in `models\` (or `models\bin\`), pairs in
  `models\ncnn\`. Untested against a real binary/Vulkan GPU.
- No click-through GUI test of a full upscale in the portable (the pipeline is
  covered by `--selftest`, the window only by a start/close check).
- (Resolved 2026-12-17 final scan, session 8: app icon added and wired into
  window + spec; title was already "Image Upscaler v1.0.0" and
  `preserve_exif` already worked — both doc lines were stale. That session
  also fixed EXIF pixel dimensions, alpha preservation, empty-file error,
  settings sanitization; 10/10 unittest in tests/test_finalscan.py.
  Remaining: Windows portable rebuild + GUI click-through incl. icon and a
  transparent PNG; NCNN binary fetch + Vulkan test on Windows.)
- Session 9 (2026-12-19): NCNN fix above + 14 new unit tests
  (`tests/test_ncnn.py`, 24/24 with finalscan) + the laptop disk's
  2026-12-08 restorer interpolation edits adopted onto main (they were
  disk-only). Disk copy written back file-by-file; its git HEAD still
  needs `git pull` to match main.

## Rules of thumb for this project
- After every app change: `.\build_portable.ps1` (user tests in the portable).
- Portable always carries its models; root holds only the launcher exe.
- OpenCV here is 5.0.0: no `CascadeClassifier`, do not reintroduce Haar code.
