# Chat Log — Image Upscaler Desktop v1

## Session 1 — 2026-11-14: Initial scaffold of Image Upscaler Desktop (Python / PySide6)

### User Request
Create an offline desktop app to upscale pictures using Python/PySide6 with a similar UI to face swap app v1, optimized for CPU and low/no dedicated GPU hardware. After finish, log and push.

### Decisions & Rationale
- **Framework**: Python 3.14 + PySide6 matching `face_swap_v1` architecture for fast, native Windows desktop UI without requiring a Rust compiler toolchain.
- **Hardware Acceleration for Low-Spec PCs**: Used ONNX Runtime with `DmlExecutionProvider` (DirectML over DirectX 12) to leverage integrated Intel UHD/Iris Xe or AMD Radeon GPUs with zero CUDA requirement, with automatic fallback to multi-threaded `CPUExecutionProvider`.
- **Memory Tiling**: Implemented `tiler.py` with linear ramp blending to allow high-resolution upscaling (e.g. 4x up to 4K/8K) on machines with low VRAM or RAM without running out of memory.
- **Fast CPU Mode**: Built-in Lanczos4 / Bicubic algorithmic upscaling with edge-preserving unsharp masking for instant, model-free fallback on weak CPUs.
- **Face Restoration**: Integrated `restorer.py` with GFPGAN v1.4 ONNX support to restore facial details in portraits and group photos.

### Files Created
- `app/__init__.py`
- `app/main.py`
- `app/core/__init__.py`
- `app/core/providers.py`
- `app/core/models_registry.py`
- `app/core/tiler.py`
- `app/core/upscaler.py`
- `app/core/restorer.py`
- `app/core/pipeline.py`
- `app/ui/__init__.py`
- `app/ui/theme.py`
- `app/ui/eta.py`
- `app/ui/widgets/__init__.py`
- `app/ui/widgets/compare_view.py`
- `app/ui/widgets/image_view.py`
- `app/ui/widgets/queue_view.py`
- `app/ui/main_window.py`
- `app/util/__init__.py`
- `app/util/config.py`
- `app/util/logging_setup.py`
- `.gitignore`
- `general_rules_read_first_v7.md`
- `PROJECT_PLAN.md`
- `README.md`
- `requirements.txt`
- `fetch_models.ps1`
- `run.ps1`
- `GITIGNORED_FILES_DR-WADOOD-HP15.md`

### Verification
- `.\run.ps1 -Doctor`: Correctly detected `DirectML (DirectX 12 GPU)` and `CPUExecutionProvider`.
- Pipeline CPU test: Upscaled sample image 4x in under 2 seconds.
- Model detection: `realesr-general-x4v3.onnx` and `gfpgan_1.4.onnx` verified and loaded cleanly.
- GUI smoke test: `MainWindow` instantiated without errors.

### Remote & Push
- Created GitHub repository: `https://github.com/wadoodaref/upscaler_v1`
- Pushed root commit `49b9bf4` to `origin/main`.

## Session 2 — 2026-11-14: Face restoration repaired, offline-safe UI, headless self-test

### User Request
"upscaler v1 is main project, read .md files and proceed, it should be portable offline project like face swap."

### What was found
- Face restoration could never have worked: `restorer.py` used `cv2.CascadeClassifier`, which does not exist in the installed OpenCV 5.0.0 (`AttributeError`). Session 1's verification only loaded the GFPGAN model; it never ran a detection. Found by the new `--selftest`.
- Even with a working cascade, the old code fed GFPGAN an unaligned square crop and pasted it back with hard edges.
- The model list offered three models whose files are not on disk; choosing one silently produced plain Lanczos.
- The "2x" scale choice was ignored for 4x models (output was always 4x, file named `_2x`).
- `settings.json` stores absolute paths, which break when a portable folder moves to another PC/drive.

### Changes
- `app/core/restorer.py`: rewritten. SCRFD face detector (`det_10g.onnx`, pure NumPy decode) + FFHQ-512 five-point alignment + GFPGAN + feathered paste-back limited to the face's bounding box. Detector/alignment ported from this machine's `face_swap_v2/engine` (`detector.py`, `align.py`). No Haar cascade.
- `app/main.py`: new `--selftest` (runs every installed model on auto and CPU, plus the face restorer; writes `selftest.json`, exit code 0/1).
- `app/core/pipeline.py`: result is reduced to the requested scale when the model's native factor is larger.
- `app/ui/main_window.py`: only installed models are listed; face-restore checkbox disabled with the missing file names when a model is absent; cancel is reported as "Cancelled" not "Error"; final status reports failures instead of always "completed successfully".
- `app/util/config.py`: `ROOT` is the exe's folder when frozen; saved output/input folders that no longer exist fall back to defaults.
- `app/util/logging_setup.py`: no stdout handler when the process has no stdout (windowed).
- `fetch_models.ps1`: copies `det_10g.onnx` from the local face-swap projects.
- `.gitignore`: `selftest.json`.

### Decisions
- Reused `det_10g.onnx` already on this machine (16 MB) instead of downloading a new detector: nothing fetched from the network.
- "Auto" device left as DirectML-first: measured on this PC, 640x444 -> 4x took 9.7 s on DirectML vs 10.2 s on CPU (warm), i.e. no reason to change.

### Verification
- `python -m app.main --selftest`: PASSED (realesr-general-x4v3 on DirectML and CPU, fast-lanczos, fast-bicubic, face restorer).
- Real photo (6 people, reduced to 320 px, upscaled 4x with face restoration on CPU): 6 faces detected and restored, no visible seams; 34.6 s with restoration vs 3.1 s without.

### Commit
- `ff1a04f`

## Session 3 — 2026-11-14: Portable offline build (house layout, like face swap)

### User Request
Same request as session 2: make it a portable offline project like face swap.

### Changes
- `launch.py`: frozen entry point (keeps package context; writes `startup_error.log` and shows a dialog on a startup failure).
- `upscaler.spec`: PyInstaller onedir spec; bundles ONNX Runtime DLLs, excludes the heavy packages of the shared face_swap_v1 venv and unused Qt modules.
- `build_portable.ps1`: build -> copy models (fails if a required one is missing) -> package to `E:\projects\1output\UPSCALER_V1_PORTABLE` with only `Upscaler 1.exe` at the root and everything else in `app\` -> run the packaged exe's `--selftest` and fail the build if it does not pass. Keeps `app\settings.json` and `app\output\` across rebuilds.
- `HANDOFF_CONTINUATION_PROMPT.md`: created (required by rules §6, was missing).
- `README.md`, `PROJECT_PLAN.md`: portable build, model table, phases.

### Decisions
- Same layout and launcher approach as `face_swap_v1/build_portable.ps1` (C# launcher compiled with the built-in `csc.exe`).
- PyInstaller is installed only if missing, so a rebuild needs no network.
- Only models already on disk are bundled; nothing was downloaded. The three optional Real-ESRGAN models stay hidden in the UI until their files exist.

### Verification
- `.\build_portable.ps1 -Clean`: built, 676 MB. Packaged-exe self-test passed: realesr-general-x4v3 on DirectML and CPU, both fast modes, face restorer.
- `Upscaler 1.exe` started from the portable: window "Image Upscaler v1 v1.0.0" opened, no `startup_error.log`, closed cleanly.
- Not done: a click-through upscale in the portable GUI.

### Commit
- `d568bfb`


## Session 4 — 2026-11-14: Extra ONNX models (Photo & Anime) validated, wired, and portable rebuilt

### User Request
Find verified ONNX sources for extra models, download and validate them, wire models into registry and fetch script, rebuild and self-test the portable, update docs, log, commit, and push.

### What Was Done
1. **Source Discovery & Download:**
   - Downloaded `real_esrgan_x4.onnx` (69.5 MB) from `facefusion/models-3.0.0` on Hugging Face.
   - Downloaded `RealESRGAN_x4plus_anime_6B.onnx` (17.9 MB) from `deepghs/imgutils-models` on Hugging Face.
   - Downloaded `RealESRGAN_x4plus_anime_4B32F.onnx` (5.2 MB) from `deepghs/imgutils-models` on Hugging Face.
2. **Contract & Integrity Verification:**
   - Checked SHA256 checksums matching known releases.
   - Verified inputs/outputs in ONNX Runtime (dynamic batch and spatial axes, float32, channels-first).
   - Confirmed inference output shapes `(1, 3, 256, 256)` on 64x64 test input for all models.
3. **Session Memory & Stability Fix (`app/core/upscaler.py`):**
   - Discovered that loading consecutive large models under DirectML without garbage collection caused `887A0006` (GPU device hung / TDR).
   - Added explicit `del self.onnx_session` and `gc.collect()` in `_get_onnx_session` before allocating new sessions.
   - Added automatic CPU fallback if DirectML throws any hardware error during inference.
4. **Model Registry & Fetch Script:**
   - Updated `app/core/models_registry.py` with alias support, SHA256 checksums, and verified download URLs.
   - Updated `fetch_models.ps1` with SHA256 verification and automatic clean removal on mismatch.
   - Updated `README.md` models table with exact file sizes and sources.
5. **Portable Rebuild & Self-Test:**
   - Ran `.\build_portable.ps1 -Clean`.
   - Executable `--selftest` verified all 6 models on both DirectML and CPU (12 test runs) plus face restoration; all passed.
   - Packaged into `E:\projects\1output\UPSCALER_V1_PORTABLE` (853 MB, launcher: `Upscaler 1.exe`).

### Commit
- `bfb20ae`

## Session 5 — 2026-11-14/16: Best quality + speed (fp16 Photo models, DirectML fixes)

### User Request
"proceed for best quality and improve time, create portable"

### Measured on this PC (i7-8565U 4c/8t, MX130, 8 GB)
- Photo model per 144 px tile: CPU fp32 7.8 s, DirectML fp32 7.1 s, DirectML fp16 4.5 s, CPU fp16 6.9 s. fp16 vs fp32 output: 54.3 dB PSNR (visually identical).
- CPU threads: 4 (physical cores) 7.8 s beats 8 (logical) 9.9 s.
- GFPGAN per face: CPU 3.3 s, DirectML 4.0 s -> restorer runs on CPU under "auto".
- Compact / Anime Light / Anime 6B: CPU about equal to DirectML -> "auto" unchanged.
- Dedicated 2x fp16 Photo model: 3.8 s per 272 px tile vs about 16 s for the 4x one.
- Running DirectML and CPU on different tiles at once: only +18% (they fight for CPU); not implemented.
- 640x444 -> 4x Photo, full pipeline: DirectML 147 s (first) / 104 s (next image); CPU 279 s / 273 s.

### Changes
- `models_registry.py`: Photo 4x now uses `realesrgan-x4plus-fp16.onnx` (fp32 names kept as fallbacks); new `realesrgan-x2plus` (2x, fp16). SHA-256 + URLs verified.
- `pipeline.py`: a 2x request on the 4x Photo model switches to the 2x model; output is resized to the requested scale in both directions; GFPGAN on CPU under auto.
- `upscaler.py`: DirectML sessions now set `enable_mem_pattern=False`, sequential execution and an explicit `device_id` (without these the Photo model hung the GPU, 887A0006, and silently fell back to CPU); CPU sessions use physical-core thread count; contiguous input tensors; tile pad 16 -> 10; DirectML tiles are fixed-shape.
- `tiler.py`: `fixed_shape` option. DirectML recompiles kernels for each new input shape (7-25 s each), so edge tiles are border-padded to one size and cropped after.
- `fetch_models.ps1`, `build_portable.ps1`, `README.md`: new model files.
- Removed the fp32 Photo model from the bundle (saves 33 MB net with the new fp16 pair).

### Verification
- Photo and 2x models run through the real pipeline on DirectML without falling back (see timings above).
- "Auto" device now keeps the small models (Compact, Anime 6B/Light) on CPU: in the packaged self-test they took 11-28 s on DirectML vs 0.4-4.6 s on CPU (DirectML start-up/compile cost). Photo models stay on DirectML (147 s vs 279 s for 640x444 -> 4x).
- Portable rebuilt and self-tested (all 7 models x auto/CPU + face restorer passed); see final rebuild result below.

### Commit
- `904f80f`

## Session 6 — 2026-12-06: Face restoration completed — download URLs, CodeFormer + fidelity, in-app model manager

### User Request
Continue the upscaler (confirmed 2026-12-06 13:50, after the 2026-12-05 11:42
pause for the execution-risk flag on the clone). Fix the three known gaps:
face models have no download URL anywhere, no CodeFormer at all, no in-app
model manager/download. Local branch only, no push before his review.

### What was found (re-verified by reading, then by downloading and running)
- Face restoration already existed and worked (Session 2): SCRFD det_10g +
  FFHQ-512 alignment + GFPGAN v1.4 + feathered paste-back.
- No official ONNX download exists for any of the three face models — all
  three are community re-hosts of the upstream weights (GFPGAN TencentARC,
  CodeFormer sczhou, detector InsightFace buffalo_l). So the registry pins
  exact SHA-256 hashes of files that were downloaded and run here, not just
  URLs copied from a page.

### Changes
- `app/core/face_models.py` (new): registry + downloader for the three face
  models, with SHA-256 verification, resume of partial downloads, and a
  checksum-mismatch error that deletes the bad file:
  - `det_10g.onnx` (16,923,827 B) — `5838f7fe…b5b91` — maze/faceX
  - `gfpgan_1.4.onnx` (340,299,087 B) — `accc4757…11385` — facefusion/models-3.0.0
  - `codeformer.onnx` (376,951,650 B) — `21710e7a…550f` — facefusion/models-3.0.0
- `app/core/restorer.py`: `FaceRestorer` now runs GFPGAN **or** CodeFormer
  (lazy per-engine sessions). CodeFormer feeds the ONNX `weight` scalar
  input (double) — the fidelity control. `available_restorers` /
  `missing_for(id)` report per-restorer availability.
- `app/util/config.py`: new `face_restorer_fidelity: float = 0.5` (CodeFormer
  only: 0 = generative, 1 = closest to the original face).
- `app/core/pipeline.py`: the restorer choice and fidelity are read from the
  current settings on every run, so changing them in the UI needs no restart.
- `app/ui/face_models_dialog.py` (new): "Download face models…" dialog —
  one row per model (name, size, status, Download button), downloads in a
  background thread with a progress bar, SHA-256 verified.
- `app/ui/main_window.py`: restorer combo (GFPGAN v1.4 / CodeFormer),
  fidelity slider (enabled only for CodeFormer), "Download face models…"
  button, status line now names the missing file(s) for the selected
  restorer. Checkbox label is now "Enable Face Restoration".
- `app/main.py` `--selftest`: also runs CodeFormer at fidelity 0.0 and 1.0
  when installed, and requires the two outputs to differ.
- `fetch_models.ps1`: the three face models added to the download targets
  with URLs + SHA-256 (local-copy fast path from face_swap_v1/v2 still first).
- `README.md`: face-restoration bullet now describes both restorers and the
  in-app download.

### Verification (this VM, Linux, CPU ONNX Runtime 1.32 — no Windows, no GPU)
- Model IO contracts checked directly: detector 9 outputs match the SCRFD
  decode; GFPGAN single `[1,3,512,512]` input; CodeFormer `input` +
  scalar-double `weight` input.
- Real photo test (Blake Lively whole photo, reduced to 320x212, JPEG q30,
  upscaled 4x with realesr-general-x4v3 on CPU): GFPGAN 23.8 s, CodeFormer
  37.2 s / 37.0 s; GFPGAN vs CodeFormer outputs differ (mean |diff| 2.17);
  CodeFormer w=0.5 vs w=0.9 differ (1.42); restoration ON vs OFF differ
  (2.1). Single-face crop test: GFPGAN 9.5 s/face, CodeFormer 18.2 s/face.
- Downloader: det_10g downloaded through the app's own code path (18
  progress callbacks, SHA-256 verified); already-present file is skipped;
  a tampered file is detected and re-downloaded; a wrong hash raises and
  removes the file.
- `python -m app.main --selftest`: PASSED, exit 0 (compact + fast models on
  auto/CPU, face restorer GFPGAN + CodeFormer both ok).
- UI (PySide6, offscreen): restorer combo has both entries; fidelity slider
  enabled only for CodeFormer; status "Face detector + GFPGAN v1.4 ready."
  with models present; with no models, checkbox disabled and the status
  names the missing files; dialog shows all three "Installed ✓".

### Observation (pre-existing, not changed)
- Face detection runs on the *upscaled* image. On a tight single-face crop
  the detector scored 0.852 on the 320 px original but only 0.337 after 4x
  upscaling — below the 0.5 threshold — so that face was skipped. Group /
  whole photos (the Session 2 case) are unaffected. Left as is: changing the
  detection threshold or detecting on the original is a behaviour change for
  a later decision, not part of this change.

### Commit
- Branch `upscaler-face-restore-2026-12-05`, local only — NOT pushed (user
  reviews first).

## Session 7 — 2026-12-17: Face-restore branch brought to main + detect-on-original fallback

### User Request
Update all projects on laptop dr-wadood-HP15, complete gaps, always push to main.

### State found
- Branch `upscaler-face-restore-2026-12-05` was already pushed as `9e3edee3`
  (11 files); `main` untouched at `8e8e455`, which is exactly the branch base.
- Laptop copy `E:\projects\Pic editors\upscaler_v1`: chat.md/HANDOFF still at
  Nov 16 state, but `run.ps1` + `build_portable.ps1` carry uncommitted Dec 8
  edits (relative sibling `face_swap_v2`/`face_swap_v1` .venv resolution
  instead of the hardcoded `E:\projects\face_swap_v1` path). Those edits were
  adopted into this copy verbatim, not overwritten.

### Changes
- Detect-on-original fallback (the Session 6 open observation, now decided):
  `FaceRestorer.enhance_image_faces(..., detect_fallback_image=...)` — if
  detection on the upscaled image finds nothing, it retries on the original
  and scales bbox/landmarks up. Pipeline passes the pre-upscale image.
- Laptop `run.ps1`/`build_portable.ps1` sibling-venv edits adopted.

### Verification (VM, CPU ONNX, upscale-venv)
- Detector scores re-measured: tight crop 0.852 at 320 px, below 0.5 after
  4x (0.382 at thr 0.2 probe); whole photo 0.824/0.880 original, still
  detected after 4x.
- End-to-end GFPGAN: 4x tight crop unchanged without fallback (identical
  bytes), restored with fallback (mean |diff| 3.76); whole photo restored
  (2.43). 

### Push
- Session 6 branch work + this session pushed to `main` (snapshot push;
  head recorded in the sync record / session report). Laptop copy still
  needs `git pull` there — no shell on the paired laptop, and its
  uncommitted run/build edits are now identical to main, so pull is clean
  for those two files; `settings.json`/`selftest.json`/`upscaler.log` are
  local runtime files, untouched.
- Still open: Windows portable rebuild + GUI click-through, NCNN-Vulkan
  binary, app icon, duplicate "v1" window title, `preserve_exif` unimplemented.

## Session 8 — 2026-12-17 (final scan): alpha preservation, EXIF dimensions, app icon, settings hardening

### User Request
"any more gaps to fix, test can be done?" (21:40) — final scan of the
remaining list (Windows portable, NCNN-Vulkan, icon, duplicate "v1" title,
`preserve_exif`).

### Findings first (two listed gaps were stale docs, verified by running)
- Window title is already "Image Upscaler v1.0.0" (`APP_NAME` has no "v1");
  the duplicate-"v1" line in HANDOFF was stale. Regression test added.
- `preserve_exif` was already implemented (EXIF+ICC copied, Orientation
  reset to 1). Real defects found by probing: PixelX/YDimension still
  described the small original on the upscaled file; BMP output went
  through the metadata path and silently fell back.

### Changes
- `app/core/pipeline.py`: transparent PNG/WebP no longer lose alpha
  (load keeps BGRA when alpha is real, opaque alpha dropped; process
  upscales colour and resizes alpha separately; save keeps alpha in
  PNG/WebP and flattens onto white for JPEG). EXIF PixelX/YDimension
  rewritten to the output size. Metadata path restricted to
  JPG/PNG/WebP/TIFF. Empty file now raises the same clean ValueError as a
  corrupt file (was a raw cv2 assertion). Alpha plane is EXIF-oriented to
  stay in register with the colour decode.
- App icon: `assets/app.png` + `assets/app.ico` (16–256 px, drawn
  programmatically); wired into the window (`app/main.py` +
  `config.app_icon_path()`, bundle-aware) and the PyInstaller spec
  (`icon=` + datas).
- `app/util/config.py`: settings.json values sanitized on load
  (scale/engine/device/output_format enums, quality/blend/fidelity
  clamps) so a hand-edited/corrupt file cannot crash a batch later.
- `app/ui/widgets/image_view.py`: preview handles BGRA.
- `tests/test_finalscan.py` (new, stdlib unittest): 10 tests — title,
  EXIF in JPG/PNG/WebP incl. dimensions, preserve-off, BMP no-crash,
  alpha load/process/save + JPEG flatten, opaque-alpha drop,
  corrupt/empty/truncated, grayscale 1x1 + Arabic filename, NCNN
  without binary falls back, settings sanitize + corrupt JSON, icon.

### Verification (VM)
- `python -m unittest discover -s tests`: **10/10 passed** (upscale-venv,
  cv2 4.10). `compileall` clean. PySide6 is not in the VM venv, so the
  window/icon could not be opened here — Windows check still needed.

### Still open (classified)
- Windows: portable rebuild (`build_portable.ps1`) + GUI click-through
  incl. new icon in exe/taskbar and a transparent PNG end-to-end.
- NCNN-Vulkan: binary still not fetched; needs the Windows exe + a Vulkan
  GPU to test. Code path + missing-binary fallback are tested.

## Session 9 — 2026-12-19 (NCNN fix, disk/GitHub reconciliation)

### Reconciliation first (no live session on the laptop copy; newest disk
file 2026-12-08)
- GitHub `main` at `22c3b6f3` (2026-12-17 alpha/EXIF/icon) is ahead of the
  laptop disk; disk pipeline/restorer edits of 2026-12-08 were checked
  against main: pipeline is a strict subset, but restorer had two
  disk-only interpolation improvements (INTER_AREA when shrinking,
  INTER_CUBIC when enlarging, in paste-back and face alignment) — adopted
  onto main so nothing regresses. `upscaler.spec` kept at the final-scan
  conditional-datas version.

### NCNN-Vulkan was broken three ways, all fixed
- It passed internal registry ids to `-n` (e.g.
  `realesrgan-x4plus-anime-6b`), which the CLI cannot resolve. Now
  `providers.NCNN_MODEL_NAMES` maps ids to real CLI names; Photo 2x and
  Anime Light have no NCNN counterpart and never route there.
- It never passed `-m`, so the CLI would look for model pairs in a
  `models` folder relative to the working directory. Now the folder
  holding the pair (`models/ncnn`, `models/models`, `models`, or next to
  the exe) is found, validated (non-empty `.param` + `.bin`), and passed.
- Auto mode hijacked to NCNN if the exe merely existed. Now
  `providers.choose_engine` + `ncnn_status`: auto = ONNX if its file is
  present, else NCNN only when exe + mapped pair are present, else
  algorithmic fallback with the exact reason logged. Explicit NCNN when
  unusable falls back the same way (existing tested behaviour). The
  hardware status line and `--doctor` now say "no model files" instead of
  claiming NCNN OK from the exe alone.

### Verification (VM)
- `tests/test_ncnn.py` (new, 14 tests: mapping completeness, status
  reasons, exe-alone not ready, empty pair rejected, selection rule,
  auto-with-exe-only falls back, CLI command carries mapped `-n` and
  `-m` folder via mocked Popen). Full suite **24/24 passed**,
  `compileall` clean, `--doctor` prints the NCNN status line.
- Not verified: a real NCNN binary/Vulkan run (none on disk), Windows
  portable rebuild, GUI click-through. Docs/plan updated to disk truth
  (7 ONNX models present; portable exe is 2026-11-16, behind source).
