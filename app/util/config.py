"""Configuration, paths, and persistent settings."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

APP_NAME = "Image Upscaler"
APP_VERSION = "1.0.0"


def _resolve_root() -> Path:
    """Folder that holds models/, output/ and settings.json.

    Frozen (portable) build: the folder of the exe, so the whole app travels
    as one folder and never touches anything outside it. Source run: repo root.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


ROOT = _resolve_root()


def app_icon_path() -> Path:
    """assets/app.png, from the PyInstaller bundle when frozen, else the repo."""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle) / "assets" / "app.png"
    return ROOT / "assets" / "app.png"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
SETTINGS_FILE = ROOT / "settings.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def is_image(path: Path | str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


@dataclass
class Settings:
    engine: str = "auto"                    # "auto", "onnx", "ncnn", "fast_cpu"
    model: str = "realesr-general-x4v3"      # default fast compact model
    device: str = "auto"                    # "auto", "directml", "cuda", "cpu"
    scale: int = 4                          # 2, 3, 4
    tile_size: int = 256                    # 0=no tile, 128, 200, 256, 400
    face_restoration: bool = False
    face_restorer: str = "gfpgan_1.4"       # "gfpgan_1.4" or "codeformer"
    face_restorer_blend: float = 0.8
    face_restorer_fidelity: float = 0.5     # CodeFormer only: 0 = generative, 1 = closest to the original face
    output_dir: str = str(OUTPUT_DIR)
    output_format: str = "png"              # "png", "jpg", "webp"
    jpg_quality: int = 95
    preserve_exif: bool = True
    divider_pos: float = 0.5
    last_input_dir: str = str(ROOT)

    @classmethod
    def load(cls) -> Settings:
        if not SETTINGS_FILE.is_file():
            return cls()
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            s = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
            s._sanitize()
            # A portable folder gets copied between PCs and drives, so the
            # absolute paths saved on the last machine may not exist here.
            if not Path(s.output_dir).parent.is_dir():
                s.output_dir = str(OUTPUT_DIR)
            if not Path(s.last_input_dir).is_dir():
                s.last_input_dir = str(ROOT)
            return s
        except Exception as e:
            log.warning("Could not load settings from %s (%s); using defaults", SETTINGS_FILE, e)
            return cls()

    def _sanitize(self) -> None:
        """Clamp hand-edited / corrupt settings.json values back to sane ranges.

        A bad value here (scale=99, jpg_quality="high") otherwise surfaces
        much later as a giant allocation or a crash mid-batch.
        """
        d = Settings()
        if self.engine not in ("auto", "onnx", "ncnn", "fast_cpu"):
            self.engine = d.engine
        if self.device not in ("auto", "directml", "cuda", "cpu"):
            self.device = d.device
        if self.scale not in (2, 3, 4):
            self.scale = d.scale
        if not isinstance(self.tile_size, int) or self.tile_size < 0:
            self.tile_size = d.tile_size
        if self.face_restorer not in ("gfpgan_1.4", "codeformer"):
            self.face_restorer = d.face_restorer
        for name in ("face_restorer_blend", "face_restorer_fidelity", "divider_pos"):
            v = getattr(self, name)
            setattr(self, name, min(1.0, max(0.0, float(v))) if isinstance(v, (int, float)) else getattr(d, name))
        if not isinstance(self.jpg_quality, int):
            self.jpg_quality = d.jpg_quality
        self.jpg_quality = min(100, max(1, self.jpg_quality))
        if self.output_format not in ("png", "jpg", "webp"):
            self.output_format = d.output_format
        for name in ("face_restoration", "preserve_exif"):
            setattr(self, name, bool(getattr(self, name)))
        if not isinstance(self.model, str) or not self.model:
            self.model = d.model

    def save(self) -> None:
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, indent=2)
        except Exception as e:
            log.warning("Failed saving settings to %s: %s", SETTINGS_FILE, e)
