"""Final-scan regression tests (2026-12-17). Stdlib unittest, no pytest.

Run:  python -m unittest discover -s tests -v
Needs the app deps (cv2, numpy, Pillow); no models / GPU / display required
(the algorithmic engine is used throughout).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from app.core.pipeline import UpscalePipeline
from app.util import config
from app.util.config import APP_NAME, APP_VERSION, Settings, app_icon_path


def make_pipe(tmp, **kw):
    kw.setdefault("engine", "fast_cpu")
    kw.setdefault("scale", 2)
    return UpscalePipeline(Settings(**kw), Path(tmp))


class UpscalerFinalScan(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def _exif_source(self):
        im = Image.new("RGB", (40, 30), (200, 100, 50))
        ex = Image.Exif()
        ex[0x010F] = "TestCam"      # Make
        ex[0x0112] = 6              # Orientation: rotate 90 CW
        ex[0xA002] = 40             # PixelXDimension (stale after upscale)
        ex[0xA003] = 30             # PixelYDimension
        src = self.tmp / "src.jpg"
        im.save(src, exif=ex)
        return src

    def test_window_title_has_no_duplicate_v1(self):
        self.assertEqual(f"{APP_NAME} v{APP_VERSION}", "Image Upscaler v1.0.0")

    def test_preserve_exif_all_formats_and_dimensions(self):
        src = self._exif_source()
        pipe = make_pipe(self.tmp, preserve_exif=True)
        out = np.zeros((120, 160, 3), np.uint8)
        for ext in ("jpg", "png", "webp"):
            p = self.tmp / f"out.{ext}"
            pipe.save_image(out, p, source_path=src)
            with Image.open(p) as o:
                e = o.getexif()
                self.assertEqual(e.get(0x010F), "TestCam", ext)
                self.assertEqual(e.get(0x0112), 1, ext)          # upright already
                self.assertEqual((e.get(0xA002), e.get(0xA003)), (160, 120), ext)

    def test_preserve_exif_off_and_bmp_do_not_crash(self):
        src = self._exif_source()
        out = np.zeros((10, 10, 3), np.uint8)
        p = self.tmp / "off.jpg"
        make_pipe(self.tmp, preserve_exif=False).save_image(out, p, source_path=src)
        with Image.open(p) as o:
            self.assertIsNone(o.getexif().get(0x010F))
        bmp = self.tmp / "out.bmp"   # BMP cannot carry EXIF: plain save, no crash
        make_pipe(self.tmp, preserve_exif=True).save_image(out, bmp, source_path=src)
        self.assertTrue(bmp.is_file() and bmp.stat().st_size > 0)

    def test_alpha_survives_load_process_save(self):
        rgba = np.zeros((20, 20, 4), np.uint8)
        rgba[:, :10] = (255, 0, 0, 255)
        rgba[:, 10:] = (0, 0, 255, 0)
        src = self.tmp / "alpha.png"
        Image.fromarray(rgba, "RGBA").save(src)
        pipe = make_pipe(self.tmp)
        loaded = pipe.load_image(src)
        self.assertEqual(loaded.shape, (20, 20, 4))
        result = pipe.process_image(loaded)
        self.assertEqual(result.shape, (40, 40, 4))
        self.assertEqual(int(result[20, 5, 3]), 255)    # opaque side stays opaque
        self.assertEqual(int(result[20, 35, 3]), 0)     # transparent side stays clear
        png = self.tmp / "alpha_out.png"
        pipe.save_image(result, png, source_path=src)
        with Image.open(png) as o:
            self.assertEqual(o.mode, "RGBA")
            self.assertEqual(o.getpixel((35, 20))[3], 0)
        jpg = self.tmp / "alpha_out.jpg"                # flattened onto white
        pipe.save_image(result, jpg, source_path=src)
        with Image.open(jpg) as o:
            r, g, b = o.convert("RGB").getpixel((35, 20))
            self.assertGreater(min(r, g, b), 200)

    def test_opaque_alpha_is_dropped(self):
        rgba = np.zeros((8, 8, 4), np.uint8)
        rgba[:] = (10, 20, 30, 255)
        src = self.tmp / "opaque.png"
        Image.fromarray(rgba, "RGBA").save(src)
        self.assertEqual(make_pipe(self.tmp).load_image(src).shape, (8, 8, 3))

    def test_corrupt_empty_and_truncated_raise_valueerror(self):
        pipe = make_pipe(self.tmp)
        for name, data in (("bad.jpg", b"not an image"), ("empty.png", b""),
                           ("trunc.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF\x00")):
            p = self.tmp / name
            p.write_bytes(data)
            with self.assertRaises(ValueError, msg=name):
                pipe.load_image(p)

    def test_grayscale_1x1_and_unicode_name(self):
        pipe = make_pipe(self.tmp)
        gray = self.tmp / "صورة رمادية.png"
        Image.new("L", (1, 1), 128).save(gray)
        img = pipe.load_image(gray)
        self.assertEqual(img.shape, (1, 1, 3))
        self.assertEqual(pipe.process_image(img).shape, (2, 2, 3))

    def test_ncnn_without_binary_falls_back(self):
        pipe = make_pipe(self.tmp, engine="ncnn")   # no binary in tmp models dir
        img = np.full((16, 16, 3), 90, np.uint8)
        self.assertEqual(pipe.process_image(img).shape, (32, 32, 3))

    def test_settings_sanitize_and_corrupt_json(self):
        f = self.tmp / "settings.json"
        old = config.SETTINGS_FILE
        config.SETTINGS_FILE = f
        try:
            f.write_text(json.dumps({"scale": 99, "jpg_quality": "high",
                                     "output_format": "exe", "engine": "warp",
                                     "face_restorer_blend": 7.5, "tile_size": -3}),
                         encoding="utf-8")
            s = Settings.load()
            self.assertEqual(s.scale, 4)
            self.assertEqual(s.jpg_quality, 95)
            self.assertEqual(s.output_format, "png")
            self.assertEqual(s.engine, "auto")
            self.assertEqual(s.face_restorer_blend, 1.0)
            self.assertEqual(s.tile_size, 256)
            f.write_text("{not json", encoding="utf-8")
            self.assertEqual(Settings.load().scale, 4)   # defaults, no crash
        finally:
            config.SETTINGS_FILE = old

    def test_icon_assets_exist(self):
        self.assertTrue(app_icon_path().is_file())
        ico = Path(__file__).resolve().parent.parent / "assets" / "app.ico"
        self.assertTrue(ico.is_file() and ico.stat().st_size > 1000)
        with Image.open(ico) as im:
            self.assertIn((256, 256), im.info.get("sizes", set()))


if __name__ == "__main__":
    unittest.main()
