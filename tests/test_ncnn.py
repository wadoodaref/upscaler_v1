"""NCNN-Vulkan mapping / selection tests (2026-12-19).

Run:  python -m unittest discover -s tests -v
The mapping/selection logic lives in app.core.providers (stdlib only);
the engine tests need cv2/numpy like test_finalscan.py. No NCNN binary,
models or GPU required: a fake executable + fake .param/.bin pairs stand
in for a real install, and the CLI invocation is captured by mocking
subprocess.Popen.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.core import providers
from app.core.models_registry import MODELS, get_model
from app.core.upscaler import UpscalerEngine


def make_models(tmp: Path, *, exe=False, pairs=()) -> Path:
    models = tmp / "models"
    models.mkdir(parents=True, exist_ok=True)
    if exe:
        (models / "realesrgan-ncnn-vulkan").write_bytes(b"fake-exe")
    for name in pairs:
        folder = models / "ncnn"
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.param").write_bytes(b"param")
        (folder / f"{name}.bin").write_bytes(b"bin")
    return models


class NcnnMapping(unittest.TestCase):
    def test_every_registry_id_is_mapped(self):
        for spec in MODELS:
            self.assertIn(spec.id, providers.NCNN_MODEL_NAMES, spec.id)

    def test_mapped_names_are_real_cli_names(self):
        self.assertEqual(providers.ncnn_model_name("realesr-general-x4v3"),
                         "realesr-general-x4v3")
        self.assertEqual(providers.ncnn_model_name("realesrgan-x4plus"),
                         "realesrgan-x4plus")
        # The old bug: the internal id was passed to -n verbatim.
        self.assertEqual(providers.ncnn_model_name("realesrgan-x4plus-anime-6b"),
                         "realesrgan-x4plus-anime")

    def test_models_without_ncnn_counterpart(self):
        for model_id in ("realesrgan-x2plus", "realesrgan-x4plus-anime-4b",
                         "fast-lanczos", "fast-bicubic", "no-such-model"):
            self.assertIsNone(providers.ncnn_model_name(model_id), model_id)


class NcnnStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_no_executable(self):
        st = providers.ncnn_status(make_models(self.tmp), "realesrgan-x4plus")
        self.assertFalse(st["ready"])
        self.assertIn("not found", st["reason"])

    def test_executable_alone_is_not_ready(self):
        # The auto-hijack case: exe dropped in, no model pair anywhere.
        models = make_models(self.tmp, exe=True)
        st = providers.ncnn_status(models, "realesrgan-x4plus")
        self.assertFalse(st["ready"])
        self.assertIn("realesrgan-x4plus.param/.bin not found", st["reason"])
        summary = providers.get_system_summary(models)
        self.assertFalse(summary["ncnn_ready"])
        self.assertNotEqual(summary["recommended_engine"], "ncnn")

    def test_empty_pair_file_is_not_ready(self):
        models = make_models(self.tmp, exe=True, pairs=["realesrgan-x4plus"])
        (models / "ncnn" / "realesrgan-x4plus.bin").write_bytes(b"")
        self.assertFalse(providers.ncnn_status(models, "realesrgan-x4plus")["ready"])

    def test_complete_install_is_ready(self):
        models = make_models(self.tmp, exe=True, pairs=["realesrgan-x4plus-anime"])
        st = providers.ncnn_status(models, "realesrgan-x4plus-anime-6b")
        self.assertTrue(st["ready"], st["reason"])
        self.assertEqual(st["model_name"], "realesrgan-x4plus-anime")
        self.assertEqual(Path(st["models_dir"]), models / "ncnn")

    def test_unmapped_model_never_ready(self):
        models = make_models(self.tmp, exe=True,
                             pairs=["realesrgan-x4plus", "realesr-general-x4v3"])
        st = providers.ncnn_status(models, "realesrgan-x2plus")
        self.assertFalse(st["ready"])
        self.assertIn("no NCNN-Vulkan counterpart", st["reason"])

    def test_status_without_model_lists_present_pairs(self):
        models = make_models(self.tmp, exe=True, pairs=["realesrgan-x4plus"])
        st = providers.ncnn_status(models)
        self.assertTrue(st["ready"])
        self.assertEqual(st["models"], ["realesrgan-x4plus"])


class ChooseEngine(unittest.TestCase):
    def test_auto_prefers_onnx_then_ready_ncnn_then_fallback(self):
        c = providers.choose_engine
        self.assertEqual(c("auto", algorithmic=False, onnx_available=True, ncnn_ready=True), "onnx")
        self.assertEqual(c("auto", algorithmic=False, onnx_available=False, ncnn_ready=True), "ncnn")
        self.assertEqual(c("auto", algorithmic=False, onnx_available=False, ncnn_ready=False), "fallback")

    def test_explicit_choices(self):
        c = providers.choose_engine
        self.assertEqual(c("ncnn", algorithmic=False, onnx_available=True, ncnn_ready=False), "fallback")
        self.assertEqual(c("ncnn", algorithmic=False, onnx_available=False, ncnn_ready=True), "ncnn")
        self.assertEqual(c("onnx", algorithmic=False, onnx_available=False, ncnn_ready=True), "fallback")
        self.assertEqual(c("fast_cpu", algorithmic=False, onnx_available=True, ncnn_ready=True), "fast_cpu")
        self.assertEqual(c("auto", algorithmic=True, onnx_available=True, ncnn_ready=True), "fast_cpu")


class EngineBehaviour(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.img = np.full((16, 16, 3), 90, np.uint8)

    def test_auto_with_exe_only_falls_back_instead_of_hijack(self):
        # Fake exe is not runnable: if auto still hijacked to NCNN this
        # would raise instead of returning the algorithmic result.
        engine = UpscalerEngine(make_models(self.tmp, exe=True))
        out = engine.upscale(self.img, "realesrgan-x4plus", engine_type="auto")
        self.assertEqual(out.shape, (64, 64, 3))

    def test_explicit_ncnn_unmapped_model_falls_back(self):
        engine = UpscalerEngine(make_models(self.tmp, exe=True, pairs=["realesrgan-x4plus"]))
        out = engine.upscale(self.img, "realesrgan-x2plus", engine_type="ncnn")
        self.assertEqual(out.shape, (32, 32, 3))

    def test_cli_command_uses_mapped_name_and_models_folder(self):
        models = make_models(self.tmp, exe=True, pairs=["realesrgan-x4plus-anime"])
        engine = UpscalerEngine(models)
        captured = {}

        class FakeProc:
            returncode = 0
            stdout = None

            def __init__(self, cmd, **kw):
                captured["cmd"] = cmd
                import cv2
                out_path = cmd[cmd.index("-o") + 1]
                cv2.imwrite(out_path, np.full((64, 64, 3), 7, np.uint8))
                import io
                self.stdout = io.StringIO("")

            def poll(self):
                return 0

            def wait(self):
                return 0

        with mock.patch("app.core.upscaler.subprocess.Popen", FakeProc):
            out = engine.upscale_ncnn_cli(self.img, get_model("realesrgan-x4plus-anime-6b"))
        self.assertEqual(out.shape, (64, 64, 3))
        cmd = captured["cmd"]
        self.assertEqual(cmd[cmd.index("-n") + 1], "realesrgan-x4plus-anime")
        self.assertEqual(Path(cmd[cmd.index("-m") + 1]), models / "ncnn")
        self.assertEqual(cmd[cmd.index("-s") + 1], "4")


if __name__ == "__main__":
    unittest.main()
