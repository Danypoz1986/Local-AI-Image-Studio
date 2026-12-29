"""Small offline regression tests; never download weights or use a real GPU."""
import csv
import importlib.util
import json
import os
import sys
from types import SimpleNamespace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageChops, features
from src import (ai_upscale, auto_mask, generation_report, history, history_filters,
                 image_export, mask_refinement, photo_adjustments, presets,
                 replace_background, startup_settings, upscale)
import prepare_model


class CPURegression(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = Image.new("RGBA", (16, 12), (80, 120, 200, 190))
        self.addCleanup(self.image.close)
        self.models = ("Stable Diffusion XL 1.0",)
        self.choices = {
            "upscale_factor": upscale.SCALE_FACTORS, "ai_model": tuple(ai_upscale.MODELS),
            "ai_tile": ai_upscale.TILES, "ai_gpu": ai_upscale.GPUS,
            "export_format": tuple(image_export.FORMATS),
        }
        self.now = datetime(2026, 12, 28, 12)
        self.defaults = dict(startup_settings.DEFAULTS)

    def put(self, filename, metadata=None):
        path = self.root / filename
        self.image.save(path)
        if metadata is not None:
            path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        return path

    def test_upscale_geometry_alpha_and_metadata(self):
        result, meta = upscale.upscale_and_save(self.image, 2, 20, self.root)
        self.assertEqual(result.size, (32, 24))
        self.assertEqual(result.getchannel("A").getextrema(), (190, 190))
        self.assertTrue(Path(meta["image_path"]).is_file())
        self.assertEqual(json.loads(Path(meta["image_path"]).with_suffix(".json").read_text())["scale"], 2)

    def test_upscale_rejects_bad_factor_and_limits(self):
        with self.assertRaises(ValueError):
            upscale.target_size(self.image, 5, 0)
        class Large:
            width, height = 4000, 4000
        self.assertFalse(upscale.preview_size(Large(), 4)[1])

    def test_photo_neutral_and_monochrome(self):
        neutral = dict.fromkeys(photo_adjustments.FIELDS, 0)
        self.assertEqual(photo_adjustments.adjust(self.image, **neutral).tobytes(), self.image.tobytes())
        neutral["saturation"] = -100
        out = photo_adjustments.adjust(self.image, **neutral)
        r, g, b, a = out.getpixel((1, 1))
        self.assertEqual(r, g)
        self.assertEqual(g, b)
        self.assertEqual(a, 190)
        self.assertEqual(self.image.getpixel((1, 1)), (80, 120, 200, 190))

    def test_export_formats(self):
        for fmt in image_export.FORMATS:
            if fmt == "WebP" and not features.check("webp"):
                continue
            path, metadata = image_export.export_image(self.image, fmt, 85, self.root)
            with Image.open(path) as output:
                self.assertEqual(output.size, self.image.size)
                self.assertEqual("A" in output.getbands(), fmt != "JPEG")
            self.assertGreater(metadata["size_bytes"], 0)

    def test_mask_feather_inward(self):
        mask = Image.new("L", self.image.size, 0)
        mask.paste(255, (5, 4, 10, 8))
        blurred = mask_refinement.feather_mask(mask, 2, inward_only=True)
        self.assertEqual(blurred.getpixel((4, 4)), 0)
        self.assertGreater(blurred.getpixel((7, 6)), 0)
        expanded = mask_refinement.expand_mask(mask, 1)
        self.assertEqual(expanded.getpixel((4, 4)), 255)

    def test_mask_editor_roundtrip(self):
        mask = Image.new("L", self.image.size, 0)
        mask.paste(255, (0, 0, 3, 5))
        editor = auto_mask.build_editor(self.image, mask)
        self.assertEqual(auto_mask.read_mask(editor, self.image).tobytes(), mask.tobytes())

    def test_replace_background_preserves_unmasked_alpha(self):
        mask = Image.new("L", self.image.size, 0)
        mask.paste(255, (0, 0, 3, 12))
        result = replace_background.composite_background(self.image, mask, "Transparent")
        self.assertEqual(result.getpixel((0, 0))[3], 0)
        self.assertEqual(result.getpixel((10, 5)), self.image.getpixel((10, 5)))

    def test_history_selection_and_confirmed_delete(self):
        path = self.put("image_20261228_000000_a.png", {"prompt": "tree"})
        token = history.deletion_token(self.root, path.name)
        with self.assertRaises(ValueError):
            history.image_path(self.root, "../outside.png")
        history.delete_image(self.root, token)
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix(".json").exists())

    def test_history_filter_search_sort(self):
        self.put("older.png", {"prompt": "tree", "generation_mode": "Text-to-Image"})
        self.put("newer.png", {"prompt": "lake", "generation_mode": "Image-to-Image"})
        entries = history_filters.scan_entries(self.root)
        selected = history_filters.filtered_entries(entries, ("tree", "All modes", "All models", "Newest first"))
        self.assertEqual([x.name for x in selected], ["older.png"])

    def test_preset_duplicate_and_atomic_update(self):
        path = self.root / "presets.json"
        values = {k: self.defaults[k] for k in presets.FIELDS}
        presets.create(path, "Portrait", values, self.models)
        with self.assertRaises(ValueError):
            presets.create(path, "portrait", values, self.models)
        self.assertEqual(presets.get(path, "Portrait", self.models), values)
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            presets.update(path, "Portrait", {**values, "width": 17}, self.models)
        self.assertEqual(path.read_bytes(), before)

    def test_startup_prompt_privacy(self):
        path = self.root / "settings.json"
        values = {**self.defaults, "prompt": "private"}
        startup_settings.save(path, values, False, self.models, self.choices)
        result, include = startup_settings.read(path, self.models, self.choices)
        self.assertFalse(include)
        self.assertNotIn("prompt", result)
        self.assertNotIn("private", path.read_text())

    def test_report_filters_missing_values_and_vram_warning(self):
        self.put("image_20261228_000001_a.png", {"model": "Test GPU Model", "gpu": "Test GPU",
                 "generation_time_seconds": 4.5, "peak_allocated_vram_gb": 12.06,
                 "generation_mode": "Text-to-Image", "timestamp": "20261228_000001"})
        self.put("image_20261227_000001_b.png")
        result = generation_report.build_report(self.root, now=self.now, gpu_capacities={"test gpu": 6})
        self.assertEqual(result["summary"]["images"], 2)
        self.assertEqual(result["summary"]["timed_images"], 1)
        self.assertEqual(result["summary"]["peak_allocated_vram_gb"], 12.06)
        self.assertEqual(result["summary"]["vram_above_current_capacity"], 1)
        self.assertIn("12.06 GiB", generation_report.render_html(result))
        self.assertIn("report-warning", generation_report.render_html(result))
        today = generation_report.build_report(self.root, period="Today", now=self.now)
        self.assertEqual(today["summary"]["images"], 1)

    def test_report_export_and_csv_formula_protection(self):
        self.put("image_20261228_010001_a.png", {"model": "=example", "generation_time_seconds": 2})
        report = generation_report.build_report(self.root, now=self.now)
        for fmt in generation_report.FORMATS:
            path = generation_report.export_report(report, fmt, self.root / "reports")
            self.assertGreater(path.stat().st_size, 0)
            if fmt == "PDF":
                self.assertTrue(path.read_bytes().startswith(b"%PDF-"))
            if fmt == "CSV":
                with path.open(encoding="utf-8-sig", newline="") as f:
                    self.assertEqual(next(csv.DictReader(f))["model"], "'=example")
            if fmt == "JSON":
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["summary"]["images"], 1)

    def test_real_esrgan_portable_path_and_validation(self):
        engine = self.root / "custom engine"
        (engine / "models").mkdir(parents=True)
        ai_upscale.executable(engine).touch()
        for ext in (".param", ".bin"):
            (engine / "models" / ("realesrgan-x4plus" + ext)).touch()
        with patch.dict(os.environ, {"REAL_ESRGAN_HOME": str(engine)}):
            self.assertEqual(ai_upscale.engine_home(), engine)
            dims, home, model = ai_upscale.validate(self.image, "General / Photos", 128, "0")
            self.assertEqual((dims, home, model), ((64, 48), engine, "realesrgan-x4plus"))
            with self.assertRaises(ValueError):
                ai_upscale.validate(self.image, "Anime / Illustrations", 128, "0")
        self.assertEqual(ai_upscale.parse_percent("95,83%"), 95)
        self.assertIsNone(ai_upscale.parse_percent("GPU info"))

    def test_download_options_are_explicit_and_match_offline_models(self):
        self.assertTrue(prepare_model.download_options("sdxl")["use_safetensors"])
        self.assertEqual(prepare_model.download_options("sdxl")["variant"], "fp16")
        self.assertIsNone(prepare_model.download_options("sd35")["text_encoder_3"])
        self.assertFalse(prepare_model.download_options("sd35")["local_files_only"])
        self.assertFalse(prepare_model.download_options("sd15")["trust_remote_code"])

    def test_prepare_model_calls_only_selected_downloader(self):
        sd15 = SimpleNamespace(download=Mock())
        sdxl = SimpleNamespace(download=Mock(return_value="cached-test"))
        sd35 = SimpleNamespace(download=Mock())
        module = SimpleNamespace(StableDiffusionPipeline=sd15, StableDiffusionXLPipeline=sdxl,
                                 StableDiffusion3Pipeline=sd35)
        with patch.dict(sys.modules, {"diffusers": module}):
            self.assertEqual(prepare_model.prepare("sdxl"), "cached-test")
        sdxl.download.assert_called_once_with(prepare_model.MODELS["sdxl"][1],
                                             **prepare_model.download_options("sdxl"))
        sd15.download.assert_not_called()
        sd35.download.assert_not_called()


    def test_large_models_download_complete_pipeline(self):
        for key in ("sd35large", "sd35turbo"):
            with self.subTest(model=key):
                options = prepare_model.download_options(key)
                self.assertNotIn("text_encoder_3", options)
                self.assertNotIn("tokenizer_3", options)
                self.assertNotIn("variant", options)
                self.assertFalse(options["local_files_only"])
                self.assertTrue(options["use_safetensors"])
                self.assertFalse(options["trust_remote_code"])
                sd3 = SimpleNamespace(download=Mock(return_value="cached-test"))
                other = SimpleNamespace(download=Mock())
                module = SimpleNamespace(StableDiffusionPipeline=other,
                                         StableDiffusionXLPipeline=other,
                                         StableDiffusion3Pipeline=sd3)
                with patch.dict(sys.modules, {"diffusers": module}):
                    self.assertEqual(prepare_model.prepare(key), "cached-test")
                sd3.download.assert_called_once_with(prepare_model.MODELS[key][1], **options)
                other.download.assert_not_called()

    def test_large_models_offline_configuration_and_hardware_guard(self):
        # Load the generator with isolated fake torch/diffusers modules.
        # This checks the selected pipeline and kwargs without loading weights.
        names = ("StableDiffusionPipeline", "StableDiffusionXLPipeline",
                 "StableDiffusion3Pipeline", "StableDiffusionImg2ImgPipeline",
                 "StableDiffusionXLImg2ImgPipeline", "StableDiffusion3Img2ImgPipeline",
                 "StableDiffusionInpaintPipeline", "StableDiffusionXLInpaintPipeline",
                 "StableDiffusion3InpaintPipeline")
        pipelines = {name: Mock(name=name) for name in names}
        fake_torch = SimpleNamespace(float16="fp16", bfloat16="bf16", cuda=Mock())
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.get_device_capability.return_value = (6, 1)
        fake_torch.cuda.is_bf16_supported.return_value = False
        path = Path(__file__).resolve().parents[1] / "src" / "generator.py"
        spec = importlib.util.spec_from_file_location("_generator_test", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": fake_torch,
                                      "diffusers": SimpleNamespace(**pipelines)}):
            spec.loader.exec_module(module)
            generator = module.ImageGenerator()
            for key, settings in (("sd35large", (28, 3.5)), ("sd35turbo", (4, 0.0))):
                name, repo = prepare_model.MODELS[key]
                self.assertEqual(module.MODELS[name]["id"], repo)
                self.assertEqual(module.MODELS[name]["recommended_settings"], settings)
                with self.assertRaisesRegex(ValueError, "native BF16"):
                    generator.generate(name, "Low VRAM", "test")
                self.assertFalse(generator.active)
            for pipeline in pipelines.values():
                pipeline.from_pretrained.assert_not_called()

            fake_torch.cuda.get_device_capability.return_value = (8, 6)
            fake_torch.cuda.is_bf16_supported.return_value = True
            for key in ("sd35large", "sd35turbo", "sd35"):
                name, repo = prepare_model.MODELS[key]
                for mode, cls in (
                    (module.TEXT_TO_IMAGE, pipelines["StableDiffusion3Pipeline"]),
                    (module.IMAGE_TO_IMAGE, pipelines["StableDiffusion3Img2ImgPipeline"]),
                    (module.INPAINTING, pipelines["StableDiffusion3InpaintPipeline"]),
                ):
                    with self.subTest(model=key, mode=mode):
                        cls.reset_mock()
                        generator.load_model(name, "Low VRAM", mode)
                        expected = {"dtype": "fp16" if key == "sd35" else "bf16",
                                    "use_safetensors": True, "local_files_only": True}
                        if key == "sd35":
                            expected.update(text_encoder_3=None, tokenizer_3=None)
                        cls.from_pretrained.assert_called_once_with(repo, **expected)
                        cls.from_pretrained.return_value.enable_model_cpu_offload.assert_called_once()
            generator.unload_model()
