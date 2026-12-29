"""Non-generative local photo adjustments, preserving original geometry and alpha."""
import json
import math
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageEnhance
from .upscale import MAX_PIXELS, MAX_EDGE

FIELDS = ("brightness", "contrast", "saturation", "sharpness", "temperature")
PREVIEW_EDGE = 1024


def validate_values(values):
    if len(values) != len(FIELDS):
        raise ValueError("Five adjustment values are required.")
    settings = {}
    for key, value in zip(FIELDS, values):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not -100 <= value <= 100:
            raise ValueError(f"{key.capitalize()} must be between -100 and 100.")
        settings[key] = value
    return settings


def valid_source(source):
    if source is None:
        raise ValueError("Generate an image or open one from History first.")
    if source.width * source.height > MAX_PIXELS or max(source.size) > MAX_EDGE:
        raise ValueError("Image too large for photo adjustments (50 MP, 16,384 px per side).")


def adjust(source, **settings):
    valid_source(source)
    controls = validate_values([settings[key] for key in FIELDS])
    # Preserve the original pixels exactly when all sliders are neutral.
    if not any(controls.values()):
        return source.copy()
    rgba = source.convert("RGBA") if "A" in source.getbands() or "transparency" in source.info else None
    alpha = rgba.getchannel("A") if rgba is not None else None
    image = source.convert("RGB")
    temp = controls["temperature"] / 100
    if temp:
        # Simple warm/cool RGB gain (not calibrated white balance).
        r, g, b = image.split()
        r = r.point([min(255, max(0, round(v * (1 + 0.18 * temp)))) for v in range(256)])
        b = b.point([min(255, max(0, round(v * (1 - 0.18 * temp)))) for v in range(256)])
        image = Image.merge("RGB", (r, g, b))
    for key, enhancer in (("brightness", ImageEnhance.Brightness),
                          ("contrast", ImageEnhance.Contrast),
                          ("saturation", ImageEnhance.Color),
                          ("sharpness", ImageEnhance.Sharpness)):
        value = controls[key]
        if value:
            image = enhancer(image).enhance(1 + value / 100)
    if alpha is not None:
        image.putalpha(alpha)
    return image


def preview(source, **settings):
    valid_source(source)
    thumbnail = source.copy()
    # RGBa resampling is handled by Pillow; keep transparency in the preview.
    if "transparency" in thumbnail.info and "A" not in thumbnail.getbands():
        thumbnail = thumbnail.convert("RGBA")
    thumbnail.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE), Image.Resampling.LANCZOS)
    return adjust(thumbnail, **settings)


def adjust_and_save(source, output_dir, **settings):
    start = time.perf_counter()
    valid_source(source)
    controls = validate_values([settings[key] for key in FIELDS])
    if not any(controls.values()):
        raise ValueError("Change at least one adjustment before applying.")
    result = adjust(source, **controls)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"photo_{timestamp}_{uuid4().hex[:8]}"
    image_path = directory / (stem + ".png")
    metadata_path = directory / (stem + ".json")
    metadata = dict(generation_mode="Photo Adjustments", model="Pillow ImageEnhance",
                    processing="CPU", adjustments=controls, source_size=list(source.size),
                    width=result.width, height=result.height, timestamp=timestamp,
                    image_path=str(image_path))
    try:
        result.save(image_path, format="PNG")
        metadata["generation_time_seconds"] = round(time.perf_counter() - start, 2)
        metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    except Exception:
        image_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise
    return result, metadata
