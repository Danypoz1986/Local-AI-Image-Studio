"""Local CPU upscaling, preserving aspect ratio and alpha."""
import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageFilter

SCALE_FACTORS = (1.5, 2, 3, 4)
MAX_PIXELS = 50_000_000
MAX_EDGE = 16_384


def requested_size(source, scale):
    """Calculate dimensions without allocating pixels or applying output limits."""
    if source is None:
        raise ValueError("Generate an image or open one from History first.")
    if isinstance(scale, bool) or scale not in SCALE_FACTORS:
        raise ValueError("Choose a supported upscale factor.")
    return max(1, round(source.width * scale)), max(1, round(source.height * scale))


def target_size(source, scale, sharpness):
    width, height = requested_size(source, scale)
    if isinstance(sharpness, bool) or not isinstance(sharpness, (int, float)) or not 0 <= sharpness <= 100:
        raise ValueError("Sharpness must be between 0 and 100.")
    if width * height > MAX_PIXELS or max(width, height) > MAX_EDGE:
        raise ValueError(f"{width} x {height} is too large for this CPU upscaler. "
                         "Choose a lower factor (limit: 50 megapixels, 16384 pixels per side).")
    return width, height


def preview_size(source, scale):
    """Describe the next output, using the same rounding and limits as execution."""
    try:
        width, height = requested_size(source, scale)
    except ValueError as error:
        return str(error), False
    pixels = width * height
    message = (
        f"**Current:** {source.width:,} × {source.height:,} px  ·  "
        f"**Output:** {width:,} × {height:,} px ({pixels / 1_000_000:.2f} MP)"
    )
    try:
        target_size(source, scale, 0)
    except ValueError:
        return (message + "\n\n**Output exceeds the limit.** Choose a lower scale factor "
                "(50 MP, 16,384 px per side).", False)
    return message, True


def upscale_image(source, scale=2, sharpness=0):
    size = target_size(source, scale, sharpness)
    # Keep alpha if it is meaningful, otherwise use RGB to reduce memory use.
    rgba = None
    if "A" in source.getbands() or "transparency" in source.info:
        rgba = source if source.mode == "RGBA" else source.convert("RGBA")
    preserve_alpha = rgba is not None and rgba.getchannel("A").getextrema()[0] < 255
    base = rgba if preserve_alpha else (source if source.mode == "RGB" else source.convert("RGB"))
    result = base.resize(size, Image.Resampling.LANCZOS)
    if sharpness:
        alpha = result.getchannel("A") if preserve_alpha else None
        rgb = result.convert("RGB") if preserve_alpha else result
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.5, percent=int(sharpness), threshold=3))
        if alpha is not None:
            rgb.putalpha(alpha)
        result = rgb
    return result


def upscale_and_save(source, scale, sharpness, output_dir):
    start = time.perf_counter()
    image = upscale_image(source, scale, sharpness)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"upscale_{timestamp}_{uuid4().hex[:8]}"
    image_path = output_dir / f"{stem}.png"
    metadata_path = output_dir / f"{stem}.json"
    metadata = {
        "generation_mode": "Upscaling",
        "model": "Pillow Lanczos",
        "processing": "CPU",
        "resampling": "Lanczos",
        "scale": scale,
        "sharpness": sharpness,
        "source_size": list(source.size),
        "width": image.width,
        "height": image.height,
        "timestamp": timestamp,
        "image_path": str(image_path),
    }
    try:
        image.save(image_path, format="PNG")
        metadata["generation_time_seconds"] = round(time.perf_counter() - start, 2)
        metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    except Exception:
        image_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise
    return image, metadata
