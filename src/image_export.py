"""Export the current result without changing it or its history entry."""
import math
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image, features
from .upscale import MAX_PIXELS, MAX_EDGE

FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WebP": ".webp"}


def validate_source(source):
    if source is None:
        raise ValueError("Generate an image or open one from History first.")
    if source.width * source.height > MAX_PIXELS or max(source.size) > MAX_EDGE:
        raise ValueError("Image too large to export (50 MP, 16,384 px per side).")


def validate(source, image_format, quality):
    validate_source(source)
    if image_format not in FORMATS:
        raise ValueError("Choose PNG, JPEG or WebP.")
    if isinstance(quality, bool) or not isinstance(quality, (int, float)) or not math.isfinite(quality) or not 1 <= quality <= 100:
        raise ValueError("Quality must be between 1 and 100.")
    if image_format == "WebP":
        if not features.check("webp"):
            raise ValueError("WebP support is not available in this Pillow installation.")
        if max(source.size) > 16383:
            raise ValueError("WebP supports at most 16,383 pixels per side. Choose PNG or JPEG.")
    return int(quality)


def export_image(source, image_format, quality, output_dir):
    quality = validate(source, image_format, quality)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"export_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}{FORMATS[image_format]}"
    path = directory / name
    # Keep meaningful transparency for PNG/WebP; JPEG needs an opaque background.
    rgba = source.convert("RGBA") if "A" in source.getbands() or "transparency" in source.info else None
    transparent = rgba is not None and rgba.getchannel("A").getextrema()[0] < 255
    if transparent and image_format == "JPEG":
        image = Image.alpha_composite(Image.new("RGBA", source.size, "white"), rgba).convert("RGB")
    else:
        image = rgba if transparent else source.convert("RGB")
    options = {
        "PNG": {"compress_level": 6},
        "JPEG": {"quality": quality, "optimize": True},
        "WebP": {"quality": quality, "method": 4},
    }[image_format]
    try:
        # Create a unique file exclusively. Never overwrite another export.
        with path.open("xb") as file:
            try:
                image.save(file, format=image_format.upper(), **options)
            except Exception:
                file.close()
                path.unlink(missing_ok=True)
                raise
        size_bytes = path.stat().st_size
    except OSError as error:
        raise OSError(f"Could not export image: {error}") from error
    metadata = dict(format=image_format, width=source.width, height=source.height,
                    quality=None if image_format == "PNG" else quality,
                    size_bytes=size_bytes, transparency=transparent and image_format != "JPEG",
                    white_background=transparent and image_format == "JPEG")
    return path, metadata
