"""Non-generative background replacement using an existing red mask."""

import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageChops, ImageColor, ImageOps
from src.mask_refinement import expand_mask, feather_mask, validate_settings

BACKGROUND_TYPES = ("Solid Color", "Gradient", "Custom Image", "Transparent")


def composite_background(source, mask, background_type, color_top="#e6e9ef",
                         color_bottom="#8295ad", background_image=None,
                         mask_expansion=0, mask_blur=0):
    """White mask pixels select the background; black pixels preserve the subject."""
    source = source.convert("RGBA")
    mask = mask.convert("L")
    if source.size != mask.size:
        raise ValueError("The mask must match the source image.")
    if not mask.getbbox():
        raise ValueError("Select the background first using Auto Mask Background or the brush.")
    if mask.getextrema() == (255, 255):
        raise ValueError("The whole image is masked. Leave the subject unpainted.")

    mask_expansion, mask_blur = validate_settings(mask_expansion, mask_blur)
    mask = expand_mask(mask, mask_expansion)
    if not mask.getbbox():
        raise ValueError("Mask contraction removed the selected area.")
    if mask.getextrema() == (255, 255):
        raise ValueError("Mask expansion covered the whole image.")
    mask = feather_mask(mask, mask_blur)

    # Preserve the original alpha channel while removing the painted background.
    foreground = source.copy()
    foreground.putalpha(ImageChops.multiply(source.getchannel("A"), ImageChops.invert(mask)))

    if background_type == "Transparent":
        return foreground
    if background_type == "Solid Color":
        background = Image.new("RGBA", source.size, ImageColor.getrgb(color_top)[:3] + (255,))
    elif background_type == "Gradient":
        top = Image.new("RGBA", source.size, ImageColor.getrgb(color_top)[:3] + (255,))
        bottom = Image.new("RGBA", source.size, ImageColor.getrgb(color_bottom)[:3] + (255,))
        ramp = Image.linear_gradient("L").resize(source.size, Image.Resampling.BILINEAR)
        background = Image.composite(bottom, top, ramp)
    elif background_type == "Custom Image":
        if background_image is None:
            raise ValueError("Upload a background image first.")
        fitted = ImageOps.fit(
            ImageOps.exif_transpose(background_image).convert("RGBA"),
            source.size, method=Image.Resampling.LANCZOS
        )
        # Flatten transparent pixels in the replacement image onto white.
        background = Image.alpha_composite(Image.new("RGBA", source.size, "white"), fitted)
    else:
        raise ValueError("Invalid background type.")

    return Image.alpha_composite(background, foreground).convert("RGB")


def replace_and_save(source, mask, background_type, color_top, color_bottom,
                     background_image, output_dir, mask_expansion=0, mask_blur=0):
    start = time.perf_counter()
    image = composite_background(source, mask, background_type, color_top,
                                 color_bottom, background_image, mask_expansion, mask_blur)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"background_{timestamp}_{uuid4().hex[:8]}"
    image_path = output_dir / f"{filename}.png"
    metadata_path = output_dir / f"{filename}.json"
    image.save(image_path, format="PNG")
    metadata = {
        "generation_mode": "Replace Background",
        "model": "Pillow compositing",
        "gpu": "Not used",
        "memory_mode": "CPU",
        "background_type": background_type,
        "color_top": color_top if background_type in ("Solid Color", "Gradient") else None,
        "color_bottom": color_bottom if background_type == "Gradient" else None,
        "width": image.width,
        "height": image.height,
        "source_size": list(source.size),
        "mask_expansion": int(mask_expansion),
        "mask_blur": int(mask_blur),
        "generation_time_seconds": round(time.perf_counter() - start, 2),
        "timestamp": timestamp,
        "image_path": str(image_path),
    }
    try:
        metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    except Exception:
        image_path.unlink(missing_ok=True)
        raise
    return image, metadata
