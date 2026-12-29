"""Versioned, explicitly saved startup preferences; never stores image data."""
import json
import math
import os
import tempfile
from pathlib import Path
from threading import RLock

from . import presets

PROMPT_FIELDS = ("prompt", "negative_prompt")
TOOL_FIELDS = (
    "upscale_factor", "upscale_sharpness", "ai_model", "ai_tile",
    "ai_gpu", "export_format", "export_quality",
)
FIELDS = (*presets.FIELDS, *TOOL_FIELDS)
DEFAULTS = {
    "generation_mode": "Text-to-Image",
    "model": "Stable Diffusion XL 1.0",
    "memory_mode": "Low VRAM",
    "prompt": "",
    "negative_prompt": "blurry, low quality, distorted, watermark, text, dull colors",
    "width": 768, "height": 768, "steps": 25, "guidance_scale": 7.5,
    "seed": -1, "strength": 0.5, "mask_expansion": 0, "mask_blur": 0,
    "upscale_factor": 2, "upscale_sharpness": 0,
    "ai_model": "General / Photos", "ai_tile": 128, "ai_gpu": "0",
    "export_format": "PNG", "export_quality": 95,
}
MAX_BYTES = 1_000_000
_LOCK = RLock()


def validate(values, include_prompts, models, tool_choices):
    if not isinstance(include_prompts, bool) or not isinstance(values, dict):
        raise ValueError("Invalid startup settings.")
    if not include_prompts:
        values = {k: v for k, v in values.items() if k not in PROMPT_FIELDS}
    expected = set(FIELDS) if include_prompts else set(FIELDS) - set(PROMPT_FIELDS)
    if set(values) != expected:
        raise ValueError("Startup settings are incomplete or unsupported.")
    generation = {key: values.get(key, "") for key in presets.FIELDS}
    result = presets.validate_settings(generation, models)
    if not include_prompts:
        for key in PROMPT_FIELDS:
            result.pop(key, None)
    for key in ("upscale_factor", "ai_model", "ai_tile", "ai_gpu", "export_format"):
        value = values[key]
        if isinstance(value, bool) or value not in tool_choices[key]:
            raise ValueError(f"Unsupported startup setting: {key.replace('_', ' ')}.")
        # Use the actual UI choice, normalizing equivalent numeric values.
        result[key] = next(choice for choice in tool_choices[key] if value == choice)
    for key, low, high, step in (
        ("upscale_sharpness", 0, 100, 5), ("export_quality", 1, 100, 1)
    ):
        value = values[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not low <= value <= high
                or int(value) != value or (int(value) - low) % step):
            raise ValueError(f"Invalid startup setting: {key.replace('_', ' ')}.")
        result[key] = int(value)
    return result


def read(path, models, tool_choices):
    path = Path(path)
    with _LOCK:
        if not path.exists():
            return None
        try:
            if path.stat().st_size > MAX_BYTES:
                raise ValueError("Startup settings file is too large.")
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
                raise ValueError("Unsupported startup settings format.")
            include = data.get("include_prompts")
            if not isinstance(include, bool):
                raise ValueError("Invalid prompt preference.")
            values = validate(data.get("settings"), include, models, tool_choices)
            return values, include
        except (OSError, ValueError, UnicodeError) as error:
            raise ValueError(f"Cannot load startup settings: {error}") from error


def save(path, values, include_prompts, models, tool_choices):
    """Atomic replacement: old settings remain intact if validation/write fails."""
    validated = validate(values, include_prompts, models, tool_choices)
    data = json.dumps({"version": 1, "include_prompts": include_prompts,
                       "settings": validated}, indent=2, ensure_ascii=False, allow_nan=False)
    if len(data.encode("utf-8")) > MAX_BYTES:
        raise ValueError("Startup settings file is too large.")
    path = Path(path)
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                             delete=False) as file:
                temporary = Path(file.name)
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return validated, include_prompts
