"""Versioned JSON store for local generation presets (no image data)."""
import json
import math
import os
import tempfile
from pathlib import Path
from threading import RLock

FIELDS = (
    "generation_mode", "model", "memory_mode", "prompt", "negative_prompt",
    "width", "height", "steps", "guidance_scale", "seed", "strength",
    "mask_expansion", "mask_blur",
)
MEMORY_MODES = ("Full GPU", "Low VRAM", "Minimum VRAM")
GENERATION_MODES = ("Text-to-Image", "Image-to-Image", "Inpainting")
_LOCK = RLock()
MAX_FILE_BYTES = 16_000_000


def normalize_name(name):
    if not isinstance(name, str):
        raise ValueError("Enter a preset name.")
    name = name.strip()
    if not name or len(name) > 64 or any(ord(char) < 32 or ord(char) == 127 for char in name):
        raise ValueError("Use a preset name of 1–64 characters without control characters.")
    return name


def validate_settings(settings, models):
    if not isinstance(settings, dict) or set(settings) != set(FIELDS):
        raise ValueError("Preset settings are incomplete or unsupported.")
    result = {}
    for key, choices in (("generation_mode", GENERATION_MODES), ("model", models), ("memory_mode", MEMORY_MODES)):
        value = settings[key]
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f"Unsupported preset setting: {key.replace('_', ' ')}.")
        result[key] = value
    for key in ("prompt", "negative_prompt"):
        value = settings[key]
        if value is None:
            value = ""
        if not isinstance(value, str) or len(value) > 50_000:
            raise ValueError(f"Invalid {key.replace('_', ' ')}.")
        result[key] = value
    for key, low, high, step, integer in (
        ("width", 256, 1024, 64, True), ("height", 256, 1024, 64, True),
        ("steps", 1, 60, 1, True), ("guidance_scale", 0, 15, 0.5, False),
        ("seed", -1, 2**32-1, 1, True), ("strength", 0.1, 1, 0.05, False),
        ("mask_expansion", -30, 30, 1, True), ("mask_blur", 0, 30, 1, True),
    ):
        value = settings[key]
        if key == "seed" and value is None:
            value = -1
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid {key.replace('_', ' ')}.")
        increments = (value-low)/step
        if abs(increments-round(increments)) > 1e-6:
            raise ValueError(f"Invalid step for {key.replace('_', ' ')}.")
        result[key] = int(value) if integer else round(float(value), 6)
    return result


def _read(path):
    path = Path(path)
    if not path.exists():
        return {}
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("Preset file is too large.")
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(obj, dict) or obj.get("version") != 1 or not isinstance(obj.get("presets"), dict):
            raise ValueError("Unsupported preset file format.")
        records = obj["presets"]
        seen = set()
        for name, values in records.items():
            if normalize_name(name) != name or name.casefold() in seen or not isinstance(values, dict):
                raise ValueError("Invalid preset record.")
            seen.add(name.casefold())
        return records
    except (OSError, ValueError, UnicodeError) as error:
        raise ValueError(f"Cannot read presets. Existing file was not changed: {error}") from error


def _write(path, records):
    path = Path(path)
    data = json.dumps({"version": 1, "presets": records}, indent=2, ensure_ascii=False, allow_nan=False)
    if len(data.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("Preset file is too large.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def names(path):
    with _LOCK:
        return sorted(_read(path), key=str.casefold)


def create(path, name, settings, models):
    name = normalize_name(name)
    validated = validate_settings(settings, models)
    with _LOCK:
        records = _read(path)
        if any(existing.casefold() == name.casefold() for existing in records):
            raise ValueError("A preset with that name already exists. Choose another name.")
        records[name] = validated
        _write(path, records)
    return name


def update(path, name, settings, models):
    """Replace only the selected preset; never create a new one implicitly."""
    validated = validate_settings(settings, models)
    with _LOCK:
        records = _read(path)
        if not isinstance(name, str) or name not in records:
            raise ValueError("Select an existing preset before updating.")
        records[name] = validated
        _write(path, records)
    return name


def get(path, name, models):
    with _LOCK:
        records = _read(path)
        if not isinstance(name, str) or name not in records:
            raise ValueError("Select an existing preset first.")
        return validate_settings(records[name], models)


def deletion_token(path, name):
    with _LOCK:
        records = _read(path)
        if not isinstance(name, str) or name not in records:
            raise ValueError("Select an existing preset first.")
        # Snapshot protects against a changed selection or recreated profile.
        return {"name": name, "settings": records[name]}


def delete(path, name, token):
    if not isinstance(token, dict) or token.get("name") != name:
        raise ValueError("Select and confirm the preset to delete.")
    with _LOCK:
        records = _read(path)
        if name not in records or records[name] != token.get("settings"):
            raise ValueError("Preset changed or is no longer available. Refresh and retry.")
        del records[name]
        _write(path, records)
