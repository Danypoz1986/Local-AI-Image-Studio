"""Paginated history and confirmed deletion of local images and sidecar JSON."""
import json
from pathlib import Path
from PIL import Image, ImageOps

PAGE_SIZE = 12
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def image_path(root, name):
    root = Path(root).resolve()
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("Select an image from the history first.")
    path = root / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
        raise ValueError("The history image is no longer available. Refresh the history.")
    return path


def read_metadata(path):
    sidecar = path.with_suffix(".json")
    if sidecar.is_symlink():
        return {}
    try:
        # Metadata is small; avoid reading an unexpectedly huge file.
        if sidecar.stat().st_size > 1_000_000:
            return {}
        data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, UnicodeError):
        return {}


def get_page(root, page=1):
    root = Path(root)
    entries = []
    if root.is_dir():
        for path in root.iterdir():
            if path.suffix.lower() not in IMAGE_SUFFIXES or path.is_symlink():
                continue
            try:
                if path.is_file():
                    entries.append((path.stat().st_mtime_ns, path.name))
            except OSError:
                continue
    entries.sort(reverse=True)
    total = len(entries)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page = max(1, min(int(page), pages))
    names, gallery = [], []
    for _, name in entries[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]:
        try:
            path = image_path(root, name)
            with Image.open(path) as im:
                thumb = ImageOps.exif_transpose(im)
                thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
                thumb = thumb.convert("RGBA")
            names.append(name)
            gallery.append((thumb, name))
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    return gallery, names, page, pages, total


def describe(root, name):
    path = image_path(root, name)
    metadata = read_metadata(path)
    with Image.open(path) as image:
        size = image.size
    lines = [f"File: {path.name}", f"Resolution: {size[0]} x {size[1]}"]
    if metadata:
        for key in ("generation_mode", "model", "memory_mode", "prompt", "negative_prompt",
                    "steps", "guidance_scale", "seed", "strength", "mask_expansion",
                    "mask_blur", "background_type", "color_top", "color_bottom",
                    "processing", "resampling", "scale", "sharpness", "source_size",
                    "generation_time_seconds", "timestamp"):
            if key in metadata and metadata[key] is not None:
                lines.append(f"{key.replace('_', ' ').capitalize()}: {metadata[key]}")
    else:
        lines.append("No readable metadata. The image can still be opened.")
    return "\n".join(lines), metadata


def load_result(root, name):
    path = image_path(root, name)
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGBA")


def restore_values(metadata, models, memory_modes, generation_modes, background_types):
    """Only return fields accepted by the current UI. Missing fields are omitted."""
    result = {}
    def choice(key, allowed):
        value = metadata.get(key)
        if isinstance(value, str) and value in allowed:
            result[key] = value
    def number(key, low, high, step=None, integer=False):
        value = metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        if not low <= value <= high:
            return
        if integer and int(value) != value:
            return
        if step is not None and abs((value-low)/step-round((value-low)/step)) > 1e-6:
            return
        result[key] = int(value) if integer else value
    def string(key):
        value = metadata.get(key)
        if isinstance(value, str):
            result[key] = value
    mode = metadata.get("generation_mode")
    if mode == "Replace Background":
        result["generation_mode"] = "Inpainting"
        choice("background_type", background_types)
        import re
        for key in ("color_top", "color_bottom"):
            value = metadata.get(key)
            if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                result[key] = value
    else:
        choice("generation_mode", generation_modes)
        choice("model", models)
        choice("memory_mode", memory_modes)
        string("prompt")
        string("negative_prompt")
        number("width", 256, 1024, 64, True)
        number("height", 256, 1024, 64, True)
        number("steps", 1, 60, integer=True)
        number("guidance_scale", 0, 15, 0.5)
        number("seed", -1, 2**32-1, integer=True)
        number("strength", 0.1, 1, 0.05)
    number("mask_expansion", -30, 30, integer=True)
    number("mask_blur", 0, 30, integer=True)
    return result

def deletion_token(root, name):
    """Snapshot file identity so confirmation cannot delete a replacement file."""
    path = image_path(root, name)
    stat = path.stat()
    return {"name": path.name, "identity": [stat.st_dev, stat.st_ino,
                                            stat.st_size, stat.st_mtime_ns]}


def delete_image(root, token):
    """Delete exactly the confirmed image; never trust metadata image_path."""
    if not isinstance(token, dict):
        raise ValueError("Confirm a selected image first.")
    path = image_path(root, token.get("name"))
    if deletion_token(root, path.name) != token:
        raise ValueError("The file has changed. Refresh the history and select it again.")
    # Do not delete a sidecar shared with another image of the same stem.
    sidecar = path.with_suffix(".json")
    shared = any(p != path and p.stem.casefold() == path.stem.casefold()
                 and p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
                 for p in path.parent.iterdir())
    # If the image cannot be deleted, leave its metadata untouched.
    path.unlink()
    if shared:
        return f"Deleted {path.name}. Shared metadata retained."
    if sidecar.is_symlink():
        return f"Deleted {path.name}. Linked metadata was left untouched."
    try:
        if sidecar.is_file():
            sidecar.unlink()
    except OSError as error:
        return f"Deleted {path.name}, but the JSON could not be removed: {error}"
    return f"Deleted {path.name}."
