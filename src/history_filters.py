"""Local history index, reusable by filters and generation reports."""

from dataclasses import dataclass
from pathlib import Path
from PIL import Image, ImageOps

from .history import IMAGE_SUFFIXES, PAGE_SIZE, image_path, read_metadata

ALL_MODES = "All modes"
ALL_MODELS = "All models"
UNKNOWN_MODE = "Unknown / legacy"
UNKNOWN_MODEL = "No model recorded"
SORTS = ("Newest first", "Oldest first", "File name A–Z", "File name Z–A")
DEFAULT_FILTERS = ("", ALL_MODES, ALL_MODELS, SORTS[0])


def _text(value, fallback=""):
    return value.strip() if isinstance(value, str) and value.strip() else fallback


@dataclass
class Entry:
    name: str
    modified_ns: int
    size_bytes: int
    metadata: dict

    @property
    def mode(self):
        return _text(self.metadata.get("generation_mode"), UNKNOWN_MODE)

    @property
    def model(self):
        return _text(self.metadata.get("model"),
                     _text(self.metadata.get("engine"), UNKNOWN_MODEL))

    @property
    def searchable(self):
        seed = self.metadata.get("seed")
        return " ".join((self.name, self.mode, self.model,
                         _text(self.metadata.get("prompt")),
                         _text(self.metadata.get("negative_prompt")),
                         str(seed) if isinstance(seed, (int, float, str)) else "")).casefold()


def scan_entries(root):
    """Read only local filenames, file stats and JSON; no full image decoding."""
    root = Path(root)
    entries = []
    if root.is_dir():
        for path in root.iterdir():
            if path.suffix.lower() not in IMAGE_SUFFIXES or path.is_symlink():
                continue
            try:
                path = image_path(root, path.name)
                stat = path.stat()
                entries.append(Entry(path.name, stat.st_mtime_ns, stat.st_size,
                                     read_metadata(path)))
            except (OSError, ValueError):
                continue
    return entries


def normalize_filters(query="", mode=ALL_MODES, model=ALL_MODELS, sort=SORTS[0]):
    return (_text(query)[:1000], _text(mode, ALL_MODES),
            _text(model, ALL_MODELS), sort if sort in SORTS else SORTS[0])


def filter_choices(entries, filters=DEFAULT_FILTERS):
    _, mode, model, _ = filters
    modes = {entry.mode for entry in entries}
    models = {entry.model for entry in entries}
    # Preserve a selected option even if its final image was removed.
    modes.add(mode)
    models.add(model)
    return ([ALL_MODES, *sorted(modes - {ALL_MODES}, key=str.casefold)],
            [ALL_MODELS, *sorted(models - {ALL_MODELS}, key=str.casefold)])


def filtered_entries(entries, filters=DEFAULT_FILTERS):
    query, mode, model, sort = normalize_filters(*filters)
    terms = query.casefold().split()
    matches = [
        entry for entry in entries
        if (mode == ALL_MODES or entry.mode.casefold() == mode.casefold())
        and (model == ALL_MODELS or entry.model.casefold() == model.casefold())
        and (not terms or all(term in entry.searchable for term in terms))
    ]
    if sort in SORTS[:2]:
        matches.sort(key=lambda e: (e.modified_ns, e.name.casefold(), e.name),
                     reverse=sort == SORTS[0])
    else:
        matches.sort(key=lambda e: (e.name.casefold(), e.name),
                     reverse=sort == SORTS[3])
    return matches


def get_filtered_page(root, entries, filters=DEFAULT_FILTERS, page=1):
    matches = filtered_entries(entries, filters)
    total = len(matches)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page = max(1, min(int(page), pages))
    names, gallery = [], []
    for entry in matches[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]:
        try:
            path = image_path(root, entry.name)
            with Image.open(path) as im:
                thumb = ImageOps.exif_transpose(im)
                thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
                thumb = thumb.convert("RGBA")
            names.append(entry.name)
            gallery.append((thumb, entry.name))
        except (OSError, ValueError, Image.DecompressionBombError):
            # A corrupt or concurrently removed image must not change indices.
            continue
    return gallery, names, page, pages, total
