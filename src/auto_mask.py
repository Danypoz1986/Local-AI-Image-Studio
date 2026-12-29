"""Automatic portrait masking, using a local CPU-only rembg session."""

import os
from pathlib import Path
from threading import Lock
from PIL import Image, ImageChops

_SESSION = None
_SESSION_LOCK = Lock()


def get_background(editor):
    if not editor or editor.get("background") is None:
        raise ValueError("Upload an image in the mask editor first.")
    return editor["background"].convert("RGBA")


def read_mask(editor, background):
    mask = Image.new("L", background.size, 0)
    for layer in editor.get("layers") or []:
        if layer is None:
            continue
        if layer.size != background.size or "A" not in layer.getbands():
            raise ValueError("Invalid mask layer. Reload the image and paint again.")
        mask = ImageChops.lighter(mask, layer.getchannel("A"))
    return mask.point(lambda p: 255 if p >= 128 else 0)


def person_mask(background):
    global _SESSION
    os.environ.setdefault(
        "U2NET_HOME",
        str(Path(__file__).resolve().parents[1] / ".cache" / "rembg")
    )
    try:
        from rembg import new_session, remove
    except ImportError as error:
        raise RuntimeError('Install rembg with: python -m pip install "rembg[cpu]"') from error

    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = new_session("u2net_human_seg", providers=["CPUExecutionProvider"])
        # Composite transparency on white rather than interpreting hidden RGB.
        rgb = Image.new("RGB", background.size, "white")
        rgb.paste(background, mask=background.getchannel("A"))
        predicted = remove(rgb, session=_SESSION, only_mask=True)

    mask = predicted.convert("L").resize(background.size, Image.Resampling.BILINEAR)
    # Fully transparent source pixels cannot be part of the person.
    mask = ImageChops.multiply(mask, background.getchannel("A"))
    mask = mask.point(lambda p: 255 if p >= 128 else 0)
    if not mask.getbbox():
        raise ValueError("No person detected. Try a different image or paint manually.")
    if mask.getextrema() == (255, 255):
        raise ValueError("The whole image was selected. Try painting the mask manually.")
    return mask


def build_editor(background, mask):
    layer = Image.new("RGBA", background.size, (255, 64, 64, 0))
    layer.putalpha(mask)
    return {
        "background": background.copy(),
        "layers": [layer],
        "composite": Image.alpha_composite(background, layer),
    }


def apply_action(background, current_mask, action):
    if action == "person":
        mask = person_mask(background)
    elif action == "background":
        mask = ImageChops.invert(person_mask(background))
    elif action == "invert":
        mask = ImageChops.invert(current_mask)
    elif action == "clear":
        mask = Image.new("L", background.size, 0)
    else:
        raise ValueError("Unknown mask action.")
    return build_editor(background, mask)
