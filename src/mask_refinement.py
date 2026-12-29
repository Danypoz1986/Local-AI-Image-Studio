"""CPU mask morphology and edge feathering for the local studio."""

from PIL import Image, ImageChops, ImageFilter


def validate_settings(expansion, blur):
    expansion, blur = int(expansion), int(blur)
    if not -30 <= expansion <= 30 or not 0 <= blur <= 30:
        raise ValueError("Mask Expansion must be -30..30 and Mask Blur 0..30.")
    return expansion, blur


def expand_mask(mask, expansion=0):
    """Positive expands the white (selected) region, negative contracts it."""
    expansion, _ = validate_settings(expansion, 0)
    mask = mask.convert("L").point(lambda p: 255 if p >= 128 else 0)
    if not expansion:
        return mask
    # scipy is already installed by rembg[cpu]. The separable square
    # filter is considerably faster than a large PIL rank filter.
    import numpy as np
    from scipy.ndimage import maximum_filter, minimum_filter

    arr = np.asarray(mask)
    operation = maximum_filter if expansion > 0 else minimum_filter
    refined = operation(arr, size=2 * abs(expansion) + 1, mode="nearest")
    return Image.fromarray(refined)


def feather_mask(hard_mask, blur=0, inward_only=False):
    """Gaussian transition; inward_only preserves pixels outside the hard mask."""
    _, blur = validate_settings(0, blur)
    hard_mask = hard_mask.convert("L")
    if not blur:
        return hard_mask.copy()
    soft = hard_mask.filter(ImageFilter.GaussianBlur(radius=blur))
    if inward_only:
        soft = ImageChops.multiply(hard_mask, soft)
    return soft
