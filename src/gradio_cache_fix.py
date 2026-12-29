"""Local workaround for duplicate Gradio 6.34.0 uploads on Windows."""

import errno
import hashlib
import os
import threading
import time
from pathlib import Path

_MOVE_LOCK = threading.Lock()
_RETRYABLE = {32, 33, 80, 183}


def _same_contents(source, destination):
    if source.stat().st_size != destination.stat().st_size:
        return False
    with source.open("rb") as left, destination.open("rb") as right:
        return (
            hashlib.file_digest(left, "sha256").digest()
            == hashlib.file_digest(right, "sha256").digest()
        )


def _move_one(file, dest, original_move):
    source, destination = Path(file), Path(dest)
    if os.path.normcase(os.path.abspath(source)) == os.path.normcase(
        os.path.abspath(destination)
    ):
        return

    for attempt in range(10):
        try:
            if destination.is_file():
                if not _same_contents(source, destination):
                    # Never overwrite a different file under a cache key.
                    raise RuntimeError(
                        f"Gradio cache collision: different contents at {destination}"
                    )

                # The destination already contains the complete upload.
                # A locked temporary source can safely be left for later cleanup.
                try:
                    source.unlink(missing_ok=True)
                except OSError as error:
                    if getattr(error, "winerror", None) not in (32, 33):
                        raise
                return

            try:
                # On Windows, rename is atomic on the same volume and
                # does not overwrite an existing destination.
                os.rename(source, destination)
            except OSError as error:
                if error.errno != errno.EXDEV and getattr(error, "winerror", None) != 17:
                    raise
                # Preserve Gradio's normal behavior for cross-volume moves.
                original_move([file], [dest])
            return

        except OSError as error:
            if getattr(error, "winerror", None) not in _RETRYABLE or attempt == 9:
                raise
            time.sleep(min(0.1 * (attempt + 1), 0.5))


def install():
    if os.name != "nt":
        return False

    import gradio
    from gradio import route_utils, routes

    if gradio.__version__ != "6.34.0":
        print("[Gradio cache] Workaround not applied: different Gradio version.")
        return False

    original = route_utils.move_uploaded_files_to_cache
    if getattr(original, "_local_cache_fix", False):
        return True

    def safe_move_uploaded_files_to_cache(files, destinations):
        for file, dest in zip(files, destinations, strict=False):
            with _MOVE_LOCK:
                _move_one(file, dest, original)

    safe_move_uploaded_files_to_cache._local_cache_fix = True
    route_utils.move_uploaded_files_to_cache = safe_move_uploaded_files_to_cache

    # Some Gradio releases import the callback directly into routes.
    if getattr(routes, "move_uploaded_files_to_cache", None) is original:
        routes.move_uploaded_files_to_cache = safe_move_uploaded_files_to_cache

    print("[Gradio cache] Windows upload workaround enabled.")
    return True
