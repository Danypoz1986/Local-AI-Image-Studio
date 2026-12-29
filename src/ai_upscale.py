"""Optional local Real-ESRGAN NCNN/Vulkan backend (native 4x models)."""
import json
import os
import re
import subprocess
import tempfile
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from uuid import uuid4

from PIL import Image
from .upscale import target_size, preview_size

MODELS = {
    "General / Photos": "realesrgan-x4plus",
    "Anime / Illustrations": "realesrgan-x4plus-anime",
}
TILES = (64, 128, 256)
GPUS = ("Auto", "0", "1", "2", "3")
SCALE = 4
ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_SECONDS = 1200


def engine_home():
    configured = os.environ.get("REAL_ESRGAN_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    candidates = [ROOT / "tools" / "Real-ESRGAN"]
    # Also support a separate AI cache on the project's Windows drive.
    if os.name == "nt":
        candidates.append(Path(ROOT.anchor) / "AI-Cache" / "Real-ESRGAN")
    return next((p for p in candidates if executable(p).is_file()), candidates[0])


def executable(home):
    return home / ("realesrgan-ncnn-vulkan.exe" if os.name == "nt" else "realesrgan-ncnn-vulkan")


def preview(source):
    message, allowed = preview_size(source, SCALE)
    if not executable(engine_home()).is_file():
        return message + "\n\n**Real-ESRGAN not found.** Set REAL_ESRGAN_HOME or install it in tools/Real-ESRGAN.", False
    if source is not None and not allowed:
        message = message.replace("Choose a lower scale factor", "Use a smaller source image")
    return message, allowed


def validate(source, model, tile, gpu):
    try:
        dimensions = target_size(source, SCALE, 0)
    except ValueError as error:
        raise ValueError(str(error).replace("CPU upscaler", "AI upscaler").replace("Choose a lower factor", "Use a smaller source image")) from error
    if model not in MODELS:
        raise ValueError("Choose a supported Real-ESRGAN model.")
    if isinstance(tile, bool) or tile not in TILES:
        raise ValueError("Choose a supported tile size.")
    if gpu not in GPUS:
        raise ValueError("Choose a supported GPU index.")
    home = engine_home()
    exe = executable(home)
    if not exe.is_file():
        raise ValueError("Real-ESRGAN executable not found. Set REAL_ESRGAN_HOME and restart.")
    model_id = MODELS[model]
    if not all((home / "models" / (model_id + ext)).is_file() for ext in (".param", ".bin")):
        raise ValueError(f"Model files missing: {model_id}. Restore the complete official portable package.")
    return dimensions, home, model_id


def parse_percent(line):
    match = re.fullmatch(r"\s*(\d{1,3}(?:[.,]\d+)?)%\s*", line)
    if not match:
        return None
    return max(0, min(99, int(float(match.group(1).replace(",", ".")))))


def run_engine(command, home, progress=None):
    """Read NCNN progress, including decimal commas; bound memory and runtime."""
    options = dict(cwd=str(home), stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    process = subprocess.Popen(command, **options)
    lines = Queue()
    tail = deque(maxlen=12)

    def read_output():
        try:
            for line in process.stdout:
                lines.put(line.strip())
        finally:
            lines.put(None)

    reader = Thread(target=read_output, daemon=True)
    reader.start()
    deadline = time.monotonic() + TIMEOUT_SECONDS
    try:
        while True:
            if time.monotonic() >= deadline:
                raise RuntimeError("AI upscaling timed out. Try a smaller image or tile size.")
            try:
                line = lines.get(timeout=0.25)
            except Empty:
                continue
            if line is None:
                break
            percent = parse_percent(line)
            if percent is not None:
                if progress:
                    progress(percent)
            elif line:
                tail.append(line)
        code = process.wait(timeout=max(0.1, deadline - time.monotonic()))
        if code != 0:
            raise RuntimeError(f"Real-ESRGAN failed (exit {code}). " + " | ".join(tail))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        reader.join(timeout=2)
        process.stdout.close()


def upscale_and_save_ai(source, model, tile, gpu, output_dir, progress=None):
    start = time.perf_counter()
    dimensions, home, model_id = validate(source, model, tile, gpu)
    with tempfile.TemporaryDirectory(prefix="local-ai-esrgan-") as directory:
        input_path = Path(directory) / "input.png"
        output_path = Path(directory) / "output.png"
        rgba = source.convert("RGBA") if "A" in source.getbands() or "transparency" in source.info else None
        alpha = rgba.getchannel("A") if rgba is not None else None
        if alpha is not None and alpha.getextrema()[0] == 255:
            alpha = None
        source.convert("RGB").save(input_path, format="PNG")
        command = [str(executable(home)), "-i", str(input_path), "-o", str(output_path),
                   "-m", str(home / "models"), "-n", model_id, "-s", str(SCALE),
                   "-t", str(tile), "-j", "1:1:1", "-f", "png"]
        if gpu != "Auto":
            command.extend(["-g", gpu])
        run_engine(command, home, progress)
        if not output_path.is_file():
            raise RuntimeError("Real-ESRGAN did not produce an image.")
        with Image.open(output_path) as output:
            if output.size != dimensions:
                raise RuntimeError(f"Unexpected output size: {output.size}; expected {dimensions}.")
            result = output.convert("RGB")
        if alpha is not None:
            result.putalpha(alpha.resize(dimensions, Image.Resampling.LANCZOS))
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"ai_upscale_{timestamp}_{uuid4().hex[:8]}"
    image_path = directory / (stem + ".png")
    metadata_path = directory / (stem + ".json")
    metadata = dict(generation_mode="Upscaling", model=model_id, processing="GPU (Vulkan)",
                    engine="Real-ESRGAN", ai_model=model, tile_size=tile, gpu_index=gpu,
                    scale=SCALE, source_size=list(source.size), width=result.width,
                    height=result.height, timestamp=timestamp, image_path=str(image_path))
    try:
        result.save(image_path, format="PNG")
        metadata["generation_time_seconds"] = round(time.perf_counter() - start, 2)
        metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    except Exception:
        image_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise
    return result, metadata
