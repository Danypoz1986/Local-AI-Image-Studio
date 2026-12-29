import gradio as gr
from src.gradio_cache_fix import install
install()
from src.auto_mask import get_background, read_mask, apply_action
from src.replace_background import BACKGROUND_TYPES, replace_and_save
from src.mask_refinement import expand_mask, feather_mask, validate_settings
from src.history import describe, load_result, restore_values, deletion_token, delete_image
from src import history_filters, startup_settings, generation_report
from src.upscale import SCALE_FACTORS, target_size, upscale_and_save, preview_size
from src import ai_upscale, photo_adjustments, image_export, presets
import base64
import random
import time
from threading import Lock
from html import escape

from src.generator import ImageGenerator, MODELS, TEXT_TO_IMAGE, IMAGE_TO_IMAGE, INPAINTING
from PIL import Image, ImageChops, ImageOps, ImageDraw
from pathlib import Path


generator = ImageGenerator()
LOCKED_CONTROL_COUNT = 80
LOCAL_PROGRESS_LOCK = Lock()
LOCAL_PROGRESS = None
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
EXPORT_DIR = OUTPUT_DIR.parent / "exports"
REPORT_DIR = OUTPUT_DIR.parent / "reports"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FAVICON_PATH = ASSETS_DIR / "favicon.ico"


def studio_mark_html():
    """Embed the local brand asset without exposing an assets directory over HTTP."""
    try:
        encoded = base64.b64encode((ASSETS_DIR / "studio-mark.png").read_bytes()).decode("ascii")
    except OSError:
        return ""
    return f'<img class="studio-mark" src="data:image/png;base64,{encoded}" alt="" aria-hidden="true" width="56" height="56">'
PRESET_PATH = OUTPUT_DIR.parent / "presets" / "generation_presets.json"
STARTUP_PATH = OUTPUT_DIR.parent / "settings" / "startup_settings.json"
STARTUP_CHOICES = {
    "upscale_factor": SCALE_FACTORS,
    "ai_model": tuple(ai_upscale.MODELS),
    "ai_tile": ai_upscale.TILES,
    "ai_gpu": ai_upscale.GPUS,
    "export_format": tuple(image_export.FORMATS),
}


def set_local_progress(message=None, finished=False, percent=None):
    global LOCAL_PROGRESS
    with LOCAL_PROGRESS_LOCK:
        LOCAL_PROGRESS = None if message is None else (
            message, finished, time.monotonic(), percent
        )


def get_local_progress():
    with LOCAL_PROGRESS_LOCK:
        if LOCAL_PROGRESS is None:
            return None
        message, finished, changed, percent = LOCAL_PROGRESS
        if finished and time.monotonic() - changed >= 3:
            return None
        return (100 if finished and not message.endswith("failed") else (percent or 0),
                message, not finished and percent is None, True)



def editor_to_mask(editor_value):
    """Read brush alpha, not the flattened composite or background."""
    if not editor_value or editor_value.get("background") is None:
        raise ValueError("Please upload an image in the mask editor.")

    background = editor_value["background"].convert("RGB")
    mask = Image.new("L", background.size, 0)
    for layer in editor_value.get("layers") or []:
        if layer is None:
            continue
        if layer.size != background.size or "A" not in layer.getbands():
            raise ValueError("Invalid mask layer. Reload the image and paint again.")
        mask = ImageChops.lighter(mask, layer.getchannel("A"))
    mask = mask.point(lambda value: 255 if value >= 128 else 0)
    if not mask.getbbox():
        raise ValueError("Paint the area you want to regenerate before generating.")
    return background, mask


def generate_image(
    model_name,
    memory_mode,
    prompt,
    negative_prompt,
    width,
    height,
    steps,
    guidance_scale,
    seed,
    generation_mode,
    source_image,
    strength,
    mask_image=None,
    mask_expansion=0,
    mask_blur=0
):

    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    if generation_mode == IMAGE_TO_IMAGE and source_image is None:
        raise gr.Error("Please upload a source image.")

    if seed is None or seed < 0:
        seed = random.randint(0, 2**32 - 1)

    try:
        image, metadata = generator.generate(
            model_name=model_name,
            memory_mode=memory_mode,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            generation_mode=generation_mode,
            source_image=source_image,
            strength=strength,
            mask_image=mask_image,
            mask_expansion=mask_expansion,
            mask_blur=mask_blur
        )
    
    except InterruptedError:
        return None, "Generation stopped. Model unloaded.", -1

    except Exception as error:
        raise gr.Error(str(error)) from error

    info = (
        f"Mode: {metadata['generation_mode']}\n"
        f"Model: {metadata['model']}\n"
        f"GPU: {metadata['gpu']}\n"
        f"Memory mode: {metadata['memory_mode']}\n"
        f"Resolution: {metadata['width']} x {metadata['height']}\n"
        f"Steps: {steps}\n"
        f"Guidance scale: {guidance_scale}\n"
        f"Seed: {seed}\n"
        f"Generation time: "
        f"{metadata['generation_time_seconds']:.2f} seconds\n"
        f"Peak allocated VRAM: "
        f"{metadata['peak_allocated_vram_gb']:.2f} GB\n"
        f"Saved to: {metadata['image_path']}"
    )

    if generation_mode in (IMAGE_TO_IMAGE, INPAINTING):
        info += (
            f"\nStrength: {metadata['strength']:.2f}"
            f"\nDenoising timesteps: {metadata['effective_steps']}"
            f"\nSource: {metadata['source_size'][0]} x {metadata['source_size'][1]}"
        )

    if generation_mode == INPAINTING:
        info += f"\nMasked area: {metadata['masked_percent']:.2f}%"
        info += f"\nMask expansion: {metadata['mask_expansion']} px"
        info += f"\nMask blur: {metadata['mask_blur']} px"
        info += "\nArea outside refined mask: preserved"

    return image, info, seed


def recommended_model_settings(model_name):
    # Only manual selection of the new high-memory models changes these controls.
    # Presets, startup settings and history restoration retain their saved values.
    settings = MODELS[model_name].get("recommended_settings")
    return settings if settings else (gr.update(), gr.update())


def update_generation_mode(mode):
    return (
        gr.update(visible=(mode in (IMAGE_TO_IMAGE, INPAINTING))),
        gr.update(visible=(mode == IMAGE_TO_IMAGE)),
        gr.update(visible=(mode == INPAINTING))
    )


def prepare_generation(model_name, memory_mode, prompt, negative_prompt,
                       width, height, steps, guidance_scale, seed,
                       generation_mode, source_image, strength, mask_editor,
                       mask_expansion=0, mask_blur=0):
    # Gradio preprocesses the image/editor BEFORE this callback is invoked.
    # Keep only independent PIL copies; never re-read the editor after locking.
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    try:
        generator.validate_model_hardware(model_name)
    except ValueError as error:
        raise gr.Error(str(error)) from error

    mask_image = None
    if generation_mode == INPAINTING:
        try:
            source_image, mask_image = editor_to_mask(mask_editor)
        except ValueError as error:
            raise gr.Error(str(error)) from error
    elif generation_mode == IMAGE_TO_IMAGE:
        if source_image is None:
            raise gr.Error("Please upload a source image.")
        source_image = source_image.copy()
    else:
        source_image = None

    request = dict(
        model_name=model_name, memory_mode=memory_mode,
        prompt=prompt, negative_prompt=negative_prompt,
        width=width, height=height, steps=steps,
        guidance_scale=guidance_scale, seed=seed,
        generation_mode=generation_mode, source_image=source_image,
        strength=strength, mask_image=mask_image,
        mask_expansion=int(mask_expansion) if generation_mode == INPAINTING else 0,
        mask_blur=int(mask_blur) if generation_mode == INPAINTING else 0
    )
    set_local_progress()
    return lock_result_updates(request)


def lock_updates(request, allow_stop=True):
    return (request,
            *(gr.update(interactive=False) for _ in range(LOCKED_CONTROL_COUNT)),
            gr.update(interactive=allow_stop),
            '<span class="generation-lock-active"></span>')


def lock_result_updates(request, allow_stop=True):
    # Hide and clear stale details only for operations that produce a new result.
    # Mask editing and previews do not change the generated image.
    return (*lock_updates(request, allow_stop), gr.update(value="", visible=False))


def capture_mask_action(editor, action):
    try:
        background = get_background(editor)
        current_mask = read_mask(editor, background)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    message = ("Detecting person — loading segmentation model if needed..."
               if action in ("background", "person") else "Updating mask...")
    set_local_progress(message)
    return lock_updates(dict(background=background, current_mask=current_mask, action=action),
                        allow_stop=False)


def run_mask_action(request):
    try:
        result = apply_action(**request)
    except Exception as error:
        set_local_progress("Mask operation failed", finished=True)
        raise gr.Error(str(error)) from error
    set_local_progress("Mask ready", finished=True)
    return result


def prepare_mask_preview(editor, target, width, height, expansion, blur, full_resolution):
    try:
        source = get_background(editor)
        mask = read_mask(editor, source)
        if not mask.getbbox():
            raise ValueError("Paint or create a mask before previewing it.")
        expansion, blur = validate_settings(expansion, blur)
        if target not in ("Inpainting", "Replace Background"):
            raise ValueError("Invalid preview target.")
        request = dict(source=source, mask=mask, target=target,
                       width=int(width), height=int(height),
                       expansion=expansion, blur=blur,
                       full_resolution=bool(full_resolution))
    except ValueError as error:
        raise gr.Error(str(error)) from error
    set_local_progress("Preparing mask preview...")
    return lock_updates(request, allow_stop=False)


def compute_mask_preview(source, mask, target, width, height, expansion, blur,
                         full_resolution=False):
    """Match the mask geometry and final blending used by each operation."""
    expansion, blur = validate_settings(expansion, blur)
    if source.size != mask.size:
        raise ValueError("The mask must match the source image.")
    mask = mask.convert("L").point(lambda p: 255 if p >= 128 else 0)
    if not mask.getbbox():
        raise ValueError("Paint or create a mask before previewing it.")
    inpainting = target == "Inpainting"
    if inpainting:
        if width < 64 or height < 64 or width % 64 or height % 64:
            raise ValueError("Width and height must be positive multiples of 64.")
        size = (width, height)
        mask = ImageOps.fit(mask, size, method=Image.Resampling.NEAREST)
        source = ImageOps.fit(source.convert("RGB"), size, method=Image.Resampling.LANCZOS)
        if not mask.getbbox():
            raise ValueError("The mask is outside the selected output crop.")
    elif target == "Replace Background":
        if mask.getextrema() == (255, 255):
            raise ValueError("The whole image is masked. Leave the subject unpainted.")
        size = source.size
    else:
        raise ValueError("Invalid preview target.")

    hard = expand_mask(mask, expansion)
    if not hard.getbbox():
        raise ValueError("Mask contraction removed the selected area.")
    if not inpainting and hard.getextrema() == (255, 255):
        raise ValueError("Mask expansion covered the whole image.")
    soft = feather_mask(hard, blur, inward_only=inpainting)
    total = size[0] * size[1]
    hard_pct = 100 * hard.histogram()[255] / total
    blend_pct = 100 * sum(i * n for i, n in enumerate(soft.histogram())) / (255 * total)

    # Compute at true output resolution first; only the display is downsampled.
    display_mask = soft.copy()
    if not full_resolution:
        display_mask.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    display_source = source.resize(display_mask.size, Image.Resampling.LANCZOS).convert("RGBA")
    base = Image.alpha_composite(Image.new("RGBA", display_source.size, "white"), display_source).convert("RGB")
    tint = Image.new("RGB", base.size, (255, 48, 48))
    overlay = Image.composite(tint, base, display_mask.point(lambda p: round(p * 0.65)))
    info = (
        f"Target: {target}\n"
        f"Mask resolution: {size[0]} x {size[1]}\n"
        f"Preview resolution: {display_mask.width} x {display_mask.height}\n"
        f"Expansion: {expansion} px | Blur: {blur} px\n"
        f"Selected area after expansion: {hard_pct:.2f}%\n"
        f"Effective blend coverage: {blend_pct:.2f}%\n"
        + ("Feathering: inside selection only (final blend)." if inpainting else
           "Feathering: both sides of selection.")
    )
    return overlay, display_mask.convert("RGB"), info


def run_mask_preview(request):
    try:
        result = compute_mask_preview(**request)
    except Exception as error:
        set_local_progress("Mask preview failed", finished=True)
        raise gr.Error(str(error)) from error
    set_local_progress("Mask preview ready", finished=True)
    return result


def update_background_type(kind):
    return (
        gr.update(visible=(kind in ("Solid Color", "Gradient"))),
        gr.update(visible=(kind == "Gradient")),
        gr.update(visible=(kind == "Custom Image"))
    )


def capture_background_replacement(editor, kind, color_top, color_bottom, custom_image,
                                   mask_expansion=0, mask_blur=0):
    try:
        source = get_background(editor)
        mask = read_mask(editor, source)
        if not mask.getbbox():
            raise ValueError("Select the background first with Auto Mask Background or the brush.")
        if mask.getextrema() == (255, 255):
            raise ValueError("The whole image is selected. Leave the person unpainted.")
        if kind not in BACKGROUND_TYPES:
            raise ValueError("Invalid background type.")
        if kind == "Custom Image" and custom_image is None:
            raise ValueError("Upload a background image first.")
        request = dict(
            source=source, mask=mask, background_type=kind,
            color_top=color_top, color_bottom=color_bottom,
            background_image=custom_image.copy() if kind == "Custom Image" else None,
            mask_expansion=int(mask_expansion), mask_blur=int(mask_blur)
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    set_local_progress("Replacing background...")
    return lock_result_updates(request, allow_stop=False)


def run_background_replacement(request):
    try:
        image, metadata = replace_and_save(**request, output_dir=OUTPUT_DIR)
    except Exception as error:
        set_local_progress("Background replacement failed", finished=True)
        raise gr.Error(str(error)) from error
    info = (
        "Mode: Replace Background\n"
        "Processing: CPU — no diffusion model\n"
        f"Background: {metadata['background_type']}\n"
        f"Mask expansion: {metadata['mask_expansion']} px\n"
        f"Mask blur: {metadata['mask_blur']} px\n"
        f"Resolution: {metadata['width']} x {metadata['height']}\n"
        f"Processing time: {metadata['generation_time_seconds']:.2f} seconds\n"
        f"Saved to: {metadata['image_path']}"
    )
    set_local_progress("Background replaced", finished=True)
    return image, gr.update(value=info, visible=True), image, *comparison_updates(request["source"], image)


def generate_prepared(request):
    if not request:
        raise gr.Error("No generation request was prepared.")
    image, details, seed = generate_image(**request)
    source = request.get("source_image")
    if source is not None and request["generation_mode"] == IMAGE_TO_IMAGE:
        source = ImageOps.exif_transpose(source)
    details_update = gr.update(value=details if image is not None else "", visible=image is not None)
    return image, details_update, seed, image, *comparison_updates(source, image)


def make_comparison_pair(source, result):
    """Align the source with the result using the same centered crop as generation."""
    if source is None or result is None:
        return None
    # Match the crop at output size, then use a small CPU preview.
    preview = result.copy()
    preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    preview = preview.convert("RGBA")
    # Fit directly to the preview dimensions; avoid a full-size intermediate.
    before = ImageOps.fit(source, preview.size, method=Image.Resampling.LANCZOS).convert("RGBA")
    return before, preview


def render_comparison(pair, position=50):
    if pair is None:
        return None
    before, after = pair
    cut = round(before.width * max(0, min(100, float(position))) / 100)
    preview = after.copy()
    if cut:
        preview.paste(before.crop((0, 0, cut, before.height)), (0, 0))
    if 0 < cut < before.width:
        draw = ImageDraw.Draw(preview)
        draw.line((cut, 0, cut, before.height), fill="white", width=2)
    return preview


def comparison_updates(source, result):
    pair = make_comparison_pair(source, result)
    return pair, gr.update(visible=pair is not None), render_comparison(pair), gr.update(value=50)


def result_copy(image):
    if image is None:
        raise gr.Error("Generate an image or replace a background first.")
    return image.convert("RGBA")


def send_to_img2img(image):
    rgba = result_copy(image)
    # The diffusion pipeline expects RGB. Avoid exposing hidden RGB in cutouts.
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    return (IMAGE_TO_IMAGE, gr.update(visible=True),
            gr.update(value=rgb, visible=True), gr.update(visible=False))


def send_to_inpainting(image):
    rgba = result_copy(image)
    editor = dict(background=rgba, layers=[Image.new("RGBA", rgba.size)],
                  composite=rgba.copy())
    return (INPAINTING, gr.update(visible=True), gr.update(visible=False),
            gr.update(visible=True), editor)


def upscale_controls(image, scale, active_request=None):
    message, allowed = preview_size(image, scale)
    return gr.update(interactive=allowed and active_request is None), message


def prepare_upscale(image, scale, sharpness):
    try:
        target_size(image, scale, sharpness)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    set_local_progress("Upscaling image on CPU...")
    return lock_result_updates(dict(source=image, scale=scale, sharpness=sharpness), allow_stop=False)


def run_upscale(request):
    try:
        image, metadata = upscale_and_save(**request, output_dir=OUTPUT_DIR)
    except Exception as error:
        set_local_progress("Upscaling failed", finished=True)
        raise gr.Error(str(error)) from error
    info = (
        "Mode: Upscaling\n"
        "Processing: CPU — Lanczos resampling\n"
        f"Source: {metadata['source_size'][0]} x {metadata['source_size'][1]}\n"
        f"Resolution: {metadata['width']} x {metadata['height']}\n"
        f"Scale: {metadata['scale']}x\n"
        f"Sharpness: {metadata['sharpness']}%\n"
        f"Processing time: {metadata['generation_time_seconds']:.2f} seconds\n"
        f"Saved to: {metadata['image_path']}"
    )
    set_local_progress("Upscaling completed", finished=True)
    return image, gr.update(value=info, visible=True), image, *comparison_updates(request["source"], image)


def ai_controls(image):
    message, allowed = ai_upscale.preview(image)
    return gr.update(interactive=allowed), message


def prepare_ai_upscale(image, model, tile, gpu):
    try:
        ai_upscale.validate(image, model, tile, gpu)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    set_local_progress("Releasing diffusion model VRAM...")
    return lock_result_updates(dict(source=image, model=model, tile=tile, gpu=gpu), allow_stop=False)


def run_ai_upscale(request):
    try:
        generator.unload_model()
        set_local_progress("Starting Real-ESRGAN...")
        image, metadata = ai_upscale.upscale_and_save_ai(
            **request, output_dir=OUTPUT_DIR,
            progress=lambda percent: set_local_progress("AI upscaling — Real-ESRGAN", percent=percent))
    except Exception as error:
        set_local_progress("AI upscaling failed", finished=True)
        raise gr.Error(str(error)) from error
    info = (
        "Mode: AI Upscaling\n"
        "Processing: GPU (Vulkan)\n"
        f"Model: {metadata['model']}\n"
        f"Source: {metadata['source_size'][0]} x {metadata['source_size'][1]}\n"
        f"Resolution: {metadata['width']} x {metadata['height']}\n"
        f"Scale: {metadata['scale']}x\n"
        f"Tile size: {metadata['tile_size']}\n"
        f"GPU index: {metadata['gpu_index']}\n"
        f"Processing time: {metadata['generation_time_seconds']:.2f} seconds\n"
        f"Saved to: {metadata['image_path']}"
    )
    set_local_progress("AI upscaling completed", finished=True)
    return image, gr.update(value=info, visible=True), image, *comparison_updates(request["source"], image)


def photo_controls(image):
    try:
        photo_adjustments.valid_source(image)
        allowed = True
    except ValueError:
        allowed = False
    return gr.update(interactive=allowed), gr.update(interactive=allowed)


def clear_photo_preview():
    return gr.update(value=None, visible=False)


def reset_photo_controls():
    return (*(0 for _ in photo_adjustments.FIELDS), clear_photo_preview())


def preview_photo_adjustments(image, *values):
    try:
        settings = photo_adjustments.validate_values(values)
        preview = photo_adjustments.preview(image, **settings)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    return gr.update(value=preview, visible=True)


def prepare_photo_adjustments(image, *values):
    try:
        photo_adjustments.valid_source(image)
        settings = photo_adjustments.validate_values(values)
        if not any(settings.values()):
            raise ValueError("Change at least one adjustment before applying.")
    except ValueError as error:
        raise gr.Error(str(error)) from error
    set_local_progress("Applying photo adjustments on CPU...")
    return lock_result_updates(dict(source=image, **settings), allow_stop=False)


def run_photo_adjustments(request):
    try:
        image, metadata = photo_adjustments.adjust_and_save(**request, output_dir=OUTPUT_DIR)
    except Exception as error:
        set_local_progress("Photo adjustments failed", finished=True)
        raise gr.Error(str(error)) from error
    info = (
        "Mode: Photo Adjustments\n"
        "Processing: CPU — no diffusion model\n"
        f"Resolution: {metadata['width']} x {metadata['height']}\n"
        + "\n".join(f"{key.capitalize()}: {value:+g}" for key, value in metadata["adjustments"].items())
        + f"\nProcessing time: {metadata['generation_time_seconds']:.2f} seconds"
        + f"\nSaved to: {metadata['image_path']}"
    )
    set_local_progress("Photo adjustments completed", finished=True)
    return (image, gr.update(value=info, visible=True), image,
            *comparison_updates(request["source"], image), *(0 for _ in photo_adjustments.FIELDS))


def export_control(image):
    try:
        image_export.validate_source(image)
        allowed = True
    except ValueError:
        allowed = False
    return gr.update(interactive=allowed)


def prepare_export(image, image_format, quality):
    try:
        image_export.validate(image, image_format, quality)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    set_local_progress("Exporting image...")
    # Exporting is non-destructive: retain the generated image and details.
    return lock_updates(dict(source=image, image_format=image_format, quality=quality),
                        allow_stop=False)


def run_export(request):
    try:
        path, meta = image_export.export_image(**request, output_dir=EXPORT_DIR)
    except Exception as error:
        set_local_progress("Export failed", finished=True)
        raise gr.Error(str(error)) from error
    quality = "lossless" if meta["quality"] is None else f"quality {meta['quality']}"
    size = meta["size_bytes"]
    size_text = f"{size / 1024**2:.2f} MiB" if size >= 1024**2 else f"{size / 1024:.1f} KiB"
    message = (f"**Exported:** {meta['format']} · {meta['width']:,} × {meta['height']:,} px"
               f" · {quality} · {size_text}")
    if meta["white_background"]:
        message += "\n\nTransparent areas were placed on a white background."
    elif meta["transparency"]:
        message += "\n\nTransparency preserved."
    set_local_progress("Export completed", finished=True)
    return gr.update(value=str(path), visible=True), message


def unlock_after_export(latest_result, scale):
    updates = unlock_generation_controls(latest_result, scale)
    # Export doesn't change the current result, so retain its adjustment preview.
    return (*updates[:-1], gr.update())


def unlock_generation_controls(latest_result, scale):
    # Clear the request and refresh the preview from the newly available result.
    upscale_update, preview = upscale_controls(latest_result, scale)
    ai_update, ai_preview = ai_controls(latest_result)
    return (None, *(gr.update(interactive=True) for _ in range(LOCKED_CONTROL_COUNT - 7)),
            export_control(latest_result), *photo_controls(latest_result), ai_update, upscale_update,
            gr.update(interactive=latest_result is not None),
            gr.update(interactive=latest_result is not None),
            gr.update(interactive=True), "", preview, ai_preview, clear_photo_preview())

def render_progress():
    local = get_local_progress()
    percent, message, waiting, active = local or generator.get_progress_state()
    title = "Image Processing" if local else "Generation Progress"
    if not active:
        return gr.update(value="", visible=False)
    busy_class = " is-waiting" if waiting else ""
    progress_label = ("Working..." if waiting else "Failed" if message.endswith("failed") else f"{percent}%") if local else f"{percent}%"
    return gr.update(visible=True, value=f"""
    <div class="generation-progress-card">
      <div class="generation-progress-header">
        <strong>{title}</strong><strong>{progress_label}</strong>
      </div>
      <div class="generation-progress-track{busy_class}" role="progressbar"
           aria-label="Generation progress" aria-valuemin="0" aria-valuemax="100"
           aria-valuenow="{percent}">
        <div class="generation-progress-fill" style="width:{percent}%"></div>
      </div>
      <div class="generation-progress-status">{escape(message)}</div>
    </div>
    """)


def clear_delete_confirmation():
    return None, gr.update(visible=False), ""


def history_page_updates(page=1, filters=None, entries=None):
    filters = history_filters.normalize_filters(*(filters or history_filters.DEFAULT_FILTERS))
    entries = history_filters.scan_entries(OUTPUT_DIR) if entries is None else entries
    gallery, names, page, pages, total = history_filters.get_filtered_page(
        OUTPUT_DIR, entries, filters, page
    )
    status = ("Select a thumbnail to view its saved details." if names else
              "No matching images." if not total else
              "No readable thumbnails on this page.")
    label = f"Page {page} / {pages} · {total} of {len(entries)} saved images"
    if total and len(names) < min(history_filters.PAGE_SIZE,
                                  total - (page - 1) * history_filters.PAGE_SIZE):
        label += " · Some thumbnails could not be opened"
    return (gallery, names, page, None, "", label, status, *clear_delete_confirmation())


def apply_history_filters(query, mode, model, sort):
    filters = history_filters.normalize_filters(query, mode, model, sort)
    entries = history_filters.scan_entries(OUTPUT_DIR)
    modes, models = history_filters.filter_choices(entries, filters)
    return (*history_page_updates(1, filters, entries), filters, filters[0],
            gr.update(choices=modes, value=filters[1]),
            gr.update(choices=models, value=filters[2]), filters[3])


def reset_history_filters():
    return apply_history_filters(*history_filters.DEFAULT_FILTERS)


def history_description(name):
    details, metadata = describe(OUTPUT_DIR, name)
    if metadata.get("generation_mode") == "Photo Adjustments":
        settings = metadata.get("adjustments")
        if isinstance(settings, dict):
            for key in photo_adjustments.FIELDS:
                value = settings.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    details += f"\n{key.capitalize()}: {value:+g}"
    elif metadata.get("engine") == "Real-ESRGAN":
        for key in ("tile_size", "gpu_index"):
            if key in metadata:
                details += f"\n{key.replace('_', ' ').capitalize()}: {metadata[key]}"
    return details, metadata


def select_history(names, evt: gr.SelectData):
    index = evt.index
    if not getattr(evt, "selected", True):
        return None, "", "Select a thumbnail.", *clear_delete_confirmation()
    if not isinstance(index, int) or not 0 <= index < len(names or []):
        return None, "", "Refresh the gallery and select an image.", *clear_delete_confirmation()
    name = names[index]
    try:
        details, _ = history_description(name)
    except (OSError, ValueError) as error:
        return None, "", str(error), *clear_delete_confirmation()
    return name, details, f"Selected: {name}", *clear_delete_confirmation()


def request_history_delete(name):
    try:
        token = deletion_token(OUTPUT_DIR, name)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return (token, gr.update(visible=True),
            f"Delete {token['name']} and its associated JSON permanently from outputs? This cannot be undone.")


def confirm_history_delete(token, selected_name, page, filters):
    if not token or token.get("name") != selected_name:
        raise gr.Error("The selection changed. Select the image and confirm again.")
    try:
        message = delete_image(OUTPUT_DIR, token)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    updates = list(history_page_updates(page, filters))
    updates[6] = message
    return tuple(updates)


def open_history_result(name, scale):
    try:
        image = load_result(OUTPUT_DIR, name)
        details, _ = history_description(name)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    # The historical source is not stored, so never reuse an old comparison.
    return (image, gr.update(value=details, visible=True), image, *comparison_updates(None, image),
            gr.update(interactive=True), gr.update(interactive=True), *upscale_controls(image, scale),
            *ai_controls(image), *photo_controls(image), clear_photo_preview(), export_control(image))


HISTORY_FIELDS = (
    "generation_mode", "model", "memory_mode", "prompt", "negative_prompt",
    "width", "height", "steps", "guidance_scale", "seed", "strength",
    "mask_expansion", "mask_blur", "background_type", "color_top", "color_bottom"
)


def restore_history_settings(name, current_mode, latest_result, current_scale):
    try:
        _, metadata = describe(OUTPUT_DIR, name)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    if metadata.get("generation_mode") == "Photo Adjustments":
        settings = metadata.get("adjustments")
        try:
            values = photo_adjustments.validate_values([settings[key] for key in photo_adjustments.FIELDS])
        except (ValueError, KeyError, TypeError) as error:
            raise gr.Error("No compatible photo adjustments were saved.") from error
        return (*(gr.update() for _ in HISTORY_FIELDS), *(gr.update() for _ in range(4)),
                "Restored photo adjustments. Open the original image to apply them again.",
                gr.update(), gr.update(), *upscale_controls(latest_result, current_scale),
                gr.update(), gr.update(), gr.update(),
                *(gr.update(value=values[key]) for key in photo_adjustments.FIELDS), clear_photo_preview())
    if metadata.get("engine") == "Real-ESRGAN":
        model, tile, gpu = (metadata.get(key) for key in ("ai_model", "tile_size", "gpu_index"))
        return (*(gr.update() for _ in HISTORY_FIELDS), *(gr.update() for _ in range(4)),
                "Restored AI upscaling settings. Open the image you want to upscale.",
                gr.update(), gr.update(), *upscale_controls(latest_result, current_scale),
                gr.update(value=model) if isinstance(model, str) and model in ai_upscale.MODELS else gr.update(),
                gr.update(value=tile) if tile in ai_upscale.TILES else gr.update(),
                gr.update(value=gpu) if gpu in ai_upscale.GPUS else gr.update(),
                *(gr.update() for _ in photo_adjustments.FIELDS), clear_photo_preview())
    if metadata.get("generation_mode") == "Upscaling":
        scale = metadata.get("scale")
        sharpness = metadata.get("sharpness")
        valid_scale = not isinstance(scale, bool) and scale in SCALE_FACTORS
        scale_update = gr.update(value=scale) if valid_scale else gr.update()
        sharp_update = (gr.update(value=sharpness) if isinstance(sharpness, (int, float))
                        and not isinstance(sharpness, bool) and 0 <= sharpness <= 100 else gr.update())
        return (*(gr.update() for _ in HISTORY_FIELDS), *(gr.update() for _ in range(4)),
                "Restored saved upscaling settings. Open the image you want to upscale.",
                scale_update, sharp_update,
                *upscale_controls(latest_result, scale if valid_scale else current_scale),
                gr.update(), gr.update(), gr.update(),
                *(gr.update() for _ in photo_adjustments.FIELDS), clear_photo_preview())
    values = restore_values(metadata, MODELS.keys(),
                            ("Full GPU", "Low VRAM", "Minimum VRAM"),
                            (TEXT_TO_IMAGE, IMAGE_TO_IMAGE, INPAINTING), BACKGROUND_TYPES)
    if not values:
        raise gr.Error("No compatible settings were saved with this image.")
    updates = [gr.update(value=values[key]) if key in values else gr.update()
               for key in HISTORY_FIELDS]
    mode = values.get("generation_mode", current_mode)
    visibility = update_generation_mode(mode) if "generation_mode" in values else (gr.update(),)*3
    kind = values.get("background_type")
    # Color controls are already returned in HISTORY_FIELDS; update visibility
    # in the same response, avoiding duplicate outputs.
    if kind is not None:
        for key, visible in (("color_top", kind in ("Solid Color", "Gradient")),
                             ("color_bottom", kind == "Gradient")):
            i = HISTORY_FIELDS.index(key)
            updates[i] = gr.update(visible=visible, **({"value": values[key]} if key in values else {}))
    custom = gr.update(visible=kind == "Custom Image", value=None) if kind is not None else gr.update()
    note = f"Restored {len(values)} saved settings. Source images and masks are not stored in history."
    if kind == "Custom Image":
        note += " Upload the custom background again."
    return (*updates, *visibility, custom, note, gr.update(), gr.update(),
            *upscale_controls(latest_result, current_scale), gr.update(), gr.update(), gr.update(),
            *(gr.update() for _ in photo_adjustments.FIELDS), clear_photo_preview())


def preset_clear_confirmation():
    return None, gr.update(visible=False), ""


def refresh_presets(selected=None):
    try:
        choices = presets.names(PRESET_PATH)
    except (OSError, ValueError) as error:
        return gr.update(choices=[], value=None), str(error), *preset_clear_confirmation()
    value = selected if selected in choices else (choices[0] if choices else None)
    status = f"{len(choices)} saved preset(s)." if choices else "No saved presets yet."
    return gr.update(choices=choices, value=value), status, *preset_clear_confirmation()


def save_preset(name, *values):
    try:
        saved = presets.create(PRESET_PATH, name, dict(zip(presets.FIELDS, values)), MODELS.keys())
        choices = presets.names(PRESET_PATH)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return (gr.update(choices=choices, value=saved), f"Saved preset: {saved}",
            *preset_clear_confirmation(), "")


def update_preset(name, *values):
    try:
        updated = presets.update(PRESET_PATH, name, dict(zip(presets.FIELDS, values)), MODELS.keys())
        choices = presets.names(PRESET_PATH)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return (gr.update(choices=choices, value=updated), f"Updated preset: {updated}",
            *preset_clear_confirmation())


def load_preset(name):
    try:
        settings = presets.get(PRESET_PATH, name, MODELS.keys())
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return (*(gr.update(value=settings[key]) for key in presets.FIELDS),
            *update_generation_mode(settings["generation_mode"]),
            f"Loaded preset: {name}. Source images and masks are not stored in presets.",
            *preset_clear_confirmation())


def request_preset_delete(name):
    try:
        token = presets.deletion_token(PRESET_PATH, name)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return token, gr.update(visible=True), f"Delete preset: {name}?"


def confirm_preset_delete(name, token):
    try:
        presets.delete(PRESET_PATH, name, token)
        choices = presets.names(PRESET_PATH)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return (gr.update(choices=choices, value=choices[0] if choices else None),
            f"Deleted preset: {name}", *preset_clear_confirmation())


def save_startup_preferences(include_prompts, *values):
    try:
        startup_settings.save(STARTUP_PATH, dict(zip(startup_settings.FIELDS, values)),
                              include_prompts, MODELS.keys(), STARTUP_CHOICES)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return ("Startup settings saved. They will be loaded automatically on the next launch."
            + (" Prompts included." if include_prompts else " Prompts not stored."))


def startup_updates(settings, include_prompts, latest_result, message):
    return (*(gr.update(value=settings[key]) if key in settings else gr.update()
              for key in startup_settings.FIELDS),
            *update_generation_mode(settings["generation_mode"]),
            *upscale_controls(latest_result, settings["upscale_factor"]),
            gr.update(value=include_prompts), message)


def startup_no_changes(message):
    # All settings, visibility, upscale state and optional prompt checkbox.
    return (*(gr.update() for _ in range(len(startup_settings.FIELDS) + 6)), message)


def load_startup_preferences(latest_result):
    try:
        record = startup_settings.read(STARTUP_PATH, MODELS.keys(), STARTUP_CHOICES)
    except (OSError, ValueError) as error:
        return startup_no_changes(str(error) + ". Current settings were not changed.")
    if record is None:
        return startup_no_changes("No saved startup settings. Using the current values.")
    settings, include = record
    message = ("Loaded startup settings. Upload source images or masks again if needed."
               + (" Prompts restored." if include else " Current prompts unchanged."))
    return startup_updates(settings, include, latest_result, message)


def reset_startup_preferences(latest_result):
    try:
        settings, include = startup_settings.save(
            STARTUP_PATH, startup_settings.DEFAULTS, False, MODELS.keys(), STARTUP_CHOICES
        )
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return startup_updates(settings, include, latest_result,
                           "Factory startup defaults restored and saved. Current prompts unchanged.")


def refresh_generation_report(period, mode, group):
    try:
        report = generation_report.build_report(OUTPUT_DIR, period, mode, group,
                                                gpu_capacities=generation_report.current_gpu_capacities())
        html = generation_report.render_html(report)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return (report, html, gr.update(choices=report["mode_choices"], value=mode),
            gr.update(value=None, visible=False),
            "Report refreshed. Export uses this displayed snapshot.")


def export_generation_report(report, fmt):
    try:
        path = generation_report.export_report(report, fmt, REPORT_DIR)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return gr.update(value=str(path), visible=True), f"Saved report in reports/: {path.name}"


def unload_model():
    set_local_progress()
    generator.unload_model()
    generator.set_progress(0, "Ready — Model unloaded")
    gr.Info("Model unloaded. GPU cache cleared.")

def stop_generation():
    generator.stop_generation()



# Local studio palette. Gradio switches the paired light/dark tokens itself.
# System fonts keep the interface independent of downloaded web fonts.
STUDIO_THEME = gr.themes.Default(
    primary_hue="teal",
    secondary_hue="blue",
    neutral_hue="slate",
    font=["Segoe UI", "system-ui", "sans-serif"],
).set(
    body_background_fill="#edf2f3",
    body_background_fill_dark="#101f2c",
    body_text_color="#233746",
    body_text_color_dark="#e4eef3",
    body_text_color_subdued="#526b79",
    body_text_color_subdued_dark="#a0b7c5",
    background_fill_primary="#f6f9fa",
    background_fill_primary_dark="#192e3d",
    background_fill_secondary="#dfe8eb",
    background_fill_secondary_dark="#132633",
    block_background_fill="#f6f9fa",
    block_background_fill_dark="#192e3d",
    border_color_primary="#c7d7de",
    border_color_primary_dark="#304b5c",
    border_color_accent="#16847c",
    border_color_accent_dark="#4abfb3",
    color_accent="#0f766e",
    color_accent_soft="#d5efeb",
    color_accent_soft_dark="#244b4c",
    block_title_text_color="#344e5c",
    block_title_text_color_dark="#cfdee7",
    block_label_background_fill="#e4edf0",
    block_label_background_fill_dark="#203847",
    block_label_text_color="#344e5c",
    block_label_text_color_dark="#d5e5ec",
    block_radius="10px",
    container_radius="10px",
    input_background_fill="#edf3f5",
    input_background_fill_dark="#142735",
    input_border_color="#c7d7de",
    input_border_color_dark="#365466",
    input_border_color_focus="#16847c",
    input_border_color_focus_dark="#4abfb3",
    input_placeholder_color="#526b79",
    input_placeholder_color_dark="#91a9b8",
    input_radius="7px",
    button_primary_background_fill="#0e716b",
    button_primary_background_fill_dark="#329f94",
    button_primary_background_fill_hover="#095c57",
    button_primary_background_fill_hover_dark="#50b9ac",
    button_primary_border_color="#0e716b",
    button_primary_border_color_dark="#329f94",
    button_primary_border_color_hover="#095c57",
    button_primary_border_color_hover_dark="#50b9ac",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#0c2530",
    button_primary_text_color_hover="#ffffff",
    button_primary_text_color_hover_dark="#0c2530",
    button_secondary_background_fill="#dce8ee",
    button_secondary_background_fill_dark="#29495d",
    button_secondary_background_fill_hover="#cbdde6",
    button_secondary_background_fill_hover_dark="#365c72",
    button_secondary_border_color="#c5d6df",
    button_secondary_border_color_dark="#3a5b6d",
    button_secondary_text_color="#294757",
    button_secondary_text_color_dark="#e2edf3",
    button_secondary_text_color_hover="#294757",
    button_secondary_text_color_hover_dark="#e2edf3",
    button_large_radius="8px",
    button_medium_radius="8px",
    button_small_radius="7px",
    checkbox_background_color_selected="#0e716b",
    checkbox_background_color_selected_dark="#167f76",
    checkbox_border_color_selected="#0e716b",
    checkbox_border_color_selected_dark="#51c2b5",
    checkbox_label_background_fill_selected="#d5efeb",
    checkbox_label_background_fill_selected_dark="#244b4c",
    checkbox_label_border_color_selected="#79b9b2",
    checkbox_label_border_color_selected_dark="#4abfb3",
    slider_color="#0f766e",
    slider_color_dark="#49c5b6",
    loader_color="#0f766e",
    loader_color_dark="#49c5b6",
    link_text_color="#24658a",
    link_text_color_dark="#8bc8e9",
)


THEME_JS = r"""
() => {
    // All state is local to this browser. No backend requests or page reloads.
    if (window.__localStudioThemeInitialized) return;
    window.__localStudioThemeInitialized = true;
    const key = "local-ai-image-studio.theme.v1";
    const choices = ["light", "dark", "system"];
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const getSaved = () => {
        try {
            return window.localStorage.getItem(key);
        } catch {
            return null;
        }
    };
    const getExplicit = () => new URL(window.location.href).searchParams.get("__theme");
    const initialMode = () => {
        const explicit = getExplicit();
        const saved = getSaved();
        return choices.includes(explicit) ? explicit
            : choices.includes(saved) ? saved : "system";
    };
    let mode = initialMode();

    const persist = () => {
        try {
            window.localStorage.setItem(key, mode);
        } catch {
            // URL preference is still available when storage is blocked.
        }
        try {
            const url = new URL(window.location.href);
            url.searchParams.set("__theme", mode);
            if (url.href !== window.location.href) {
                window.history.replaceState(window.history.state, "", url.href);
            }
        } catch {
            // Theme switching is usable even with restricted browser history.
        }
    };

    const appRoot = () => document.querySelector("gradio-app");
    const componentRoot = () => appRoot()?.shadowRoot || document;
    const selectElement = () => componentRoot().querySelector("#studio-theme-choice");
    const installStudioFavicon = () => {
        // Use the already embedded local mark to avoid a cached framework icon.
        const source = componentRoot().querySelector(".studio-mark")?.getAttribute("src");
        if (!source?.startsWith("data:image/png;base64,")) return;
        const icon = document.createElement("link");
        icon.rel = "icon";
        icon.type = "image/png";
        icon.href = source;
        for (const previous of document.head.querySelectorAll('link[rel~="icon"]')) {
            previous.remove();
        }
        document.head.appendChild(icon);
    };
    const applyTheme = () => {
        const dark = mode === "dark" || (mode === "system" && media.matches);
        const roots = [
            document.documentElement, document.body, appRoot(),
            ...componentRoot().querySelectorAll(".gradio-container")
        ];
        for (const root of roots) {
            if (root) root.classList.toggle("dark", dark);
        }
        document.documentElement.style.colorScheme = dark ? "dark" : "light";
        const select = selectElement();
        if (select && select.value !== mode) select.value = mode;
    };
    const onChange = (event) => {
        const select = selectElement();
        if (!select || event.target !== select || !choices.includes(select.value)) return;
        mode = select.value;
        persist();
        applyTheme();
    };

    // The launcher executes this after Gradio starts mounting the page.
    // Wait for our own header, not for unrelated images or queued operations.
    let attached = false;
    let attempts = 0;
    const mount = () => {
        const select = selectElement();
        if (!select) {
            if (++attempts < 600) window.requestAnimationFrame(mount);
            return;
        }
        if (!attached) {
            attached = true;
            componentRoot().addEventListener("change", onChange, true);
            installStudioFavicon();
        }
        persist();
        applyTheme();
    };
    mount();
    const onSystemChange = () => window.requestAnimationFrame(applyTheme);
    if (media.addEventListener) media.addEventListener("change", onSystemChange);
    else if (media.addListener) media.addListener(onSystemChange);
    window.addEventListener("popstate", () => {
        mode = initialMode();
        applyTheme();
    });
}
"""


CSS = Path(__file__).with_name("style.css").read_text(
    encoding="utf-8"
)

# Keep the editor mounted in interactive mode. Only block user interaction.
# The marker is updated after the image and mask have been captured.
CSS += """
#source-image-panel:has(.generation-lock-active) #source-image,
#source-image-panel:has(.generation-lock-active) #inpaint-editor,
#source-image-panel:has(.generation-lock-active) #replacement-image {
    pointer-events: none !important;
    interactivity: inert;
}
#generation-lock-state { display: none !important; }
#preset-picker { align-items: flex-end; }
"""


with gr.Blocks(
    title="Local AI Image Studio", analytics_enabled=False
) as demo:

    generation_request = gr.State(value=None)
    # Keep one result per session to avoid a second browser upload.
    latest_result = gr.State(value=None)
    history_names = gr.State(value=[])
    history_page = gr.State(value=1)
    history_active_filters = gr.State(value=history_filters.DEFAULT_FILTERS)
    report_snapshot = gr.State(value=None)
    history_selected = gr.State(value=None)
    preset_delete_pending = gr.State(value=None)
    history_delete_pending = gr.State(value=None)
    comparison_pair = gr.State(value=None)

    gr.HTML(f"""
        <header class="studio-header">
            <div class="studio-brand">
                {studio_mark_html()}
                <div class="studio-brand-copy">
                    <h1>Local AI Image Studio</h1>
                    <p>Local AI image generation powered by Stable Diffusion and NVIDIA CUDA.</p>
                </div>
            </div>
            <div class="studio-theme-picker">
                <label for="studio-theme-choice">Theme</label>
                <select id="studio-theme-choice" aria-label="Theme">
                    <option value="light">Light</option>
                    <option value="dark">Dark</option>
                    <option value="system" selected>System</option>
                </select>
            </div>
        </header>
        """)

    with gr.Row():

        # LEFT COLUMN - Models, prompts and settings
        with gr.Column(scale=1):

            generation_mode = gr.Radio(
                choices=[TEXT_TO_IMAGE, IMAGE_TO_IMAGE, INPAINTING],
                value=TEXT_TO_IMAGE,
                label="Generation Mode"
            )

            with gr.Column(visible=False, elem_id="source-image-panel") as source_panel:
                source_image = gr.Image(
                    label="Source Image", format="png",
                    type="pil",
                    sources=["upload"],
                    interactive=True,
                    visible=False,
                    height=240,
                    elem_id="source-image"
                )
                with gr.Column(visible=False) as mask_panel:
                    mask_editor = gr.ImageEditor(
                        label="Paint the area to regenerate",
                        type="pil",
                        image_mode="RGBA",
                        format="png",
                        sources=["upload"],
                        transforms=(),
                        brush=gr.Brush(
                            default_size=25,
                            colors=["#ff4040"],
                            default_color="#ff4040",
                            color_mode="fixed"
                        ),
                        eraser=gr.Eraser(default_size=25),
                        interactive=True,
                        height=420,
                        elem_id="inpaint-editor"
                    )
                    with gr.Row():
                        auto_bg = gr.Button("Auto Mask Background")
                        auto_person = gr.Button("Auto Mask Person")
                    with gr.Row():
                        invert_mask = gr.Button("Invert Mask")
                        clear_mask = gr.Button("Clear Mask")
                    gr.Markdown("Red areas will be changed. Use the automatic mask or refine it with the brush and eraser.")

                    with gr.Row():
                        mask_expansion = gr.Slider(
                            minimum=-30, maximum=30, value=0, step=1,
                            label="Mask Expansion (px)",
                            info="Negative contracts, positive expands the red area."
                        )
                        mask_blur = gr.Slider(
                            minimum=0, maximum=30, value=0, step=1,
                            label="Mask Blur (px)",
                            info="Softens the final edges."
                        )
                    gr.Markdown("Applied to the output, in output pixels. The painted mask stays unchanged.")

                    with gr.Accordion("Mask Preview (CPU)", open=False):
                        preview_target = gr.Radio(
                            choices=["Inpainting", "Replace Background"],
                            value="Inpainting", label="Preview for"
                        )
                        preview_full_size = gr.Checkbox(value=False, label="Full resolution preview")
                        preview_button = gr.Button("Preview Mask")
                        gr.Markdown("Red shows the final blend area. White in the mask is changed, black is preserved. Refresh the preview after editing the mask or settings.")
                        with gr.Row():
                            mask_overlay_preview = gr.Image(
                                label="Overlay", type="pil", format="png",
                                interactive=False, height=280
                            )
                            mask_bw_preview = gr.Image(
                                label="Blend Mask", type="pil", format="png",
                                interactive=False, height=280
                            )
                        mask_preview_info = gr.Textbox(
                            label="Preview Details", interactive=False, lines=5
                        )

                    with gr.Accordion("Replace Background (CPU)", open=False):
                        background_type = gr.Radio(
                            choices=list(BACKGROUND_TYPES), value="Solid Color",
                            label="Background Type"
                        )
                        with gr.Row():
                            background_color_top = gr.ColorPicker(
                                value="#e6e9ef", label="Color / Gradient Top"
                            )
                            background_color_bottom = gr.ColorPicker(
                                value="#8295ad", label="Gradient Bottom", visible=False
                            )
                        replacement_image = gr.Image(
                            label="Replacement Image", type="pil", image_mode="RGBA",
                            sources=["upload"], height=180, visible=False,
                            elem_id="replacement-image"
                        )
                        gr.Markdown("Select the background in red first. Replace Background keeps the source resolution and does not need a prompt.")
                        replace_button = gr.Button("Replace Background", variant="primary")

                strength = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.5,
                    step=0.05,
                    label="Denoising Strength",
                    info="Low values preserve the source; high values make larger changes."
                )
                gr.Markdown("The source is resized and center-cropped to Width × Height.")
                lock_marker = gr.HTML(value="", elem_id="generation-lock-state")

            model_name = gr.Dropdown(
                choices=list(MODELS.keys()),
                value="Stable Diffusion XL 1.0",
                label="AI Model",
                info="Large / Large Turbo: experimental, native BF16 GPU and high memory required."
            )

            memory_mode = gr.Dropdown(
                choices=[
                    "Full GPU",
                    "Low VRAM",
                    "Minimum VRAM"
                ],
                value="Low VRAM",
                label="Memory Mode"
            )

            prompt = gr.Textbox(
                label="Prompt",
                placeholder="Describe your image...",
                lines=5
            )

            negative_prompt = gr.Textbox(
                label="Negative Prompt",
                value=(
                    "blurry, low quality, distorted, "
                    "watermark, text, dull colors"
                ),
                lines=3
            )

            # Image resolution
            with gr.Row():

                width = gr.Slider(
                    minimum=256,
                    maximum=1024,
                    value=768,
                    step=64,
                    label="Width"
                )

                height = gr.Slider(
                    minimum=256,
                    maximum=1024,
                    value=768,
                    step=64,
                    label="Height"
                )

            # Generation settings
            with gr.Row():

                steps = gr.Slider(
                    minimum=1,
                    maximum=60,
                    value=25,
                    step=1,
                    label="Inference Steps"
                )

                guidance_scale = gr.Slider(
                    minimum=0,
                    maximum=15,
                    value=7.5,
                    step=0.5,
                    label="Guidance Scale"
                )

            seed = gr.Number(
                value=-1,
                precision=0,
                label="Seed (-1 = Random)"
            )

            with gr.Accordion("Generation Presets", open=False):
                with gr.Row(elem_id="preset-picker", equal_height=False):
                    preset_choice = gr.Dropdown(
                        choices=[], value=None, label="Saved presets",
                        scale=5, min_width=150
                    )
                    preset_refresh = gr.Button("↻ Refresh", scale=0, min_width=90)
                with gr.Row():
                    preset_load = gr.Button("Load", variant="primary", min_width=80)
                    preset_update = gr.Button("Update", min_width=80)
                    preset_delete = gr.Button("Delete", variant="stop", min_width=80)
                with gr.Column(visible=False) as preset_delete_panel:
                    preset_delete_message = gr.Textbox(label="Confirm deletion", interactive=False)
                    with gr.Row():
                        preset_confirm = gr.Button("Delete Permanently", variant="stop")
                        preset_cancel = gr.Button("Cancel")

                gr.Markdown("---")
                preset_name = gr.Textbox(label="New preset name", placeholder="Portrait — Low VRAM", max_lines=1)
                preset_save = gr.Button("Save New Preset")
                preset_status = gr.Markdown("No saved presets yet.")

            with gr.Accordion("Startup Settings", open=False):
                startup_include_prompts = gr.Checkbox(
                    value=False, label="Include prompts in saved settings"
                )
                with gr.Row():
                    startup_save = gr.Button("Save as Startup Settings", variant="primary")
                    startup_load = gr.Button("Load Saved Settings")
                startup_reset = gr.Button("Restore Factory Defaults")
                startup_status = gr.Markdown("Checking saved startup settings...")
                gr.Markdown("Settings load automatically on startup. Images and masks are never saved here.")

            # Action buttons
            with gr.Row():

                generate_button = gr.Button(
                    "Generate Image",
                    variant="primary"
                )

                unload_button = gr.Button(
                    "Unload Model"
                )

            stop_button = gr.Button("Stop Generation", variant="stop")

        # RIGHT COLUMN - Image and generation details
        with gr.Column(
            scale=2,
            elem_id="results-panel"
        ):

            output_image = gr.Image(
                label="Generated Image",
                type="pil",
                format="png",
                image_mode="RGBA",
                interactive=False,
                container=True,
                height=550,
                elem_id="image-preview"
            )

            with gr.Row():
                send_img = gr.Button("Send to Image-to-Image", interactive=False)
                send_mask = gr.Button("Send to Inpainting", interactive=False)
            gr.Markdown("Sending replaces the destination image. Inpainting starts with an empty mask.")

            progress_display = gr.HTML(value="", visible=False, elem_id="generation-progress")

            output_info = gr.Textbox(
                label="Generation Details",
                visible=False,
                lines=10,
                interactive=False,
                container=True,
                placeholder="Generation details will appear here...",
                elem_id="generation-details"
            )

            with gr.Accordion("Upscaling (CPU)", open=False):
                with gr.Row():
                    upscale_factor = gr.Radio(choices=list(SCALE_FACTORS), value=2,
                                              label="Scale factor")
                    upscale_sharpness = gr.Slider(minimum=0, maximum=100, step=5, value=0,
                                                  label="Sharpness (%)")
                gr.Markdown("Lanczos enlarges the current result without AI. The original file is kept. Maximum output: 50 megapixels.")
                upscale_preview = gr.Markdown("Generate an image or open one from History first.")
                upscale_button = gr.Button("Upscale Image", variant="primary", interactive=False)

            with gr.Accordion("AI Upscaling (GPU)", open=False):
                ai_model = gr.Radio(choices=list(ai_upscale.MODELS), value="General / Photos",
                                    label="AI model")
                with gr.Row():
                    ai_tile = gr.Radio(choices=list(ai_upscale.TILES), value=128, label="Tile size")
                    ai_gpu = gr.Dropdown(choices=list(ai_upscale.GPUS), value="0", label="GPU index")
                gr.Markdown("Real-ESRGAN · native 4×. Frees diffusion model VRAM before processing.")
                ai_preview = gr.Markdown(ai_upscale.preview(None)[0])
                ai_button = gr.Button("AI Upscale Image", variant="primary", interactive=False)

            with gr.Accordion("Photo Adjustments (CPU)", open=False):
                with gr.Row():
                    photo_brightness = gr.Slider(-100, 100, value=0, step=1, label="Brightness")
                    photo_contrast = gr.Slider(-100, 100, value=0, step=1, label="Contrast")
                with gr.Row():
                    photo_saturation = gr.Slider(-100, 100, value=0, step=1, label="Saturation")
                    photo_sharpness = gr.Slider(-100, 100, value=0, step=1, label="Sharpness")
                photo_temperature = gr.Slider(-100, 100, value=0, step=1, label="Temperature",
                                              info="Negative = cooler; positive = warmer. 0 = neutral.")
                gr.Markdown("Preview before applying. Apply saves a new full-resolution image and resets the sliders. The original is kept.")
                with gr.Row():
                    photo_preview_button = gr.Button("Preview Adjustments", interactive=False)
                    photo_reset_button = gr.Button("Reset")
                    photo_apply_button = gr.Button("Apply Adjustments", variant="primary", interactive=False)
                photo_preview_image = gr.Image(label="Adjustment Preview (refresh after changes)",
                                               type="pil", format="png", image_mode="RGBA",
                                               interactive=False, visible=False, height=440)

            with gr.Accordion("Export Image", open=False):
                with gr.Row():
                    export_format = gr.Radio(choices=list(image_export.FORMATS), value="PNG", label="Format")
                    export_quality = gr.Slider(1, 100, value=95, step=1, label="JPEG / WebP quality")
                gr.Markdown("PNG is lossless. JPEG uses a white background for transparency; WebP preserves transparency with lossy compression.")
                export_button = gr.Button("Export Image", variant="primary", interactive=False)
                export_status = gr.Markdown("")
                export_file = gr.File(label="Last exported file", interactive=False, visible=False)

            with gr.Accordion("Before / After", open=False, visible=False) as comparison_panel:
                comparison_image = gr.Image(
                    label="Before / After", type="pil", format="png",
                    image_mode="RGBA", interactive=False, height=480
                )
                comparison_position = gr.Slider(
                    minimum=0, maximum=100, value=50, step=1,
                    label="Before / After split (%)",
                    info="0 = After only · 100 = Before only"
                )

            with gr.Accordion("Generation History", open=False):
                history_search = gr.Textbox(
                    label="Search history", placeholder="File name, prompt, model or seed...",
                    max_lines=1
                )
                with gr.Row():
                    history_mode_filter = gr.Dropdown(
                        label="Mode", choices=[history_filters.ALL_MODES],
                        value=history_filters.ALL_MODES, min_width=140
                    )
                    history_model_filter = gr.Dropdown(
                        label="Model", choices=[history_filters.ALL_MODELS],
                        value=history_filters.ALL_MODELS, min_width=140
                    )
                    history_sort = gr.Dropdown(
                        label="Sort by", choices=list(history_filters.SORTS),
                        value=history_filters.SORTS[0], min_width=140
                    )
                with gr.Row():
                    history_apply = gr.Button("Apply Filters", variant="primary")
                    history_reset = gr.Button("Reset Filters")
                with gr.Row():
                    history_prev = gr.Button("Previous")
                    history_refresh = gr.Button("Refresh History")
                    history_next = gr.Button("Next")
                history_page_label = gr.Markdown("Loading history...")
                history_gallery = gr.Gallery(
                    label="Saved images", columns=4, rows=3, height=440,
                    type="pil", interactive=False, allow_preview=True
                )
                history_details = gr.Textbox(label="Saved Details", lines=8, interactive=False)
                with gr.Row():
                    history_open = gr.Button("Open as Generated Image")
                    history_restore = gr.Button("Restore Saved Settings")
                    history_delete = gr.Button("Delete Selected Image", variant="stop")
                history_status = gr.Markdown("Select a thumbnail to view its saved details.")
                with gr.Column(visible=False) as history_delete_confirm_panel:
                    history_delete_message = gr.Textbox(label="Confirm permanent deletion", interactive=False)
                    with gr.Row():
                        history_delete_confirm = gr.Button("Delete Permanently", variant="stop")
                        history_delete_cancel = gr.Button("Cancel")

            with gr.Accordion("Generation Report", open=False):
                with gr.Row():
                    report_period = gr.Dropdown(
                        label="Period", choices=list(generation_report.PERIODS),
                        value="All time", min_width=140
                    )
                    report_mode = gr.Dropdown(
                        label="Mode", choices=[history_filters.ALL_MODES,
                            TEXT_TO_IMAGE, IMAGE_TO_IMAGE, INPAINTING, "Replace Background",
                            "Upscaling", "AI Upscaling", "Photo Adjustments",
                            history_filters.UNKNOWN_MODE],
                        value=history_filters.ALL_MODES, min_width=140
                    )
                    report_group = gr.Dropdown(
                        label="Activity by", choices=list(generation_report.GROUPS),
                        value="Day", min_width=140
                    )
                report_refresh = gr.Button("Refresh Report", variant="primary")
                report_html = gr.HTML(
                    value="<p>Refresh Report to analyse your saved images.</p>"
                )
                with gr.Row():
                    report_format = gr.Radio(
                        choices=list(generation_report.FORMATS), value="CSV",
                        label="Report format"
                    )
                    report_export = gr.Button("Export Displayed Report")
                report_file = gr.File(label="Download report", interactive=False, visible=False)
                report_status = gr.Markdown("Reports are produced locally from saved outputs.")

    progress_timer = gr.Timer(0.5)
    progress_timer.tick(fn=render_progress, outputs=progress_display,
                        queue=False, show_progress="hidden")

    comparison_position.input(
        fn=render_comparison, inputs=[comparison_pair, comparison_position],
        outputs=comparison_image, queue=True, trigger_mode="always_last",
        show_progress="hidden", concurrency_id="comparison", concurrency_limit=1
    )

    send_img.click(
        fn=send_to_img2img, inputs=latest_result,
        outputs=[generation_mode, source_panel, source_image, mask_panel],
        concurrency_id="gpu", concurrency_limit=1, trigger_mode="once",
        show_progress="hidden"
    )
    send_mask.click(
        fn=send_to_inpainting, inputs=latest_result,
        outputs=[generation_mode, source_panel, source_image, mask_panel, mask_editor],
        concurrency_id="gpu", concurrency_limit=1, trigger_mode="once",
        show_progress="hidden"
    )

    # Programmatic transfers already set visibility in the same response.
    generation_mode.input(
        fn=update_generation_mode,
        inputs=generation_mode,
        outputs=[source_panel, source_image, mask_panel],
        queue=False,
        show_progress="hidden"
    )

    model_name.input(
        fn=recommended_model_settings, inputs=model_name,
        outputs=[steps, guidance_scale],
        queue=False, show_progress="hidden"
    )

    # Capture the inputs first, then lock controls without remounting images.
    locked_controls = [generation_mode, generate_button, unload_button,
                       model_name, memory_mode, prompt, negative_prompt,
                       width, height, steps, guidance_scale, seed, strength,
                       auto_bg, auto_person, invert_mask, clear_mask,
                       background_type, background_color_top, background_color_bottom,
                       replace_button, mask_expansion, mask_blur, preview_target, preview_full_size, preview_button, comparison_position, history_prev, history_refresh, history_next, history_open, history_restore, history_delete, history_delete_confirm, history_delete_cancel,
                       history_search, history_mode_filter, history_model_filter, history_sort, history_apply, history_reset, upscale_factor, upscale_sharpness, ai_model, ai_tile, ai_gpu,
                       photo_brightness, photo_contrast, photo_saturation, photo_sharpness, photo_temperature, photo_reset_button,
                       preset_choice, preset_name, preset_save, preset_load, preset_update, preset_refresh, preset_delete, preset_confirm, preset_cancel,
                       startup_include_prompts, startup_save, startup_load, startup_reset,
                       report_period, report_mode, report_group, report_refresh, report_format, report_export,
                       export_format, export_quality, export_button,
                       photo_preview_button, photo_apply_button, ai_button, upscale_button, send_img, send_mask]
    assert len(locked_controls) == LOCKED_CONTROL_COUNT
    locked_outputs = [generation_request, *locked_controls, stop_button, lock_marker]
    result_locked_outputs = [*locked_outputs, output_info]
    unlock_outputs = [*locked_outputs, upscale_preview, ai_preview, photo_preview_image]
    photo_sliders = [photo_brightness, photo_contrast, photo_saturation, photo_sharpness, photo_temperature]

    photo_preview_button.click(
        fn=preview_photo_adjustments, inputs=[latest_result, *photo_sliders],
        outputs=photo_preview_image, concurrency_id="gpu", concurrency_limit=1,
        trigger_mode="once", show_progress="minimal"
    )
    photo_reset_button.click(
        fn=reset_photo_controls, outputs=[*photo_sliders, photo_preview_image],
        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden"
    )

    upscale_factor.input(
        fn=upscale_controls, inputs=[latest_result, upscale_factor, generation_request],
        outputs=[upscale_button, upscale_preview], queue=False, show_progress="hidden"
    )

    report_refresh.click(fn=refresh_generation_report,
                         inputs=[report_period, report_mode, report_group],
                         outputs=[report_snapshot, report_html, report_mode, report_file, report_status],
                         concurrency_id="gpu", concurrency_limit=1,
                         show_progress="minimal", trigger_mode="once")
    report_export.click(fn=export_generation_report,
                        inputs=[report_snapshot, report_format],
                        outputs=[report_file, report_status],
                        concurrency_id="gpu", concurrency_limit=1,
                        show_progress="minimal", trigger_mode="once")

    preset_fields = [generation_mode, model_name, memory_mode, prompt, negative_prompt,
                     width, height, steps, guidance_scale, seed, strength, mask_expansion, mask_blur]
    startup_fields = [*preset_fields, upscale_factor, upscale_sharpness,
                      ai_model, ai_tile, ai_gpu, export_format, export_quality]
    startup_outputs = [*startup_fields, source_panel, source_image, mask_panel,
                       upscale_button, upscale_preview, startup_include_prompts, startup_status]
    demo.load(fn=load_startup_preferences, inputs=latest_result, outputs=startup_outputs,
              concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    startup_save.click(fn=save_startup_preferences,
                       inputs=[startup_include_prompts, *startup_fields], outputs=startup_status,
                       concurrency_id="gpu", concurrency_limit=1, show_progress="hidden", trigger_mode="once")
    startup_load.click(fn=load_startup_preferences, inputs=latest_result, outputs=startup_outputs,
                       concurrency_id="gpu", concurrency_limit=1, show_progress="hidden", trigger_mode="once")
    startup_reset.click(fn=reset_startup_preferences, inputs=latest_result, outputs=startup_outputs,
                        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden", trigger_mode="once")

    preset_confirmation_outputs = [preset_delete_pending, preset_delete_panel, preset_delete_message]
    preset_list_outputs = [preset_choice, preset_status, *preset_confirmation_outputs]
    demo.load(fn=refresh_presets, outputs=preset_list_outputs,
              concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    preset_refresh.click(fn=refresh_presets, inputs=preset_choice, outputs=preset_list_outputs,
                         concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    preset_choice.input(fn=preset_clear_confirmation, outputs=preset_confirmation_outputs,
                        queue=False, show_progress="hidden")
    preset_save.click(fn=save_preset, inputs=[preset_name, *preset_fields],
                      outputs=[*preset_list_outputs, preset_name],
                      concurrency_id="gpu", concurrency_limit=1, trigger_mode="once", show_progress="hidden")
    preset_update.click(fn=update_preset, inputs=[preset_choice, *preset_fields],
                        outputs=preset_list_outputs,
                        concurrency_id="gpu", concurrency_limit=1, trigger_mode="once", show_progress="hidden")
    preset_load.click(fn=load_preset, inputs=preset_choice,
                      outputs=[*preset_fields, source_panel, source_image, mask_panel,
                               preset_status, *preset_confirmation_outputs],
                      concurrency_id="gpu", concurrency_limit=1, trigger_mode="once", show_progress="hidden")
    preset_delete.click(fn=request_preset_delete, inputs=preset_choice, outputs=preset_confirmation_outputs,
                        concurrency_id="gpu", concurrency_limit=1, trigger_mode="once", show_progress="hidden")
    preset_confirm.click(fn=confirm_preset_delete, inputs=[preset_choice, preset_delete_pending],
                         outputs=preset_list_outputs, concurrency_id="gpu", concurrency_limit=1,
                         trigger_mode="once", show_progress="hidden")
    preset_cancel.click(fn=preset_clear_confirmation, outputs=preset_confirmation_outputs,
                        queue=False, show_progress="hidden")

    comparison_outputs = [comparison_pair, comparison_panel, comparison_image, comparison_position]

    history_delete_outputs = [history_delete_pending, history_delete_confirm_panel, history_delete_message]
    history_page_outputs = [history_gallery, history_names, history_page, history_selected,
                            history_details, history_page_label, history_status, *history_delete_outputs]
    history_filter_inputs = [history_search, history_mode_filter, history_model_filter, history_sort]
    history_filter_outputs = [*history_page_outputs, history_active_filters, *history_filter_inputs]
    demo.load(fn=reset_history_filters, outputs=history_filter_outputs,
              concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    for event in (history_apply.click, history_refresh.click, history_search.submit):
        event(fn=apply_history_filters, inputs=history_filter_inputs,
              outputs=history_filter_outputs, concurrency_id="gpu",
              concurrency_limit=1, show_progress="hidden", trigger_mode="once")
    history_reset.click(fn=reset_history_filters, outputs=history_filter_outputs,
                        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    history_prev.click(fn=lambda page, filters: history_page_updates(page - 1, filters),
                       inputs=[history_page, history_active_filters], outputs=history_page_outputs,
                       concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    history_next.click(fn=lambda page, filters: history_page_updates(page + 1, filters),
                       inputs=[history_page, history_active_filters], outputs=history_page_outputs,
                       concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    history_gallery.select(fn=select_history, inputs=history_names,
                           outputs=[history_selected, history_details, history_status, *history_delete_outputs],
                           concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    history_delete.click(fn=request_history_delete, inputs=history_selected,
                         outputs=history_delete_outputs, concurrency_id="gpu",
                         concurrency_limit=1, trigger_mode="once", show_progress="hidden")
    history_delete_cancel.click(fn=clear_delete_confirmation, outputs=history_delete_outputs,
                                concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    history_delete_confirm.click(fn=confirm_history_delete,
                                 inputs=[history_delete_pending, history_selected, history_page, history_active_filters],
                                 outputs=history_page_outputs, concurrency_id="gpu",
                                 concurrency_limit=1, trigger_mode="once", show_progress="hidden")
    history_open.click(fn=open_history_result, inputs=[history_selected, upscale_factor],
                       outputs=[output_image, output_info, latest_result, *comparison_outputs,
                                send_img, send_mask, upscale_button, upscale_preview, ai_button, ai_preview,
                                photo_preview_button, photo_apply_button, photo_preview_image, export_button],
                       concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    history_restore.click(fn=restore_history_settings,
                          inputs=[history_selected, generation_mode, latest_result, upscale_factor],
                          outputs=[generation_mode, model_name, memory_mode, prompt, negative_prompt,
                                   width, height, steps, guidance_scale, seed, strength,
                                   mask_expansion, mask_blur, background_type,
                                   background_color_top, background_color_bottom,
                                   source_panel, source_image, mask_panel, replacement_image, history_status,
                                   upscale_factor, upscale_sharpness, upscale_button, upscale_preview,
                                   ai_model, ai_tile, ai_gpu, *photo_sliders, photo_preview_image],
                          concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")

    upscale_prepare_event = upscale_button.click(
        fn=prepare_upscale, inputs=[latest_result, upscale_factor, upscale_sharpness],
        outputs=result_locked_outputs, queue=False, trigger_mode="once", show_progress="hidden"
    )
    upscale_event = upscale_prepare_event.success(
        fn=run_upscale, inputs=generation_request,
        outputs=[output_image, output_info, latest_result, *comparison_outputs],
        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden"
    )
    upscale_event.then(
        fn=unlock_generation_controls, inputs=[latest_result, upscale_factor],
        outputs=unlock_outputs, queue=False, show_progress="hidden"
    )

    ai_prepare_event = ai_button.click(
        fn=prepare_ai_upscale, inputs=[latest_result, ai_model, ai_tile, ai_gpu],
        outputs=result_locked_outputs, queue=False, trigger_mode="once", show_progress="hidden"
    )
    ai_event = ai_prepare_event.success(
        fn=run_ai_upscale, inputs=generation_request,
        outputs=[output_image, output_info, latest_result, *comparison_outputs],
        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden"
    )
    ai_event.then(
        fn=unlock_generation_controls, inputs=[latest_result, upscale_factor],
        outputs=unlock_outputs, queue=False, show_progress="hidden"
    )

    photo_prepare_event = photo_apply_button.click(
        fn=prepare_photo_adjustments, inputs=[latest_result, *photo_sliders],
        outputs=result_locked_outputs, queue=False, trigger_mode="once", show_progress="hidden"
    )
    photo_event = photo_prepare_event.success(
        fn=run_photo_adjustments, inputs=generation_request,
        outputs=[output_image, output_info, latest_result, *comparison_outputs, *photo_sliders],
        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden"
    )
    photo_event.then(
        fn=unlock_generation_controls, inputs=[latest_result, upscale_factor],
        outputs=unlock_outputs, queue=False, show_progress="hidden"
    )

    export_prepare_event = export_button.click(
        fn=prepare_export, inputs=[latest_result, export_format, export_quality],
        outputs=locked_outputs, queue=False, trigger_mode="once", show_progress="hidden"
    )
    export_event = export_prepare_event.success(
        fn=run_export, inputs=generation_request,
        outputs=[export_file, export_status],
        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden"
    )
    export_event.then(
        fn=unlock_after_export, inputs=[latest_result, upscale_factor],
        outputs=unlock_outputs, queue=False, show_progress="hidden"
    )

    prepare_event = generate_button.click(
        fn=prepare_generation,
        inputs=[model_name, memory_mode, prompt, negative_prompt,
                width, height, steps, guidance_scale, seed,
                generation_mode, source_image, strength, mask_editor, mask_expansion, mask_blur],
        outputs=result_locked_outputs,
        queue=False,
        trigger_mode="once",
        show_progress="hidden"
    )

    generation_event = prepare_event.success(
        fn=generate_prepared,
        inputs=generation_request,
        outputs=[output_image, output_info, seed, latest_result, *comparison_outputs],
        concurrency_id="gpu",
        concurrency_limit=1,
        show_progress="hidden"
    )

    # Always unlock after generation, including errors and interruption.
    generation_event.then(
        fn=unlock_generation_controls,
        inputs=[latest_result, upscale_factor],
        outputs=unlock_outputs,
        queue=False,
        show_progress="hidden"
    )

    # Auto masking also captures the editor before freezing it. Keep GPU and
    # CPU mask actions in the same queue to avoid overlapping local jobs.
    def bind_mask_action(button, action):
        def capture(editor):
            return capture_mask_action(editor, action)
        capture_event = button.click(
            fn=capture, inputs=mask_editor, outputs=locked_outputs,
            queue=False, trigger_mode="once", show_progress="hidden"
        )
        mask_event = capture_event.success(
            fn=run_mask_action, inputs=generation_request, outputs=mask_editor,
            concurrency_id="gpu", concurrency_limit=1, show_progress="minimal"
        )
        mask_event.then(
            fn=unlock_generation_controls, inputs=[latest_result, upscale_factor], outputs=unlock_outputs,
            queue=False, show_progress="hidden"
        )

    bind_mask_action(auto_bg, "background")
    bind_mask_action(auto_person, "person")
    bind_mask_action(invert_mask, "invert")
    bind_mask_action(clear_mask, "clear")

    preview_prepare_event = preview_button.click(
        fn=prepare_mask_preview,
        inputs=[mask_editor, preview_target, width, height, mask_expansion, mask_blur, preview_full_size],
        outputs=locked_outputs, queue=False, trigger_mode="once", show_progress="hidden"
    )
    preview_event = preview_prepare_event.success(
        fn=run_mask_preview, inputs=generation_request,
        outputs=[mask_overlay_preview, mask_bw_preview, mask_preview_info],
        concurrency_id="gpu", concurrency_limit=1, show_progress="hidden"
    )
    preview_event.then(
        fn=unlock_generation_controls, inputs=[latest_result, upscale_factor],
        outputs=unlock_outputs, queue=False, show_progress="hidden"
    )

    background_type.change(
        fn=update_background_type, inputs=background_type,
        outputs=[background_color_top, background_color_bottom, replacement_image],
        queue=False, show_progress="hidden"
    )

    replacement_prepare_event = replace_button.click(
        fn=capture_background_replacement,
        inputs=[mask_editor, background_type, background_color_top,
                background_color_bottom, replacement_image, mask_expansion, mask_blur],
        outputs=result_locked_outputs, queue=False, trigger_mode="once",
        show_progress="hidden"
    )
    replacement_event = replacement_prepare_event.success(
        fn=run_background_replacement, inputs=generation_request,
        outputs=[output_image, output_info, latest_result, *comparison_outputs], concurrency_id="gpu",
        concurrency_limit=1, show_progress="hidden"
    )
    replacement_event.then(
        fn=unlock_generation_controls, inputs=[latest_result, upscale_factor], outputs=unlock_outputs,
        queue=False, show_progress="hidden"
    )

    # Unload model event
    unload_button.click(
        fn=unload_model,
        outputs=None,
        concurrency_id="gpu",
        concurrency_limit=1,
        show_progress="hidden"
    )

    stop_button.click(
        fn=stop_generation,
        outputs=None,
        queue=False,
        show_progress="hidden"
    )


if __name__ == "__main__":

    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        favicon_path=str(FAVICON_PATH) if FAVICON_PATH.is_file() else None,
        theme=STUDIO_THEME,
        js=THEME_JS,
        css=CSS
    )
