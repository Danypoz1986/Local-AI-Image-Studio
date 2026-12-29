import gc
import time
import json
import torch
from threading import Event, Lock

from pathlib import Path
from datetime import datetime
from uuid import uuid4
from PIL import Image, ImageOps
from src.mask_refinement import expand_mask, feather_mask, validate_settings

from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    StableDiffusion3Pipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusion3Img2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionXLInpaintPipeline,
    StableDiffusion3InpaintPipeline
)


MODELS = {
    "Stable Diffusion 1.5": {
        "id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "pipeline": StableDiffusionPipeline,
        "img2img_pipeline": StableDiffusionImg2ImgPipeline,
        "inpaint_pipeline": StableDiffusionInpaintPipeline,
        "variant": None
    },
    "Stable Diffusion XL 1.0": {
        "id": "stabilityai/stable-diffusion-xl-base-1.0",
        "pipeline": StableDiffusionXLPipeline,
        "img2img_pipeline": StableDiffusionXLImg2ImgPipeline,
        "inpaint_pipeline": StableDiffusionXLInpaintPipeline,
        "variant": "fp16"
    },
    "Stable Diffusion 3.5 Medium": {
        "id": "stabilityai/stable-diffusion-3.5-medium",
        "pipeline": StableDiffusion3Pipeline,
        "img2img_pipeline": StableDiffusion3Img2ImgPipeline,
        "inpaint_pipeline": StableDiffusion3InpaintPipeline,
        "variant": None
    },
    "Stable Diffusion 3.5 Large": {
        "id": "stabilityai/stable-diffusion-3.5-large",
        "pipeline": StableDiffusion3Pipeline,
        "img2img_pipeline": StableDiffusion3Img2ImgPipeline,
        "inpaint_pipeline": StableDiffusion3InpaintPipeline,
        "variant": None,
        "bf16": True,
        "recommended_settings": (28, 3.5)
    },
    "Stable Diffusion 3.5 Large Turbo": {
        "id": "stabilityai/stable-diffusion-3.5-large-turbo",
        "pipeline": StableDiffusion3Pipeline,
        "img2img_pipeline": StableDiffusion3Img2ImgPipeline,
        "inpaint_pipeline": StableDiffusion3InpaintPipeline,
        "variant": None,
        "bf16": True,
        "recommended_settings": (4, 0.0)
    }
}


TEXT_TO_IMAGE = "Text-to-Image"
IMAGE_TO_IMAGE = "Image-to-Image"
INPAINTING = "Inpainting"

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


class ImageGenerator:

    def __init__(self):
        self.pipe = None
        self.current_model = None
        self.current_memory_mode = None
        self.current_generation_mode = None
        self.stop_event = Event()
        self.progress_lock = Lock()
        self.progress = (0, "Ready", False)
        self.active = False
        self.completed_at = None

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        print(f"GPU: {torch.cuda.get_device_name(0)}")

    def set_progress(self, percent, message, waiting=False):
        with self.progress_lock:
            if self.active and self.stop_event.is_set():
                return
            self.progress = (percent, message, waiting)
            self.completed_at = None

    def get_progress(self):
        with self.progress_lock:
            return self.progress

    def get_progress_state(self):
        with self.progress_lock:
            visible = self.active or (
                self.completed_at is not None
                and time.monotonic() - self.completed_at < 3
            )
            return (*self.progress, visible)

    def stop_generation(self):
        with self.progress_lock:
            if self.active:
                self.stop_event.set()
                self.progress = (0, "Stopping generation...", True)

    def check_stop(self, pipeline, step, timestep, callback_kwargs):
        if self.stop_event.is_set():
            raise InterruptedError("Generation stopped by user.")

        completed = step + 1
        # Diffusers exposes the actual number of timesteps after applying strength.
        total = getattr(pipeline, "num_timesteps", None) or self.total_steps
        total = max(completed, int(total))
        if completed >= total:
            self.set_progress(100, "Processing final image...", True)
        else:
            self.set_progress(int(completed * 100 / total),
                              f"Generating image — Step {completed}/{total}")
        return callback_kwargs


    def unload_model(self):

        if self.pipe is not None:
            del self.pipe

        self.pipe = None
        self.current_model = None
        self.current_memory_mode = None
        self.current_generation_mode = None

        gc.collect()
        torch.cuda.empty_cache()


    def load_model(self, model_name, memory_mode, generation_mode=TEXT_TO_IMAGE):

        if (
            self.pipe is not None
            and self.current_model == model_name
            and self.current_memory_mode == memory_mode
            and self.current_generation_mode == generation_mode
        ):
            return

        config = MODELS[model_name]
        self.validate_model_hardware(model_name)
        self.unload_model()

        pipeline_key = {
            TEXT_TO_IMAGE: "pipeline",
            IMAGE_TO_IMAGE: "img2img_pipeline",
            INPAINTING: "inpaint_pipeline"
        }[generation_mode]
        pipeline_class = config[pipeline_key]

        print(f"Loading {model_name} ({generation_mode})...")

        options = {
            "dtype": torch.bfloat16 if config.get("bf16") else torch.float16,
            "use_safetensors": True,
            "local_files_only": True
        }

        if config["variant"] is not None:
            options["variant"] = config["variant"]

        # Keep the existing memory-saving Medium configuration.
        # Large and Large Turbo use their complete BF16 pipelines, including T5.
        if config["pipeline"] is StableDiffusion3Pipeline and not config.get("bf16"):
            options["text_encoder_3"] = None
            options["tokenizer_3"] = None

        # Load the selected model
        try:
            self.pipe = pipeline_class.from_pretrained(
                config["id"],
                **options
            )
        except OSError as error:
            raise OSError(
                f"Unable to load cached model {model_name}. "
                "Check the model files and run prepare_models.bat to download or restore them. "
                f"Details: {error}"
            ) from error

        # Memory management
        if memory_mode == "Low VRAM":
            self.pipe.enable_model_cpu_offload()

        elif memory_mode == "Minimum VRAM":
            self.pipe.enable_sequential_cpu_offload()

        else:
            self.pipe = self.pipe.to("cuda")

        # Attention optimization
        if config["pipeline"] is not StableDiffusion3Pipeline:
            self.pipe.enable_attention_slicing()

        # VAE optimizations
        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

        if hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()

        self.current_model = model_name
        self.current_memory_mode = memory_mode
        self.current_generation_mode = generation_mode

        print(f"{model_name} loaded successfully!")
        print(f"Memory mode: {memory_mode}")


    @staticmethod
    def validate_model_hardware(model_name):
        config = MODELS[model_name]
        if config.get("bf16") and (
            torch.cuda.get_device_capability(0)[0] < 8
            or not torch.cuda.is_bf16_supported()
        ):
            raise ValueError(
                f"{model_name} requires native BF16 CUDA support in this studio "
                "(Ampere or newer, with a compatible PyTorch build). "
                "Choose SD 1.5, SDXL or SD 3.5 Medium on older GPUs."
            )

    def generate(
        self,
        model_name,
        memory_mode,
        prompt,
        negative_prompt="",
        width=768,
        height=768,
        steps=25,
        guidance_scale=7.5,
        seed=42,
        generation_mode=TEXT_TO_IMAGE,
        source_image=None,
        strength=0.5,
        mask_image=None,
        mask_expansion=0,
        mask_blur=0
    ):

        # Validate before loading a model or claiming GPU resources.
        self.validate_model_hardware(model_name)
        if generation_mode not in (TEXT_TO_IMAGE, IMAGE_TO_IMAGE, INPAINTING):
            raise ValueError("Invalid generation mode.")
        width, height, steps = int(width), int(height), int(steps)
        if width < 64 or height < 64 or width % 64 or height % 64:
            raise ValueError("Width and height must be positive multiples of 64.")
        if steps < 1:
            raise ValueError("Inference steps must be at least 1.")
        if generation_mode in (IMAGE_TO_IMAGE, INPAINTING):
            if source_image is None:
                raise ValueError("Please upload a source image.")
            strength = float(strength)
            if not 0.1 <= strength <= 1.0:
                raise ValueError("Denoising strength must be between 0.1 and 1.0.")
            if int(steps * strength) < 1:
                raise ValueError("Increase inference steps or denoising strength (at least one effective step is required).")

        mask_expansion, mask_blur = validate_settings(mask_expansion, mask_blur)
        if generation_mode == INPAINTING:
            if mask_image is None or mask_image.size != source_image.size:
                raise ValueError("The mask must match the source image.")
            # Use exactly the same central crop as for the original image.
            mask_image = ImageOps.fit(
                mask_image.convert("L"), (width, height),
                method=Image.Resampling.NEAREST
            ).point(lambda value: 255 if value >= 128 else 0)
            if not mask_image.getbbox():
                raise ValueError("Paint an area inside the selected output crop.")
            mask_image = expand_mask(mask_image, mask_expansion)
            if not mask_image.getbbox():
                raise ValueError("Mask contraction removed the selected area.")

        with self.progress_lock:
            if self.active:
                raise RuntimeError("A generation is already running.")
            self.stop_event.clear()
            self.active = True
            self.completed_at = None
            self.progress = (0, "Loading model...", True)
        failure = None
        try:
            result = self._generate(
                model_name, memory_mode, prompt, negative_prompt,
                width, height, steps, guidance_scale, seed,
                generation_mode, source_image, strength, mask_image,
                mask_expansion, mask_blur
            )
        except InterruptedError:
            failure = "stopped"
        except torch.cuda.OutOfMemoryError:
            failure = "oom"
        except Exception as error:
            failure = str(error)
        finally:
            if failure is not None:
                try:
                    self.unload_model()
                finally:
                    with self.progress_lock:
                        self.active = False
                        self.stop_event.clear()
                        self.progress = (0, "Generation stopped" if failure == "stopped"
                                         else "Generation failed", False)
            else:
                with self.progress_lock:
                    self.active = False
                    self.stop_event.clear()
                    self.progress = (100, "Generation completed", False)
                    self.completed_at = time.monotonic()

        if failure == "stopped":
            raise InterruptedError("Generation stopped by user.")
        if failure == "oom":
            raise RuntimeError("GPU out of memory. Reduce the resolution or select Minimum VRAM mode.")
        if failure is not None:
            raise RuntimeError(failure)
        return result

    def _generate(
        self, model_name, memory_mode, prompt, negative_prompt,
        width, height, steps, guidance_scale, seed,
        generation_mode, source_image, strength, mask_image=None,
        mask_expansion=0, mask_blur=0
    ):
        self.load_model(model_name, memory_mode, generation_mode)
        if self.stop_event.is_set():
            raise InterruptedError("Generation stopped by user.")

        is_inpaint = generation_mode == INPAINTING
        uses_source = generation_mode in (IMAGE_TO_IMAGE, INPAINTING)
        source_size = None
        self.total_steps = max(1, int(steps * strength)) if uses_source else int(steps)
        self.set_progress(0, "Preparing image..." if uses_source else "Preparing generation...", True)
        start_time = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "generator": generator,
            "callback_on_step_end": self.check_stop
        }
        if uses_source:
            # For inpainting, editor background and mask share the same pixel grid.
            original = (source_image if is_inpaint else
                        ImageOps.exif_transpose(source_image)).convert("RGB")
            source_size = list(original.size)
            # Fit to the requested dimensions without stretching; crop centrally.
            prepared = ImageOps.fit(original, (width, height), method=Image.Resampling.LANCZOS)
            kwargs.update(image=prepared, strength=strength)

            # SD 3.5 Img2Img defaults to 1024 x 1024 unless explicitly set.
            if is_inpaint or MODELS[model_name]["pipeline"] is StableDiffusion3Pipeline:
                kwargs.update(width=width, height=height)
            if is_inpaint:
                kwargs["mask_image"] = mask_image
        else:
            kwargs.update(width=width, height=height)

        if self.stop_event.is_set():
            raise InterruptedError("Generation stopped by user.")

        result = self.pipe(**kwargs)
        image = result.images[0]

        torch.cuda.synchronize()
        if self.stop_event.is_set():
            raise InterruptedError("Generation stopped by user.")

        if is_inpaint:
            if image.size != prepared.size:
                raise RuntimeError("Inpainting returned an unexpected resolution.")
            # Preserve every unpainted pixel of the prepared source, even if the
            # model slightly alters the unmasked area during denoising.
            # Feed the diffusion model a binary mask; feather only the
            # final blend, inward from its boundary, to preserve outside pixels.
            blend_mask = feather_mask(mask_image, mask_blur, inward_only=True)
            image = Image.composite(image.convert("RGB"), prepared, blend_mask)

        elapsed_time = time.perf_counter() - start_time

        peak_vram = (
            torch.cuda.max_memory_allocated() / 1024**3
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        unique_id = uuid4().hex[:8]

        filename = f"image_{timestamp}_{unique_id}"

        image_path = OUTPUT_DIR / f"{filename}.png"
        metadata_path = OUTPUT_DIR / f"{filename}.json"

        self.set_progress(100, "Saving image...", True)

        # Save generated image
        image.save(image_path)

        # Generation metadata
        metadata = {
            "generation_mode": generation_mode,
            "model": model_name,
            "model_id": MODELS[model_name]["id"],
            "memory_mode": memory_mode,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": image.width,
            "height": image.height,
            "steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "seed": int(seed),
            "generation_time_seconds": round(elapsed_time, 2),
            "peak_allocated_vram_gb": round(peak_vram, 2),
            "gpu": torch.cuda.get_device_name(0),
            "timestamp": timestamp,
            "image_path": str(image_path)
        }

        if uses_source:
            metadata.update(
                strength=strength,
                source_size=source_size,
                source_resize="center_crop",
                effective_steps=int(getattr(self.pipe, "num_timesteps", None) or self.total_steps)
            )

        if is_inpaint:
            metadata.update(
                masked_percent=round(100 * mask_image.histogram()[255] / (width * height), 2),
                mask_expansion=mask_expansion,
                mask_blur=mask_blur,
                preserve_unmasked=True
            )

        # Save metadata as JSON
        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        if self.stop_event.is_set():
            image_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            raise InterruptedError("Generation stopped by user.")

        return image, metadata
