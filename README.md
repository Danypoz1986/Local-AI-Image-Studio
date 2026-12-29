<p align="center">
  <img src="assets/studio-mark.png" width="100" alt="Local AI Image Studio logo">
</p>

<h1 align="center">Local AI Image Studio</h1>
<p align="center">Local image generation, editing and upscaling for Windows with NVIDIA CUDA.</p>

**Version:** 0.1.0-beta · **License:** MIT (project code)

Local AI Image Studio is a Python application with a Gradio interface. It combines
Stable Diffusion image generation with local editing and file management tools,
including memory-saving options for GPUs with limited dedicated VRAM.

![Local AI Image Studio — Text-to-Image with SDXL in dark mode](docs/screenshots/text-to-image.png)

*An alpine landscape generated locally with SDXL on a GTX 1060 using Low VRAM mode.*


## Features

- Text-to-Image, Image-to-Image and Inpainting with Stable Diffusion 1.5, SDXL 1.0
  and Stable Diffusion 3.5 Medium, plus experimental Large and Large Turbo.
- Manual and automatic person/background masks, edge expansion, blur and mask preview.
- Non-generative background replacement with colors, gradients, custom images
  or transparency.
- CPU Lanczos scaling and optional Real-ESRGAN Vulkan 4x AI upscaling.
- Photo adjustments, preview, before/after comparison and PNG, JPEG, WebP export.
- Image history with search, filters, sorting, saved settings and confirmed deletion.
- Named generation presets, startup preferences, light/dark/system themes.
- Generation reports with statistics, CSV, JSON and searchable PDF export.
- Local browser UI, generation progress, stop controls and model unloading.

## Requirements

The development environment was verified on Windows with Python 3.13.2 (64-bit),
an NVIDIA GeForce GTX 1060 with 6 GiB VRAM, PyTorch 2.6.0+cu124 (CUDA runtime 12.4)
and Gradio 6.34.0. Other systems and GPU architectures have not been verified.
The application currently requires NVIDIA CUDA to start, including when using CPU tools.
Use a compatible NVIDIA driver, sufficient system RAM and free storage for models
and outputs. Model downloads may require several gigabytes or more.

## Quick start (Windows)

1. Download or clone this project and extract it into a writable directory.
2. Run `install.bat`. The script creates an isolated Python environment on a fresh
   checkout. If `.venv` already exists, it checks that environment without reinstalling.
3. Run `prepare_models.bat` and choose one model to download. Review its model card
   and accept any required model conditions first. This step uses the existing
   Hugging Face cache; no model weights are bundled in the repo.
4. Run `start.bat`. The browser opens at `http://127.0.0.1:7860`.
5. Enter a prompt, select the prepared model and start with **Low VRAM** mode
   and a modest resolution (e.g. 512 x 512).

For details, CUDA package installation, cache paths, optional Real-ESRGAN and
troubleshooting, see [INSTALL-WINDOWS.md](INSTALL-WINDOWS.md).

The generation pipeline deliberately uses cached model files only. After the
required model is cached, generation does not need a remote inference API.
Preparing models, package installation and the first automatic mask may require
internet access. Gradio basic analytics are disabled. The server is configured
for localhost, without a public share link or multi-user authentication.
Do not expose it directly to the internet.

## Screenshots

### Image-to-Image

Transform an existing winter landscape into a summer scene while retaining a similar composition.

![Winter source image and summer Image-to-Image result](docs/screenshots/image-to-image.png)

### Inpainting

Paint a mask to regenerate a selected region. The example modifies the lakeshore while preserving the surrounding scene.

![Inpainting mask and edited lakeshore](docs/screenshots/inpainting.png)

### Photo adjustments and Before / After

Compare the original and the edited image with the adjustable split.

![Color and black-and-white Before / After comparison](docs/screenshots/before-after.png)

### Generation report

Review saved outputs, processing times, model usage and activity over time.
Historical allocation values exceeding the current GPU capacity are explicitly flagged.

![Generation Report statistics and activity charts](docs/screenshots/generation-report.png)

### Light theme

The interface supports light, dark and system themes.

![Local AI Image Studio — light theme](docs/screenshots/light-theme.png)

## Models and third-party components

| Model | Source and applicable terms |
|---|---|
| Stable Diffusion 1.5 | [Model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| Stable Diffusion XL 1.0 | [Model card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| Stable Diffusion 3.5 Medium | [Model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) |
| Stable Diffusion 3.5 Large (experimental) | [Model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) |
| Stable Diffusion 3.5 Large Turbo (experimental) | [Model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-turbo) |
| Real-ESRGAN (optional) | [Official project and portable releases](https://github.com/xinntao/Real-ESRGAN) |
| Automatic masking | [rembg](https://github.com/danielgatis/rembg) |

The project's MIT license applies to its original code and documentation, not
to downloaded model weights, executables or third-party libraries. Review the
applicable terms for each model and component before using or distributing it.
See [THIRD-PARTY.md](THIRD-PARTY.md).

### Experimental high-memory models

Large and Large Turbo are optional and have **not** been run on the development GPU.
The studio uses their complete BF16 pipelines (including T5), not quantized weights.
A CUDA GPU with native BF16 support (Ampere or newer) and a compatible PyTorch
build is required. They are intentionally rejected on the GTX 1060.
Plan for tens of gigabytes of free disk space per model, abundant system RAM
and high VRAM. A 24 GiB GPU with offloading is a starting point for testing,
not a verified minimum; Full GPU mode may require substantially more.
New GPU architectures may require a different CUDA-enabled PyTorch build.

| Model | Suggested Text-to-Image steps | Guidance |
|---|---:|---:|
| SD 3.5 Large | 28 | 3.5 |
| SD 3.5 Large Turbo | 4 | 0.0 |

Selecting either model manually sets its recommended steps and guidance.
These remain editable; saved presets and startup settings keep their saved values.
When switching back to another model, review the steps and guidance again.
Turbo normally does not use a negative prompt at guidance 0.0.
Image-to-Image and Inpainting use the corresponding SD3 Diffusers pipelines;
their behavior with these checkpoints is experimental, particularly for Turbo
at low denoising strengths. No performance or memory benchmarks are claimed.

Download only the model you intend to use via `prepare_models.bat`.
See [Diffusers SD3 memory optimization](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_3)
and the model cards above for upstream details.

## Local data

| Directory | Contents |
|---|---|
| `outputs/` | Generated and edited PNGs and JSON metadata, including prompts |
| `exports/` | Separate PNG, JPEG and WebP exports |
| `reports/` | Exported CSV, JSON and PDF reports |
| `presets/` | Named generation settings |
| `settings/` | Explicitly saved startup preferences |
| `.cache/` | Local mask-model cache |
| `tools/Real-ESRGAN/` | Optional external upscaler |

These directories are excluded from Git. Source images and masks are not stored
in startup settings. The history deletion feature permanently deletes the selected
saved image and its associated metadata when confirmed. Reports describe currently
saved output files, not a complete historical audit log. Back up files you want to keep.

## Development and testing

Run CPU-only regression tests (no external models or real GPU needed):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the opt-in GPU smoke test after preparing SDXL:

```powershell
.\.venv\Scripts\python.exe -m tests.test_generation
```

The offline regression suite contains 18 tests covering image processing, history,
report exports, settings, presets, model preparation and simulated model loading.
It does not download weights or benchmark real GPU inference.

The smoke test generates and saves a real image into `outputs/`. It requires
CUDA, a cached SDXL model and sufficient memory. See [RELEASE-CHECKLIST.md](RELEASE-CHECKLIST.md)
for release validation status.

## Known limitations

- Windows/NVIDIA CUDA is the verified platform; there is no CPU-only startup mode.
- Low VRAM and Minimum VRAM offload models to system memory and may be slow.
- SD 3.5 Medium runs with its third text encoder disabled to reduce memory use.
- Large and Large Turbo have offline configuration tests only; real downloads, GPU inference and memory requirements remain unverified.
- Image-to-Image centrally crops sources to the selected output dimensions.
- AI upscaling requires a separate compatible Vulkan executable and model files.
- Incomplete metadata in older images remains unknown rather than being fabricated.
- A recorded PyTorch allocation peak above the current GPU capacity is flagged.
  It is not a measurement of physical dedicated VRAM usage.
- Fresh-install and hardware coverage still need validation before claiming wider compatibility.

## Author and license

Daniel Pozzoli — personal software development portfolio project.

MIT for original project code and documentation. See [LICENSE](LICENSE).
