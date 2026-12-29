# Windows setup (beta)

## Prerequisites

- 64-bit Python 3.13 (development tested on 3.13.2).
- An NVIDIA GPU and compatible driver for CUDA 12.4.
- Sufficient free disk space and RAM.

## 1. Set up Python packages

Double-click `install.bat`. It creates `.venv` if missing, installs the
tested CUDA PyTorch wheels from the official [PyTorch CUDA 12.4 index](https://download.pytorch.org/whl/cu124)
and the pinned `requirements-windows.txt`, then checks imports and a real CUDA calculation.
The snapshot comes from a working Windows environment. A clean installation is
not yet verified. See the [official PyTorch version instructions](https://pytorch.org/get-started/previous-versions/).

If `.venv` exists, the default installer does not change installed packages.
It checks the environment and runs `pip check`. To explicitly repair or retry
a failed installation, run `install.bat --repair` from a terminal. This can
change packages. No user images, model caches or saved preferences are removed.

## 2. Prepare a diffusion model

Generation uses `local_files_only=True`, so missing model weights are not silently
downloaded. Use `prepare_models.bat` to choose a model, or run:

```powershell
.\.venv\Scripts\python.exe prepare_model.py sdxl
```

Choose `sd15`, `sdxl`, `sd35` (Medium), `sd35large` or `sd35turbo`. The helper asks Diffusers to cache the selected
pipeline using its public download API, matching the studio's variant and
memory-related component choices. This helper requires network access and has
not yet been verified with a clean model cache on Windows.

For a gated model, review its [model card and license](README.md#models-and-third-party-components),
request access if required, then log in using the Hugging Face CLI:

```powershell
.\.venv\Scripts\hf.exe auth login
```

Never put access tokens in the project or commit them. The default Hugging Face
cache is respected. To use a different drive, configure `HF_HOME` in the
environment before both preparing and running models (see the
[Hugging Face cache documentation](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)).
Do not change a working cache path unnecessarily; changing it may cause
duplicate downloads.

### Large / Large Turbo (experimental)

These models retain all three text encoders and run in BF16. They are much
larger than Medium; download only if you have enough disk space and suitable
hardware. The app rejects older CUDA GPUs without native BF16 support.
The GTX 1060 remains supported for the existing models. For newer GPU
architectures, the pinned cu124 PyTorch build may not support the hardware.
Advanced users can install a compatible CUDA PyTorch/torchvision pair using
the official PyTorch instructions in an existing virtual environment, then
run the preflight and `pip check`. Do not use the repair installer to preserve
a custom PyTorch build. This alternate environment is not verified.
See the [model settings and limitations](README.md#experimental-high-memory-models).

## 3. Start the application

Double-click `start.bat`. The local browser page opens automatically.
Keep the terminal open while using the app and press Ctrl+C in the terminal to stop it.
If Windows warns that the batch file is unsigned, inspect its contents and confirm
that it came from the expected project before running it.

## 4. Optional Real-ESRGAN Vulkan

The CPU upscaler does not require Real-ESRGAN. For AI upscaling, download the
official Windows portable package from [Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases).
The app looks for the native executable and model files in this order:

1. The directory explicitly specified by the environment variable `REAL_ESRGAN_HOME`.
2. The project-relative directory `tools/Real-ESRGAN/`.
3. On Windows only, `AI-Cache/Real-ESRGAN/` on the same drive as the project.

Extract the **complete** portable archive (not only the executable), keeping
the model directory. Example layout:

```text
tools/Real-ESRGAN/
    realesrgan-ncnn-vulkan.exe
    models/
        realesrgan-x4plus.param
        realesrgan-x4plus.bin
        realesrgan-x4plus-anime.param
        realesrgan-x4plus-anime.bin
```

Alternatively set a custom path for the current PowerShell session and launch from it:

```powershell
$env:REAL_ESRGAN_HOME = "E:\AI-Tools\Real-ESRGAN"
.\start.bat
```

If the executable is unavailable, the AI upscaling button is disabled and the
rest of the studio remains usable. AI upscaling uses Vulkan and independent
tile/GPU settings. Model weights and executable files are not included.

## Troubleshooting

- CUDA unavailable: run `install.bat` to check the driver/runtime and package imports.
- Out of memory: use Low VRAM or Minimum VRAM, reduce the resolution and unload unused models.
- Missing model: run `prepare_models.bat` for the chosen model; check cache path, access and free space.
- AI upscaler missing: verify the executable and both selected model files, then restart.
- Port already in use: stop the other local studio instance before restarting.
