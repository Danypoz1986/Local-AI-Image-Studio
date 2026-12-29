"""Read-only preflight: validate installed Python packages and CUDA, without models."""
import importlib
import importlib.metadata
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "torch": ("torch", "2.6.0+cu124"),
    "torchvision": ("torchvision", "0.21.0+cu124"),
    "gradio": ("gradio", "6.34.0"),
    "diffusers": ("diffusers", "0.43.0"),
    "accelerate": ("accelerate", "1.16.0"),
    "transformers": ("transformers", "5.27.1"),
    "huggingface_hub": ("huggingface_hub", "2.8.0"),
    "safetensors": ("safetensors", "0.8.0"),
    "pillow": ("PIL", "13.0.0"),
    "numpy": ("numpy", "2.5.5"),
    "onnxruntime": ("onnxruntime", "1.32.0"),
    "rembg": ("rembg", "2.0.98"),
    "reportlab": ("reportlab", "4.5.1"),
}
REQUIRED_FILES = ("app.py", "style.css", "prepare_model.py", "prepare_models.bat", "src/generator.py", "src/auto_mask.py",
                  "src/gradio_cache_fix.py", "src/mask_refinement.py",
                  "src/replace_background.py", "src/history.py", "src/history_filters.py",
                  "src/upscale.py", "src/ai_upscale.py", "src/photo_adjustments.py",
                  "src/image_export.py", "src/presets.py", "src/startup_settings.py",
                  "src/generation_report.py", "src/report_pdf.py",
                  "assets/studio-mark.png", "assets/favicon.ico")


def main():
    errors = []
    print("Python:", sys.version.split()[0], f"({struct.calcsize('P') * 8}-bit)")
    if sys.version_info[:2] != (3, 13) or struct.calcsize("P") != 8:
        errors.append("The tested configuration requires 64-bit Python 3.13.")
    for name in REQUIRED_FILES:
        if not (ROOT / name).is_file():
            errors.append(f"Missing project file: {name}")
    for distribution, (module, expected) in EXPECTED.items():
        try:
            actual = importlib.metadata.version(distribution)
            if actual != expected:
                print(f"WARNING: {distribution} {actual}; tested version {expected}")
            else:
                print(f"OK: {distribution} {actual}")
            importlib.import_module(module)
        except Exception as exc:
            errors.append(f"{distribution}: {type(exc).__name__}: {exc}")
    try:
        # A tiny real CUDA operation verifies execution, not just device enumeration.
        import torch
        print("CUDA runtime:", torch.version.cuda)
        if torch.version.cuda != "12.4":
            print("WARNING: CUDA runtime differs from the tested 12.4 build; "
                  "continued compatibility depends on the CUDA computation check.")
        if not torch.cuda.is_available():
            errors.append("CUDA unavailable. Check your NVIDIA GPU and driver.")
        else:
            props = torch.cuda.get_device_properties(0)
            print(f"GPU: {props.name} ({props.total_memory / 1024**3:.2f} GiB)")
            t = torch.ones(8, device="cuda")
            assert (t + 1).sum().item() == 16
            torch.cuda.synchronize()
            print("OK: CUDA computation")
    except Exception as exc:
        errors.append(f"CUDA check failed: {type(exc).__name__}: {exc}")
    if errors:
        print("\nProblems found:")
        for error in errors:
            print(" -", error)
        return 1
    print("\nRequired files and package imports passed. No models downloaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
