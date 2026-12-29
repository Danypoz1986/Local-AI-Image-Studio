"""Explicit opt-in model preparation; offline inference stays unchanged."""
import argparse

MODELS = {
    "sd15": ("Stable Diffusion 1.5", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
    "sdxl": ("Stable Diffusion XL 1.0", "stabilityai/stable-diffusion-xl-base-1.0"),
    "sd35": ("Stable Diffusion 3.5 Medium", "stabilityai/stable-diffusion-3.5-medium"),
    "sd35large": ("Stable Diffusion 3.5 Large", "stabilityai/stable-diffusion-3.5-large"),
    "sd35turbo": ("Stable Diffusion 3.5 Large Turbo", "stabilityai/stable-diffusion-3.5-large-turbo"),
}


def download_options(key):
    opts = {"use_safetensors": True, "local_files_only": False, "trust_remote_code": False}
    if key == "sdxl":
        opts["variant"] = "fp16"
    if key == "sd35":
        # Match the studio's low-memory SD 3.5 configuration.
        opts.update(text_encoder_3=None, tokenizer_3=None)
    return opts


def prepare(key):
    # Import only on explicit request; no model engine or GPU is initialized.
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline, StableDiffusion3Pipeline
    pipeline = {"sd15": StableDiffusionPipeline, "sdxl": StableDiffusionXLPipeline,
                "sd35": StableDiffusion3Pipeline, "sd35large": StableDiffusion3Pipeline,
                "sd35turbo": StableDiffusion3Pipeline}[key]
    _, repo = MODELS[key]
    return pipeline.download(repo, **download_options(key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS,
                        help="sd15, sdxl, sd35 (Medium), sd35large, sd35turbo")
    args = parser.parse_args()
    title, repo = MODELS[args.model]
    print(f"Preparing {title}: {repo}")
    print("Network access and sufficient disk space are required. The model's own license applies.")
    if args.model in ("sd35large", "sd35turbo"):
        print("Experimental high-memory model: full BF16 pipeline, including T5.")
        print("Use a compatible newer GPU with native BF16 and ample system RAM and disk space.")
    try:
        path = prepare(args.model)
    except Exception as error:
        print(f"Model preparation failed: {error}")
        print("Check your connection, available disk space, Hugging Face login and model access.")
        return 1
    print(f"Model cache prepared: {path}")
    print("Start the studio and choose this model. Verify generation on your GPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
