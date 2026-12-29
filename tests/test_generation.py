
def main():
    from src.generator import ImageGenerator

    generator = ImageGenerator()

    prompt = (
        "Breathtaking cinematic alpine landscape, "
        "majestic mountains, crystal clear turquoise lake, "
        "lush green pine forests, vibrant wildflowers, "
        "dramatic golden sunset, orange and purple sky, "
        "volumetric sunlight, atmospheric mist, "
        "vivid colors, rich contrast, "
        "professional landscape photography"
    )

    negative_prompt = (
        "people, animals, buildings, vehicles, "
        "blurry, low quality, dull colors, "
        "watermark, text, distorted"
    )

    try:
        image, metadata = generator.generate(
            model_name="Stable Diffusion XL 1.0",
            memory_mode="Low VRAM",
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=768,
            height=768,
            steps=25,
            guidance_scale=7.5,
            seed=456
        )

        for key, value in metadata.items():
            print(f"{key}: {value}")

    finally:
        generator.unload_model()


if __name__ == "__main__":
    main()
