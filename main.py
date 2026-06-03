from pathlib import Path
from datetime import datetime

import torch
from diffusers import StableDiffusionPipeline


MODEL_ID = "runwayml/stable-diffusion-v1-5"


def get_device():
    # Apple Silicon
    if torch.backends.mps.is_available():
        return "mps"

    # NVIDIA
    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def load_model(device):
    print("Loading model...")

    if device == "cuda":
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16
        )

    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID
        )

    pipe = pipe.to(device)

    return pipe


def generate_image(pipe, prompt):
    image = pipe(
        prompt,
        num_inference_steps=20
    ).images[0]

    result_dir = Path("result")
    result_dir.mkdir(exist_ok=True)

    filename = (
        result_dir /
        f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    )

    image.save(filename)

    print(f"Saved: {filename}")


def main():
    prompt = input("Enter image description: ")

    device = get_device()

    print(f"Using device: {device}")

    pipe = load_model(device)

    generate_image(pipe, prompt)


if __name__ == "__main__":
    main()