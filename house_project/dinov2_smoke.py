"""Extract one house image's DINOv2 CLS feature, without changing results."""

import csv
import io
from pathlib import Path
import zipfile

from PIL import Image, ImageOps
import torch
from transformers import AutoImageProcessor, AutoModel


def main():
    root = Path(__file__).resolve().parent
    model_id = "facebook/dinov2-base"
    cache_dir = root / ".cache" / "huggingface"

    # Use the same image order as the existing validation folds.
    with (root / "results" / "folds.csv").open(newline="", encoding="utf-8") as f:
        image_id = next(csv.DictReader(f))["imageid"]
    with zipfile.ZipFile(root.parent / "data" / "comp-90086-2026.zip") as archive:
        image_bytes = archive.read(f"house_dataset/train/{image_id}")
    with Image.open(io.BytesIO(image_bytes)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the GPU PyTorch installation first.")
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Image:", image_id, image.size, flush=True)
    print("Loading model (first run downloads the weights)...", flush=True)

    processor = AutoImageProcessor.from_pretrained(
        model_id, cache_dir=cache_dir, use_fast=False
    )
    model = AutoModel.from_pretrained(model_id, cache_dir=cache_dir)
    model = model.to(device).eval()
    model.requires_grad_(False)

    # The model's processor performs resize, crop and normalization.
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        # Token zero is the global image representation, called the CLS token.
        features = outputs.last_hidden_state[:, 0, :].cpu()

    assert tuple(features.shape) == (1, 768), features.shape
    assert torch.isfinite(features).all(), "Features contain non-finite values."
    print("Input shape:", tuple(inputs["pixel_values"].shape))
    print("Feature shape:", tuple(features.shape))
    print("First 8 values:", features[0, :8].tolist())
    print("Success: extracted one 768-dimensional feature vector.")


if __name__ == "__main__":
    main()
