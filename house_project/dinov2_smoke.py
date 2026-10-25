import numpy as np
import argparse
import csv
import io
import zipfile
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel
from dinov2_extract import MODEL_REVISION

# Smoke test to extract 768 DINOv2 features from one house image.

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    # Set file paths
    code_folder = Path(__file__).resolve().parent
    folds_path = code_folder / "results" / "folds.csv"
    data_zip_path = args.data_zip or code_folder.parent / "data" / "comp-90086-2026.zip"
    model_cache = args.model_cache or code_folder / ".cache" / "huggingface"
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")

    # Read the first image filename from folds.csv
    with folds_path.open(newline="", encoding="utf-8") as file:
        table = csv.DictReader(file)
        first_row = next(table)
        image_name = first_row["imageid"]

    # Read the image from the ZIP file
    with zipfile.ZipFile(data_zip_path) as archive:
        image_path_in_zip = f"house_dataset/train/{image_name}"
        image_bytes = archive.read(image_path_in_zip)

    # Correct the image orientation and convert it to three RGB channels
    with Image.open(io.BytesIO(image_bytes)) as opened_image:
        upright_image = ImageOps.exif_transpose(opened_image)
        house_image = upright_image.convert("RGB")

    print("Image name:", image_name)
    print("Image size:", house_image.size)

    print("Using device:", torch.cuda.get_device_name(0) if args.device == "cuda" else args.device)

    # Load the image processor and pretrained model
    model_name = "facebook/dinov2-base"

    processor = AutoImageProcessor.from_pretrained(
        model_name,
        revision=MODEL_REVISION,
        cache_dir=model_cache,
        use_fast=False,
        local_files_only=args.local_files_only,
    )

    model = AutoModel.from_pretrained(
        model_name,
        revision=MODEL_REVISION,
        cache_dir=model_cache,
        local_files_only=args.local_files_only,
    )

    model = model.to(args.device)
    model.eval()
    model.requires_grad_(False)

    # Resize, crop and normalize the image, then create input tensors
    inputs = processor(images=house_image, return_tensors="pt")
    inputs = inputs.to(args.device)

    # Run DINOv2 and extract the CLS features for the whole image
    with torch.inference_mode():
        outputs = model(**inputs)
        all_tokens = outputs.last_hidden_state
        image_features = all_tokens[:, 0, :]

    # Copy the features from GPU memory to CPU memory for inspection
    image_features = image_features.cpu()

    # Check the extracted features
    if tuple(image_features.shape) != (1, 768):
        raise ValueError("Unexpected feature shape.")

    if not torch.isfinite(image_features).all():
        raise ValueError("Features contain non-finite values.")

    print("Input shape:", tuple(inputs["pixel_values"].shape))
    print("Feature shape:", tuple(image_features.shape))
    print("First 8 features:", image_features[0, :8].tolist())
    print("Success: extracted 768 features from one image.")


if __name__ == "__main__":
    main()
