import numpy as np
import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import PIL
from PIL import Image, ImageOps
import torch
import transformers
from transformers import AutoImageProcessor, AutoModel

# Extract and save DINOv2 features for house images.

# Set file paths
ROOT = Path(__file__).resolve().parent
DATA_ZIP = ROOT.parent / "data" / "comp-90086-2026.zip"
MODEL_CACHE = ROOT / ".cache" / "huggingface"

MODEL_ID = "facebook/dinov2-base"
MODEL_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


# Read image filenames in their original order.
def read_ids(csv_bytes):
    csv_text = csv_bytes.decode("utf-8-sig")
    table = csv.DictReader(io.StringIO(csv_text))
    image_ids = [row["imageid"] for row in table]

    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate image IDs found.")

    return image_ids


# Read one image from the ZIP archive.
def load_image(archive, split, image_id):
    image_path = f"house_dataset/{split}/{image_id}"
    image_bytes = archive.read(image_path)

    with Image.open(io.BytesIO(image_bytes)) as image:
        upright_image = ImageOps.exif_transpose(image)
        rgb_image = upright_image.convert("RGB")

    return rgb_image

# Calculate a checksum to detect file changes.
def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Check saved features before reusing them.
def validate_cache(feature_path, ids_path, meta_path, ids, expected):
    saved_ids = read_ids(ids_path.read_bytes())

    if saved_ids != ids:
        raise ValueError("Saved image IDs have a different order.")

    features = np.load(feature_path, allow_pickle=False)

    if features.shape != (len(ids), 768):
        raise ValueError("Unexpected feature shape.")

    if features.dtype != np.float32:
        raise ValueError("Expected float32 features.")

    if not np.isfinite(features).all():
        raise ValueError("Features contain non-finite values.")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    for name, expected_value in expected.items():
        if metadata.get(name) != expected_value:
            raise ValueError(f"Cache setting mismatch: {name}")

    if metadata.get("feature_sha256") != file_hash(feature_path):
        raise ValueError("Feature file checksum mismatch.")

    return metadata


# Extract and save features for either train or test images.
def extract_split(archive, split, args, model, processor, versions):

    # Read the image filenames
    if split == "train":
        source = (ROOT / "results" / "folds.csv").read_bytes()
        expected_count = 8000
    else:
        source = archive.read("house_dataset/test.csv")
        expected_count = 3000

    image_ids = read_ids(source)

    if len(image_ids) != expected_count:
        raise ValueError(f"Expected {expected_count} {split} images.")


    if args.limit is not None:
        image_ids = image_ids[:args.limit]

    # Set output paths
    output_folder = ROOT / "results" / "dinov2"

    if args.limit is not None:
        output_folder = output_folder / "pilot" / f"first_{args.limit}"

    output_folder.mkdir(parents=True, exist_ok=True)

    feature_path = output_folder / f"dinov2_{split}.npy"
    ids_path = output_folder / f"dinov2_{split}_ids.csv"
    metadata_path = output_folder / f"dinov2_{split}_metadata.json"

    # Record how these features are produced
    settings = {
        "model_id": MODEL_ID,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "feature_type": "last_hidden_state[:, 0, :] (CLS)",
        "precision": "float32, no autocast",
        "split": split,
        "count": len(image_ids),
        "is_pilot": args.limit is not None,
        "source_csv_sha256": hashlib.sha256(source).hexdigest(),
        "processor": processor.to_dict(),
        "versions": versions,
    }

    output_files = [feature_path, ids_path, metadata_path]

    if any(path.exists() for path in output_files):
        if not all(path.exists() for path in output_files):
            raise ValueError(f"Incomplete cache in {output_folder}.")

        validate_cache(
            feature_path, ids_path, metadata_path, image_ids, settings
        )
        print(f"{split}: existing features verified; skipping extraction.")
        return

    number_of_images = len(image_ids)
    all_features = np.empty((number_of_images, 768), dtype=np.float32)

    print(f"{split}: extracting {number_of_images} images...")
    start_time = time.perf_counter()

    # Process images in batches
    with torch.inference_mode():
        for start in range(0, number_of_images, args.batch_size):
            batch_ids = image_ids[start:start + args.batch_size]

            images = []
            for image_id in batch_ids:
                image = load_image(archive, split, image_id)
                images.append(image)

            inputs = processor(images=images, return_tensors="pt")
            inputs = inputs.to(args.device)

            outputs = model(**inputs)
            all_tokens = outputs.last_hidden_state
            batch_features = all_tokens[:, 0, :]
            batch_features = batch_features.cpu().numpy()

            if batch_features.shape != (len(batch_ids), 768):
                raise ValueError("Unexpected batch feature shape.")

            if not np.isfinite(batch_features).all():
                raise ValueError("Batch features contain non-finite values.")

            end = start + len(batch_ids)
            all_features[start:end] = batch_features

            print(f"{split}: {end}/{number_of_images}", flush=True)

    elapsed = time.perf_counter() - start_time

    # Record the extraction details
    metadata = settings.copy()
    metadata.update({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "shape": list(all_features.shape),
        "dtype": str(all_features.dtype),
        "batch_size": args.batch_size,
        "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
        "extraction_seconds": elapsed,
        "images_per_second": number_of_images / elapsed,
    })


    feature_tmp = feature_path.with_suffix(".npy.tmp")
    ids_tmp = ids_path.with_suffix(".csv.tmp")
    metadata_tmp = metadata_path.with_suffix(".json.tmp")

    with feature_tmp.open("wb") as file:
        np.save(file, all_features, allow_pickle=False)

    with ids_tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["imageid"])

        for image_id in image_ids:
            writer.writerow([image_id])

    metadata["feature_sha256"] = file_hash(feature_tmp)

    metadata_text = json.dumps(metadata, indent=2)
    metadata_tmp.write_text(metadata_text, encoding="utf-8")

    feature_tmp.replace(feature_path)
    ids_tmp.replace(ids_path)
    metadata_tmp.replace(metadata_path)

    # Check the saved files
    validate_cache(
        feature_path, ids_path, metadata_path, image_ids, settings
    )

    print(f"{split}: saved and verified {all_features.shape}.")
    print(f"Time: {elapsed:.2f} seconds.")
    print(f"Output folder: {output_folder}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--limit", type=int, help="Use only the first N images.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-zip", type=Path, default=DATA_ZIP)
    parser.add_argument("--model-cache", type=Path, default=MODEL_CACHE)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--local-files-only", action="store_true",
                        help="Require the pinned model revision to exist in the local cache.")
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    if not args.data_zip.is_file():
        parser.error(f"Data ZIP not found: {args.data_zip}")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")

    torch.set_num_threads(4)
    torch.manual_seed(90086)

    print("Using device:", torch.cuda.get_device_name(0) if args.device == "cuda" else args.device)

    # Load the same processor and model as the single-image script
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=args.model_cache,
        use_fast=False,
        local_files_only=args.local_files_only,
    )

    model = AutoModel.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=args.model_cache,
        local_files_only=args.local_files_only,
    )

    model = model.to(args.device)
    model.eval()
    model.requires_grad_(False)

    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "Pillow": PIL.__version__,
    }

    # Choose which datasets to process
    if args.split == "all":
        splits = ["train", "test"]
    else:
        splits = [args.split]

    with zipfile.ZipFile(args.data_zip) as archive:
        for split in splits:
            extract_split(archive, split, args, model, processor, versions)


if __name__ == "__main__":
    main()
