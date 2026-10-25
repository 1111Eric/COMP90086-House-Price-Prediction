import numpy as np
import argparse
import csv
import hashlib
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import PIL
from PIL import ImageOps
import torch
import transformers
from transformers import AutoImageProcessor, AutoModel

from dinov2_extract import MODEL_REVISION, load_image, read_ids
from dinov2_ridge import sha

# Extract flipped DINOv2 features and average them with original features.

ROOT = Path(__file__).resolve().parent
MODEL_ID = "facebook/dinov2-base"
FEATURE_TYPE = "0.5 * (original CLS + horizontal-flip CLS)"


# Check feature shape, data type and values.
def check_features(features, count):
    if features.shape != (count, 768):
        raise ValueError("Unexpected feature shape.")
    
    if features.dtype != np.float32:
        raise ValueError("Features must use float32.")
    
    if not np.isfinite(features).all():
        raise ValueError("Features contain non-finite values.")


def average_features(original, flipped):

    check_features(original, len(original))
    check_features(flipped, len(original))

    return (original + flipped) * np.float32(0.5)


# Convert a batch of images into CLS features.
def get_features(images, model, processor, device):
    inputs = processor(images=images, return_tensors="pt")
    inputs = inputs.to(device)

    with torch.inference_mode():
        outputs = model(**inputs)
        all_tokens = outputs.last_hidden_state
        features = all_tokens[:, 0, :]

    return features.cpu().numpy()


# Read the original features and check their image order.
def load_original(split, archive, original_dir):
    if split == "train":
        source = (ROOT / "results" / "folds.csv").read_bytes()
        count = 8000
    else:
        source = archive.read("house_dataset/test.csv")
        count = 3000

    ids = read_ids(source)
    ids_path = original_dir / f"dinov2_{split}_ids.csv"
    feature_path = original_dir / f"dinov2_{split}.npy"
    metadata_path = original_dir / f"dinov2_{split}_metadata.json"

    if len(ids) != count:
        raise ValueError(f"Expected {count} image IDs.")
    
    if read_ids(ids_path.read_bytes()) != ids:
        raise ValueError("Original image ID order mismatch.")

    original = np.load(feature_path, allow_pickle=False)
    check_features(original, count)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    source_hash = hashlib.sha256(source).hexdigest()
    feature_hash = sha(feature_path)
    expected = {"model_id": MODEL_ID,"split": split,"count": count,"is_pilot": False, "shape": [count, 768],"dtype": "float32",
        "feature_type": "last_hidden_state[:, 0, :] (CLS)",
        "source_csv_sha256": source_hash,
        "feature_sha256": feature_hash,
    }
    
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Original metadata mismatch: {key}")

    hashes = { "original_feature_sha256": feature_hash,"original_ids_sha256": sha(ids_path),"original_metadata_sha256": sha(metadata_path),
"source_csv_sha256": source_hash,}
    
    return ids, original, metadata, hashes


# Check existing or newly saved output.
def validate_output(out, split, ids, original, expected):
    metadata_path = out / f"dinov2_{split}_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Flip metadata mismatch: {key}")

    ids_path = out / f"dinov2_{split}_ids.csv"
    if read_ids(ids_path.read_bytes()) != ids:
        raise ValueError("Flip image ID order mismatch.")

    averaged_path = out / f"dinov2_{split}.npy"
    flipped_path = out / f"dinov2_{split}_flipped.npy"
    averaged = np.load(averaged_path, allow_pickle=False)
    flipped = np.load(flipped_path, allow_pickle=False)
    check_features(averaged, len(ids))
    check_features(flipped, len(ids))

    expected_average = average_features(original, flipped)

    if not np.array_equal(averaged, expected_average):
        raise ValueError("Feature averaging check failed.")
    
    if sha(averaged_path) != metadata["feature_sha256"]:
        raise ValueError("Averaged feature checksum mismatch.")
    
    if sha(flipped_path) != metadata["flipped_feature_sha256"]:
        raise ValueError("Flipped feature checksum mismatch.")

    return metadata


def save_array(path, features):
    temporary = path.with_suffix(".npy.tmp")
    with temporary.open("wb") as file:
        np.save(file, features, allow_pickle=False)
    temporary.replace(path)


def extract_split(split, archive, args, model, processor, versions):
    all_ids, all_original, original_meta, hashes = load_original(split, archive, args.original_dir)

    # Keep the model, preprocessing and environment unchanged
    revision = getattr(model.config, "_commit_hash", None)

    if original_meta["model_revision"] != revision:
        raise ValueError("Model revision mismatch.")
    
    if original_meta["processor"] != processor.to_dict():
        raise ValueError("Preprocessing mismatch.")
    
    if original_meta["versions"] != versions:
        raise ValueError("Dependency version mismatch.")

    if args.limit is not None:
        ids = all_ids[:args.limit]
        out = args.output_dir / "pilot" / f"first_{args.limit}"
    else:
        ids = all_ids
        out = args.output_dir

    original = all_original[:len(ids)]
    feature_path = out / f"dinov2_{split}.npy"
    flipped_path = out / f"dinov2_{split}_flipped.npy"
    ids_path = out / f"dinov2_{split}_ids.csv"
    metadata_path = out / f"dinov2_{split}_metadata.json"

    expected = {"model_id": MODEL_ID,"model_revision": revision,"feature_type": FEATURE_TYPE,
        "flip_operation": "EXIF correction -> RGB -> ImageOps.mirror -> original processor",
        "precision": "float32, no autocast",
        "processor": processor.to_dict(),
        "versions": versions,
        "split": split,
        "count": len(ids),
        "shape": [len(ids), 768],
        "dtype": "float32",
        "is_pilot": args.limit is not None,
    }

    expected.update(hashes)

    output_files = [feature_path, flipped_path, ids_path, metadata_path]
    existing_count = 0
    for path in output_files:
        if path.exists():
            existing_count += 1

    if existing_count > 0:
        if existing_count != len(output_files):
            raise ValueError(f"Incomplete cache in {out}.")
        
        validate_output(out, split, ids, original, expected)
        print(f"{split}: existing cache verified; skipping extraction.")
        return

    # Reproduce one original batch before extracting flipped features
    check_count = min(original_meta["batch_size"], len(all_ids))
    check_images = []

    for image_id in all_ids[:check_count]:
        image = load_image(archive, split, image_id)
        flipped_twice = ImageOps.mirror(ImageOps.mirror(image))

        if flipped_twice.tobytes() != image.tobytes():
            raise ValueError("Double-flip image check failed.")
        check_images.append(image)

    reproduced = get_features(check_images, model, processor, args.device)
    cached = all_original[:check_count]
    max_difference = float(np.max(np.abs(reproduced - cached)))

    if not np.allclose(reproduced, cached, rtol=1e-4, atol=1e-4):
        raise ValueError("Original feature reproduction check failed.")
    
    print(f"{split}: original check passed; max difference={max_difference:.8f}")

    # Extract features from horizontally flipped images
    flipped = np.empty((len(ids), 768), dtype=np.float32)
    started = time.perf_counter()

    for start in range(0, len(ids), args.batch_size):
        batch_ids = ids[start:start + args.batch_size]
        images = []
        for image_id in batch_ids:
            image = load_image(archive, split, image_id)
            flipped_image = ImageOps.mirror(image)
            images.append(flipped_image)

        batch_features = get_features(images, model, processor, args.device)
        check_features(batch_features, len(batch_ids))
        end = start + len(batch_ids)
        flipped[start:end] = batch_features
        print(f"{split}: {end}/{len(ids)}", flush=True)

    elapsed = time.perf_counter() - started
    averaged = average_features(original, flipped)

    out.mkdir(parents=True, exist_ok=True)
    save_array(feature_path, averaged)
    save_array(flipped_path, flipped)

    ids_tmp = ids_path.with_suffix(".csv.tmp")
    with ids_tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["imageid"])
        for image_id in ids:
            writer.writerow([image_id])
    ids_tmp.replace(ids_path)

    metadata = expected.copy()
    metadata.update({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "batch_size": args.batch_size,
        "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
        "extraction_seconds": elapsed,
        "original_recheck_count": check_count,
        "original_recheck_max_abs_difference": max_difference,
        "feature_sha256": sha(feature_path),
        "flipped_feature_sha256": sha(flipped_path),
    })
    metadata_tmp = metadata_path.with_suffix(".json.tmp")
    metadata_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata_tmp.replace(metadata_path)

    validate_output(out, split, ids, original, expected)
    print(f"{split}: saved and verified {averaged.shape}.")
    print(f"Time: {elapsed:.2f} seconds.")
    print(f"Output folder: {out}")


def main():
    data_zip = ROOT.parent / "data" / "comp-90086-2026.zip"
    model_cache = ROOT / ".cache" / "huggingface"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test", "all"], default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=32)


    parser.add_argument("--data-zip", type=Path, default=data_zip)
    parser.add_argument("--model-cache", type=Path, default=model_cache)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--original-dir", type=Path, default=ROOT / "results" / "dinov2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "dinov2_flip_avg")
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("Batch size must be positive.")

    if args.limit is not None and args.limit <= 0:
        parser.error("Limit must be positive.")

    args.original_dir = args.original_dir.resolve()
    args.output_dir = args.output_dir.resolve()

    if args.output_dir == args.original_dir:
        parser.error("Output must be separate from the original features.")

    if args.original_dir in args.output_dir.parents:
        parser.error("Output must not be inside the original feature folder.")

    if not args.data_zip.is_file():
        parser.error(f"Data ZIP not found: {args.data_zip}")
    if args.local_files_only and not args.model_cache.is_dir():
        parser.error(f"Model cache not found: {args.model_cache}")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")

    torch.set_num_threads(4)
    torch.manual_seed(90086)
    print("Using device:", torch.cuda.get_device_name(0) if args.device == "cuda" else args.device)

    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=args.model_cache,
        use_fast=False, local_files_only=args.local_files_only,
    )

    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=args.model_cache,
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
    
    if args.split == "all":
        splits = ["train", "test"]
    else:
        splits = [args.split]

    with zipfile.ZipFile(args.data_zip) as archive:
        for split in splits:
            extract_split(split, archive, args, model, processor, versions)


if __name__ == "__main__":
    main()
