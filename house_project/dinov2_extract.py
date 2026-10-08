"""Cache frozen DINOv2 CLS features in the existing image order.

Pilot: python dinov2_extract.py --split train --limit 100
Full:  python dinov2_extract.py
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image, ImageOps
import PIL
import torch
import transformers
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parent
MODEL_ID = "facebook/dinov2-base"


def read_ids(csv_bytes):
    rows = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig")))
    ids = [row["imageid"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs in input CSV.")
    return ids


def load_image(archive, split, image_id):
    data = archive.read(f"house_dataset/{split}/{image_id}")
    with Image.open(io.BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def validate_cache(feature_path, ids_path, meta_path, ids, expected):
    """Never reuse a feature array solely because its filename exists."""
    with ids_path.open(newline="", encoding="utf-8") as f:
        saved_ids = [row["imageid"] for row in csv.DictReader(f)]
    if saved_ids != ids:
        raise ValueError(f"Image ID order mismatch: {ids_path}")
    features = np.load(feature_path, allow_pickle=False)
    if features.shape != (len(ids), 768) or features.dtype != np.float32:
        raise ValueError(f"Unexpected feature shape or dtype: {feature_path}")
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite features: {feature_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Cache setting mismatch ({key}): {meta_path}")
    if meta.get("feature_sha256") != hashlib.sha256(feature_path.read_bytes()).hexdigest():
        raise ValueError(f"Feature file checksum mismatch: {feature_path}")
    return meta


def extract_split(archive, split, args, model, processor, versions):
    source = ((ROOT / "results" / "folds.csv").read_bytes() if split == "train"
              else archive.read("house_dataset/test.csv"))
    all_ids = read_ids(source)
    expected_count = 8000 if split == "train" else 3000
    if len(all_ids) != expected_count:
        raise ValueError(f"Expected {expected_count} {split} images, got {len(all_ids)}.")
    ids = all_ids[:args.limit] if args.limit else all_ids

    # Pilot features have their own directory and cannot be mistaken for full data.
    out = ROOT / "results" / "dinov2"
    if args.limit:
        out = out / "pilot" / f"first_{args.limit}"
    out.mkdir(parents=True, exist_ok=True)
    feature_path = out / f"dinov2_{split}.npy"
    ids_path = out / f"dinov2_{split}_ids.csv"
    meta_path = out / f"dinov2_{split}_metadata.json"

    expected = {
        "model_id": MODEL_ID,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "feature_type": "last_hidden_state[:, 0, :] (CLS)",
        "precision": "float32, no autocast",
        "split": split,
        "count": len(ids),
        "is_pilot": args.limit is not None,
        "source_csv_sha256": hashlib.sha256(source).hexdigest(),
        "processor": processor.to_dict(),
        "versions": versions,
    }
    files = [feature_path, ids_path, meta_path]
    if any(path.exists() for path in files):
        if not all(path.exists() for path in files):
            raise ValueError(f"Incomplete cache in {out}. Check these files before retrying: {files}")
        meta = validate_cache(*files, ids, expected)
        print(f"{split}: verified existing cache {tuple(meta['shape'])}; skipping.", flush=True)
        return

    features = np.empty((len(ids), 768), dtype=np.float32)
    print(f"{split}: extracting {len(ids)} images, batch size {args.batch_size}...", flush=True)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(ids), args.batch_size):
            batch_ids = ids[start:start + args.batch_size]
            images = [load_image(archive, split, image_id) for image_id in batch_ids]
            inputs = processor(images=images, return_tensors="pt").to("cuda")
            batch_features = model(**inputs).last_hidden_state[:, 0, :].cpu().numpy()
            if batch_features.shape != (len(batch_ids), 768) or not np.isfinite(batch_features).all():
                raise ValueError(f"Invalid features at {split} batch starting {start}.")
            end = start + len(batch_ids)
            features[start:end] = batch_features
            if start == 0 or end == len(ids) or end % (args.batch_size * 10) == 0:
                print(f"{split}: {end}/{len(ids)}", flush=True)
    elapsed = time.perf_counter() - started

    meta = {
        **expected,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(0),
        "extraction_seconds": elapsed,
        "images_per_second": len(ids) / elapsed,
    }
    # Write temporary files first; metadata is published last as the completion record.
    feature_tmp = feature_path.with_suffix(".npy.tmp")
    ids_tmp = ids_path.with_suffix(".csv.tmp")
    meta_tmp = meta_path.with_suffix(".json.tmp")
    with feature_tmp.open("wb") as f:
        np.save(f, features, allow_pickle=False)
    with ids_tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["imageid"])
        writer.writerows([image_id] for image_id in ids)
    meta["feature_sha256"] = hashlib.sha256(feature_tmp.read_bytes()).hexdigest()
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    feature_tmp.replace(feature_path)
    ids_tmp.replace(ids_path)
    meta_tmp.replace(meta_path)
    validate_cache(*files, ids, expected)
    print(f"{split}: saved and verified {features.shape}, float32, matching ID order.", flush=True)
    print(f"{split}: {elapsed:.2f} seconds ({len(ids) / elapsed:.2f} images/second).", flush=True)
    if args.limit:
        estimate = elapsed / len(ids) * 11000 / 60
        print(f"Rough 11000-image estimate: {estimate:.1f} minutes; excludes model loading/saving.", flush=True)
    print(f"Files: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--limit", type=int, help="Pilot only: first N images in each selected split.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--batch-size and --limit must be positive.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the GPU PyTorch installation first.")
    torch.set_num_threads(4)
    torch.manual_seed(90086)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Loading DINOv2 from the local smoke-test cache...", flush=True)
    cache_dir = ROOT / ".cache" / "huggingface"
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID, cache_dir=cache_dir, use_fast=False, local_files_only=True
    )
    model = AutoModel.from_pretrained(MODEL_ID, cache_dir=cache_dir, local_files_only=True)
    model = model.to("cuda").eval()
    model.requires_grad_(False)
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "numpy": np.__version__, "Pillow": PIL.__version__}
    splits = ["train", "test"] if args.split == "all" else [args.split]
    with zipfile.ZipFile(ROOT.parent / "data" / "comp-90086-2026.zip") as archive:
        for split in splits:
            extract_split(archive, split, args, model, processor, versions)


if __name__ == "__main__":
    main()
