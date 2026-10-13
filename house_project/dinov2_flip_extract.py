"""Cache horizontal-flip CLS features and their average with original features.

python dinov2_flip_extract.py --limit 100 --data-zip PATH --model-cache PATH
python dinov2_flip_extract.py --data-zip PATH --model-cache PATH
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import PIL
from PIL import ImageOps
import torch
import transformers
from transformers import AutoImageProcessor, AutoModel

from dinov2_extract import load_image, read_ids
from dinov2_ridge import sha

ROOT = Path(__file__).resolve().parent
MODEL_ID = "facebook/dinov2-base"
FEATURE_TYPE = "0.5 * (original CLS + horizontal-flip CLS)"


def average_features(original, flipped):
    if original.shape != flipped.shape or original.dtype != np.float32 or flipped.dtype != np.float32:
        raise ValueError("Original and flipped features must have identical float32 shapes.")
    if not np.isfinite(original).all() or not np.isfinite(flipped).all():
        raise ValueError("Non-finite input features.")
    return (original + flipped) * np.float32(0.5)


def load_original(split, archive, original_dir):
    source = ((ROOT / "results" / "folds.csv").read_bytes() if split == "train"
              else archive.read("house_dataset/test.csv"))
    ids = read_ids(source)
    n = 8000 if split == "train" else 3000
    if len(ids) != n:
        raise ValueError(f"Expected {n} {split} image IDs.")
    ids_path = original_dir / f"dinov2_{split}_ids.csv"
    if read_ids(ids_path.read_bytes()) != ids:
        raise ValueError("Original feature IDs do not match the canonical CSV order.")
    path = original_dir / f"dinov2_{split}.npy"
    x = np.load(path, allow_pickle=False)
    metadata_path = original_dir / f"dinov2_{split}_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if x.shape != (n, 768) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid original feature array.")
    expected = {"model_id": MODEL_ID, "count": n, "split": split, "is_pilot": False,
                "shape": [n, 768], "dtype": "float32", "feature_sha256": sha(path),
                "source_csv_sha256": hashlib.sha256(source).hexdigest(),
                "feature_type": "last_hidden_state[:, 0, :] (CLS)"}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Original cache metadata mismatch: {key}")
    return ids, x, metadata, {
        "original_feature_sha256": sha(path), "original_ids_sha256": sha(ids_path),
        "original_metadata_sha256": sha(metadata_path),
        "source_csv_sha256": expected["source_csv_sha256"],
    }


def validate_output(out, split, ids, original, expected):
    meta_path = out / f"dinov2_{split}_metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Flip cache setting mismatch: {key}")
    if read_ids((out / f"dinov2_{split}_ids.csv").read_bytes()) != ids:
        raise ValueError("Flip cache image ID order mismatch.")
    averaged_path = out / f"dinov2_{split}.npy"
    flipped_path = out / f"dinov2_{split}_flipped.npy"
    averaged = np.load(averaged_path, allow_pickle=False)
    flipped = np.load(flipped_path, allow_pickle=False)
    if flipped.shape != (len(ids), 768) or averaged.dtype != np.float32:
        raise ValueError("Unexpected flip feature shape or dtype.")
    if not np.array_equal(averaged, average_features(original, flipped)):
        raise ValueError("Saved averaged features do not equal (original + flipped) / 2.")
    if sha(averaged_path) != metadata["feature_sha256"] or sha(flipped_path) != metadata["flipped_feature_sha256"]:
        raise ValueError("Flip feature checksum mismatch.")
    return metadata


def extract_split(split, archive, args, model, processor, versions):
    all_ids, all_original, original_meta, hashes = load_original(split, archive, args.original_dir)
    if original_meta["model_revision"] != getattr(model.config, "_commit_hash", None):
        raise ValueError("The loaded model revision differs from the original cache.")
    if original_meta["processor"] != processor.to_dict() or original_meta["versions"] != versions:
        raise ValueError("Preprocessing or extraction dependency versions differ from the original run.")
    ids = all_ids[:args.limit] if args.limit else all_ids
    original = all_original[:len(ids)]
    out = args.output_dir / "pilot" / f"first_{args.limit}" if args.limit else args.output_dir
    expected = {
        "model_id": MODEL_ID, "model_revision": original_meta["model_revision"],
        "feature_type": FEATURE_TYPE, "flip_operation": "EXIF correction -> RGB -> ImageOps.mirror -> original processor",
        "precision": "float32, no autocast", "processor": processor.to_dict(), "versions": versions,
        "split": split, "count": len(ids), "shape": [len(ids), 768], "dtype": "float32",
        "is_pilot": args.limit is not None, **hashes,
    }
    names = [f"dinov2_{split}.npy", f"dinov2_{split}_flipped.npy",
             f"dinov2_{split}_ids.csv", f"dinov2_{split}_metadata.json"]
    if any((out / name).exists() for name in names):
        if not all((out / name).exists() for name in names):
            raise ValueError(f"Incomplete flip cache in {out}; preserve and inspect it before retrying.")
        validate_output(out, split, ids, original, expected)
        print(f"{split}: verified existing flip-average cache, skipping extraction.", flush=True)
        return

    # Match the original extraction's batch shape; CUDA kernels can round differently
    # for a smaller batch even with the same float32 model and preprocessing.
    check_n = min(original_meta["batch_size"], len(all_ids))
    check_images = [load_image(archive, split, image_id) for image_id in all_ids[:check_n]]
    for image in check_images:
        if ImageOps.mirror(ImageOps.mirror(image)).tobytes() != image.tobytes():
            raise ValueError("Horizontal flip failed the double-flip pixel check.")
    with torch.inference_mode():
        inputs = processor(images=check_images, return_tensors="pt").to("cuda")
        reproduced = model(**inputs).last_hidden_state[:, 0, :].cpu().numpy()
    max_difference = float(np.max(np.abs(reproduced - all_original[:check_n])))
    if not np.allclose(reproduced, all_original[:check_n], rtol=1e-4, atol=1e-4):
        raise ValueError(f"Original-feature re-extraction differs from the cache (max difference {max_difference}).")
    print(f"{split}: original-feature compatibility passed; max difference={max_difference:.8f}", flush=True)

    flipped = np.empty((len(ids), 768), dtype=np.float32)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(ids), args.batch_size):
            batch_ids = ids[start:start + args.batch_size]
            images = [ImageOps.mirror(load_image(archive, split, image_id)) for image_id in batch_ids]
            inputs = processor(images=images, return_tensors="pt").to("cuda")
            batch = model(**inputs).last_hidden_state[:, 0, :].cpu().numpy()
            if batch.shape != (len(batch_ids), 768) or not np.isfinite(batch).all():
                raise ValueError(f"Invalid flipped features at batch {start}.")
            end = start + len(batch_ids)
            flipped[start:end] = batch
            if start == 0 or end == len(ids) or end % (args.batch_size * 10) == 0:
                print(f"{split}: {end}/{len(ids)}", flush=True)
    elapsed = time.perf_counter() - started
    averaged = average_features(original, flipped)
    out.mkdir(parents=True, exist_ok=True)
    for name, array in [(names[0], averaged), (names[1], flipped)]:
        temporary = out / (name + ".tmp")
        with temporary.open("wb") as f:
            np.save(f, array, allow_pickle=False)
        temporary.replace(out / name)
    with (out / (names[2] + ".tmp")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["imageid"])
        writer.writerows([image_id] for image_id in ids)
    (out / (names[2] + ".tmp")).replace(out / names[2])
    metadata = {
        **expected, "created_utc": datetime.now(timezone.utc).isoformat(),
        "batch_size": args.batch_size, "gpu": torch.cuda.get_device_name(0),
        "extraction_seconds": elapsed, "original_recheck_count": check_n,
        "original_recheck_max_abs_difference": max_difference,
        "feature_sha256": sha(out / names[0]), "flipped_feature_sha256": sha(out / names[1]),
    }
    (out / (names[3] + ".tmp")).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / (names[3] + ".tmp")).replace(out / names[3])
    validate_output(out, split, ids, original, expected)
    print(f"{split}: saved and verified {averaged.shape}, matching IDs and exact feature averaging.", flush=True)
    print(f"Flipped extraction: {elapsed:.2f}s; files: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test", "all"], default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-zip", type=Path, default=ROOT.parent / "data" / "comp-90086-2026.zip")
    parser.add_argument("--model-cache", type=Path, default=ROOT / ".cache" / "huggingface")
    parser.add_argument("--original-dir", type=Path, default=ROOT / "results" / "dinov2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "dinov2_flip_avg")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Batch size and limit must be positive.")
    args.original_dir = args.original_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.data_zip = args.data_zip.resolve()
    args.model_cache = args.model_cache.resolve()
    if not args.data_zip.is_file() or not args.model_cache.is_dir():
        parser.error("The supplied data archive and model cache must exist locally.")
    if args.original_dir == args.output_dir or args.original_dir in args.output_dir.parents:
        parser.error("Flip output must be separate from the original DINOv2 directory.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; use the same GPU environment as the DINOv2 baseline.")
    torch.set_num_threads(4)
    torch.manual_seed(90086)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, cache_dir=args.model_cache, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID, cache_dir=args.model_cache, local_files_only=True).to("cuda").eval()
    model.requires_grad_(False)
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "numpy": np.__version__, "Pillow": PIL.__version__}
    with zipfile.ZipFile(args.data_zip) as archive:
        for split in (["train", "test"] if args.split == "all" else [args.split]):
            extract_split(split, archive, args, model, processor, versions)


if __name__ == "__main__":
    main()
