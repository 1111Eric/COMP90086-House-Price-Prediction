import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scipy
import sklearn

from dinov2_ridge import ALPHAS, ROOT, evaluate, load_inputs, sha

FEATURE_TYPE = "0.5 * (original CLS + horizontal-flip CLS)"

# Evaluate flip-averaged features and predefined equal-weight OOF ensembles.

def read_oof(path, folds):
    frame = pd.read_csv(path)
    if not frame.imageid.equals(folds.imageid) or not np.array_equal(frame.fold, folds.fold):
        raise ValueError(f"OOF image IDs or folds mismatch: {path}")
    
    if not np.array_equal(frame.price, folds.price) or not np.isfinite(frame.prediction).all():
        raise ValueError(f"OOF labels or predictions mismatch: {path}")
    
    return frame.prediction.to_numpy(dtype=np.float64)


def load_averaged(feature_dir, folds, original, original_meta):
    meta_path = feature_dir / "dinov2_train_metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    original_dir = ROOT / "results" / "dinov2"

    expected = {"model_id": original_meta["model_id"], "model_revision": original_meta["model_revision"],
        "feature_type": FEATURE_TYPE, "is_pilot": False, "split": "train", "count": 8000,
        "shape": [8000, 768], "dtype": "float32", "processor": original_meta["processor"],
        "original_feature_sha256": original_meta["feature_sha256"],
        "original_ids_sha256": sha(original_dir / "dinov2_train_ids.csv"),
        "original_metadata_sha256": sha(original_dir / "dinov2_train_metadata.json"),
        "source_csv_sha256": sha(ROOT / "results" / "folds.csv"),
    }

    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Flip feature metadata mismatch: {key}")
        
    ids = pd.read_csv(feature_dir / "dinov2_train_ids.csv")

    if not ids.imageid.equals(folds.imageid):
        raise ValueError("Averaged feature row order does not match folds.csv.")
    
    x = np.load(feature_dir / "dinov2_train.npy", allow_pickle=False)
    flipped = np.load(feature_dir / "dinov2_train_flipped.npy", allow_pickle=False)

    for array in [x, flipped]:
        if array.shape != (8000, 768) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("Invalid averaged or flipped feature array.")
        
    if not np.array_equal(x, (original + flipped) * np.float32(0.5)):
        raise ValueError("Feature averaging identity failed.")
    
    if sha(feature_dir / "dinov2_train.npy") != metadata["feature_sha256"]:
        raise ValueError("Averaged feature checksum mismatch.")
    
    if sha(feature_dir / "dinov2_train_flipped.npy") != metadata["flipped_feature_sha256"]:
        raise ValueError("Flipped feature checksum mismatch.")
    
    return x, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "results" / "dinov2_flip_avg")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")

    args = parser.parse_args()
    folds, original, original_meta, baselines = load_inputs()
    x, metadata = load_averaged(args.feature_dir, folds, original, original_meta)

    baseline_dir = ROOT / "results" / "dinov2"
    baseline_summary = json.loads((baseline_dir / "ridge_summary.json").read_text(encoding="utf-8"))

    versions = {"numpy": np.__version__, "pandas": pd.__version__,"scipy": scipy.__version__, "scikit-learn": sklearn.__version__}

    if versions != baseline_summary["versions"]:
        raise ValueError("Use the original Ridge environment to keep this comparison controlled.")
    
    for name, digest in baseline_summary["output_sha256"].items():
        if sha(baseline_dir / name) != digest:
            raise ValueError(f"Original Ridge artifact checksum mismatch: {name}")
        
    original_pred = read_oof(baseline_dir / "ridge_oof.csv", folds)
    resnet_pred = read_oof(ROOT / "results" / "ridge_oof.csv", folds)
    y = folds.price.to_numpy(dtype=np.float64)
    original_mse = float(np.mean((y - original_pred) ** 2))

    if not np.isclose(original_mse, baseline_summary["oof_mse"], rtol=0, atol=1e-7):
        raise ValueError("Original DINOv2 MSE does not match its saved summary.")
    
    print("Flip-average cache, baseline OOF and same-environment checks passed.", flush=True)
    if args.check_only:
        return

    if args.output_dir is not None:
        out = args.output_dir.resolve()
    else:
        out = args.feature_dir.resolve()

    baseline = baseline_dir.resolve()

    if out == baseline or baseline in out.parents:
        raise ValueError("Evaluation output must be separate from the original DINOv2 results.")
    
    names = ["ridge_oof.csv", "ridge_fold_results.csv", "ridge_summary.json","ensemble_oof.csv", "comparison_folds.csv", "comparison_summary.json"]

    for name in names:
        if (out / name).exists():
            raise SystemExit("Evaluation files exist; use a new output directory.")
    
    started = time.perf_counter()
    flip_pred, fold_results = evaluate(folds, x)

    predictions = {"resnet50_ridge": resnet_pred, "dinov2_original_ridge": original_pred, "dinov2_flip_avg_ridge": flip_pred}

    pairs = [("ensemble_resnet_original", "resnet50_ridge", "dinov2_original_ridge"),("ensemble_resnet_flip_avg", "resnet50_ridge", "dinov2_flip_avg_ridge"),
    ("ensemble_original_flip_avg", "dinov2_original_ridge", "dinov2_flip_avg_ridge"),]

    correlations = {}
    for name, first, second in pairs:

        predictions[name] = (predictions[first] + predictions[second]) * 0.5
        correlations[name] = float(np.corrcoef(y - predictions[first], y - predictions[second])[0, 1])

    scores = {}

    for name, pred in predictions.items():
        errors = y - pred
        scores[name] = float(np.mean(errors ** 2))
    
    comparison_rows = []

    for fold in range(5):
        valid = folds.fold.to_numpy() == fold
        row = {"fold": fold, "n_valid": int(valid.sum())}

        for name, pred in predictions.items():
            errors = y[valid] - pred[valid]
            row[name] = float(np.mean(errors ** 2))

        comparison_rows.append(row)

    protocol = {"outer_folds": 5, "inner_folds": 3, "inner_cv": "GroupKFold(shuffle=False)","alphas": ALPHAS, "pipeline": "StandardScaler -> Ridge(solver=auto)",
                "alphas_scope": "Newly fitted flip-average Ridge only; historical models may use different grids.",
                "target": "original price in thousand USD", "mse_units": "(thousand USD)^2",
                "versions": versions}
    
    ridge_summary = {**protocol, "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": metadata["model_id"], "model_revision": metadata["model_revision"],
        "feature_type": FEATURE_TYPE, "feature_shape": list(x.shape),
        "oof_mse": scores["dinov2_flip_avg_ridge"],
        "fold_mse_sd": float(np.std([r["mse"] for r in fold_results], ddof=1)),
        "fold_alphas": [r["alpha"] for r in fold_results], "original_dinov2_oof_mse": original_mse,
        "improvement_vs_original_percent": 100 * (1 - scores["dinov2_flip_avg_ridge"] / original_mse),
        "evaluation_seconds": time.perf_counter() - started,
        "input_sha256": {"folds.csv": sha(ROOT / "results" / "folds.csv"),
                         "averaged_features": metadata["feature_sha256"],
                         "flip_metadata": sha(args.feature_dir / "dinov2_train_metadata.json"),
                         "original_dinov2_oof": sha(baseline_dir / "ridge_oof.csv"),
                         "historical_resnet_oof": sha(ROOT / "results" / "ridge_oof.csv"),
                         "ridge_evaluation_code": sha(ROOT / "dinov2_ridge.py")},
        "test_predictions_generated": False,
    }

    resnet_summary = json.loads(
        (ROOT / "results" / "ridge_summary.json").read_text(encoding="utf-8")
    )

    if "alphas" in resnet_summary:
        resnet_alphas = resnet_summary["alphas"]
    else:
        resnet_alphas = "unknown: alphas not recorded in the historical ResNet summary"

    model_alphas = {
        "resnet50_ridge": resnet_alphas,
        "dinov2_original_ridge": baseline_summary["alphas"],
        "dinov2_flip_avg_ridge": ALPHAS,
    }

    model_oof_paths = {
        "resnet50_ridge": str((ROOT / "results" / "ridge_oof.csv").resolve()),
        "dinov2_original_ridge": str((baseline_dir / "ridge_oof.csv").resolve()),
        "dinov2_flip_avg_ridge": str((out / "ridge_oof.csv").resolve()),
    }

    comparison = {
        **protocol, "created_utc": ridge_summary["created_utc"], "oof_mse": scores,
        "model_alphas": model_alphas,
        "model_oof_paths": model_oof_paths,
        "original_and_flip_same_alpha_grid": baseline_summary["alphas"] == ALPHAS,
        "improvement_vs_original_percent": {name: 100 * (1 - mse / original_mse) for name, mse in scores.items()},
        "ensemble_weights": {name: {first: 0.5, second: 0.5} for name, first, second in pairs},
        "weights_selected_from_validation_labels": False, "residual_correlations": correlations,
        "historical_resnet_sklearn_version": "1.8.0",
        "comparison_note": (
            "ResNet and original DINOv2 predictions are historical, not refitted. "
            "Flip-average Ridge is fitted using the current ALPHAS. "
            "See model_alphas and model_oof_paths for each model's grid and prediction file. "
            "The flip-average OOF path identifies the output generated by this run. "
            "All predictions use the same outer folds. "
            "When the grids differ, the original/flip comparison changes both "
            "features and the alpha search grid. "
            "This controlled ensemble experiment includes Ridge predictions only."
        ),
        "fold_mse_sd": {name: float(np.std([r[name] for r in comparison_rows], ddof=1)) for name in scores},
    }

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"imageid": folds.imageid, "fold": folds.fold, "price": y, "prediction": flip_pred}).to_csv(out / names[0], index=False)

    pd.DataFrame(fold_results).to_csv(out / names[1], index=False)
    pd.DataFrame({"imageid": folds.imageid, "fold": folds.fold, "price": y,**{name: predictions[name] for name, _, _ in pairs}}).to_csv(out / names[3], index=False)

    pd.DataFrame(comparison_rows).to_csv(out / names[4], index=False)

    ridge_summary["output_sha256"] = {name: sha(out / name) for name in names if name.endswith(".csv")}
    (out / names[2]).write_text(json.dumps(ridge_summary, indent=2), encoding="utf-8")
    (out / names[5]).write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("\nOverall OOF MSE (lower is better):", flush=True)
    
    for name, mse in scores.items():
        print(f"{name}: {mse:.6f} ({100 * (1 - mse / original_mse):+.2f}% vs original DINOv2)", flush=True)
    print(f"Saved results: {out}", flush=True)


if __name__ == "__main__":
    main()
