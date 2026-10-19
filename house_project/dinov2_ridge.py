import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from joblib import parallel_backend
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


# Evaluate cached DINOv2 features with the existing nested Ridge protocol.

ROOT = Path(__file__).resolve().parent
ALPHAS = [1, 10, 100,300, 500, 700, 1000, 1500, 2000, 3000, 5000,10000, 100000, 1000000]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Compare only OOF results with exactly the same rows, labels and folds.
def historical_mse(name, folds):
    path = ROOT / "results" / f"{name}_oof.csv"
    frame = pd.read_csv(path)

    if not frame.imageid.equals(folds.imageid):
        raise ValueError(f"Historical image order mismatch: {path}")

    if not np.array_equal(frame.fold, folds.fold) or not np.array_equal(frame.price, folds.price):
        raise ValueError(f"Historical labels or folds mismatch: {path}")

    
    if not np.isfinite(frame.prediction).all():
        raise ValueError(f"Non-finite historical predictions: {path}")
    
    return float(np.mean((frame.price.to_numpy() - frame.prediction.to_numpy()) ** 2))


def load_inputs():
    folds_path = ROOT / "results" / "folds.csv"
    folds = pd.read_csv(folds_path)

    if len(folds) != 8000 or not folds.imageid.is_unique:
        raise ValueError("Expected 8000 unique training image IDs.")
    
    if folds.isna().any().any() or not np.isfinite(folds.price).all() or (folds.price <= 0).any():
        raise ValueError("Invalid fold table or training labels.")
    
    if folds.fold.value_counts().to_dict() != {f: 1600 for f in range(5)}:
        raise ValueError("Expected the existing five folds, with 1600 images each.")
    
    if folds.groupby("duplicate_group").fold.nunique().max() != 1:
        raise ValueError("A duplicate group appears in multiple outer folds.")

    cache = ROOT / "results" / "dinov2"
    feature_path = cache / "dinov2_train.npy"
    ids_path = cache / "dinov2_train_ids.csv"
    metadata_path = cache / "dinov2_train_metadata.json"
    ids = pd.read_csv(ids_path)
    if not ids.imageid.equals(folds.imageid):
        raise ValueError("DINOv2 feature IDs do not match folds.csv in order.")
    
    x = np.load(feature_path, allow_pickle=False)

    if x.shape != (8000, 768) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected finite float32 training features with shape (8000, 768).")
    
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {"model_id": "facebook/dinov2-base", "split": "train", "count": 8000,"is_pilot": False, "shape": [8000, 768], "dtype": "float32",
                "feature_type": "last_hidden_state[:, 0, :] (CLS)",
                "source_csv_sha256": sha(folds_path), "feature_sha256": sha(feature_path)}
    
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Training cache metadata mismatch: {key}")
        
    baselines = {"mean_baseline": historical_mse("mean_baseline", folds),
                 "resnet50_ridge": historical_mse("ridge", folds)}
    
    print("Inputs verified: (8000, 768), matching IDs, five grouped outer folds.", flush=True)

    return folds, x, metadata, baselines


# Choose the Ridge alpha using three-fold grouped validation.
def make_search():

    # Standardize the features, then train Ridge
    model = make_pipeline(
        StandardScaler(),
        Ridge(),
    )

    parameters = {
        "ridge__alpha": ALPHAS,
    }

    # Keep duplicate images in the same inner fold
    inner_folds = GroupKFold(n_splits=3)

    search = GridSearchCV(
        estimator=model,
        param_grid=parameters,
        cv=inner_folds,
        scoring="neg_mean_squared_error",
        n_jobs=2,
        error_score="raise",
    )

    return search


# Train and evaluate Ridge using the existing five outer folds.
def evaluate(folds, x):

    prices = folds["price"].to_numpy()
    groups = folds["duplicate_group"].to_numpy()
    fold_numbers = folds["fold"].to_numpy()

    # Store one validation prediction for each training image
    predictions = np.full(len(prices), np.nan)
    prediction_counts = np.zeros(len(prices), dtype=int)

    fold_results = []

    with threadpool_limits(limits=4):
        with parallel_backend("loky", inner_max_num_threads=4):

            for fold in range(5):
                # Use one fold for validation and the other four for training
                valid_rows = fold_numbers == fold
                train_rows = fold_numbers != fold

                train_features = x[train_rows]
                train_prices = prices[train_rows]
                train_groups = groups[train_rows]

                valid_features = x[valid_rows]
                valid_prices = prices[valid_rows]

                print(f"Fold {fold + 1}/5: selecting alpha...", flush=True)
                start_time = time.perf_counter()

                # Select alpha within the training data.
                search = make_search()
                search.fit(
                    train_features,
                    train_prices,
                    groups=train_groups,
                )

                # Predict the held-out validation prices
                valid_predictions = search.predict(valid_features)

                predictions[valid_rows] = valid_predictions
                prediction_counts[valid_rows] += 1

    
                errors = valid_prices - valid_predictions
                mse = float(np.mean(errors ** 2))

                best_alpha = search.best_params_["ridge__alpha"]
                inner_mse = float(-search.best_score_)
                elapsed = time.perf_counter() - start_time

                result = {
                    "fold": fold,
                    "alpha": best_alpha,
                    "mse": mse,
                    "inner_cv_mse": inner_mse,
                    "n_train": int(train_rows.sum()),
                    "n_valid": int(valid_rows.sum()),
                    "seconds": elapsed,
                }

                fold_results.append(result)

                print(
                    f"Fold {fold + 1}/5: "
                    f"alpha={best_alpha}, MSE={mse:.6f}, "
                    f"{elapsed:.1f}s",
                    flush=True,
                )

    # Every image must have exactly one valid OOF prediction
    if not np.isfinite(predictions).all():
        raise ValueError("OOF predictions contain non-finite values.")

    if not (prediction_counts == 1).all():
        raise ValueError("Each image must receive exactly one OOF prediction.")

    return predictions, fold_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without fitting Ridge.")
    parser.add_argument("--output-dir", type=Path, help="Use a different directory for an independent rerun.")


    args = parser.parse_args()
    folds, x, metadata, baselines = load_inputs()


    if args.check_only:
        print("Checks passed. No regression models were trained.")
        return

    out = args.output_dir.resolve() if args.output_dir else ROOT / "results" / "dinov2"
    names = ["ridge_oof.csv", "ridge_fold_results.csv", "ridge_summary.json"]


    if any((out / name).exists() for name in names):
        raise SystemExit("Evaluation files already exist. Use --output-dir with a new directory to preserve them.")

    
    started = time.perf_counter()
    predictions, results = evaluate(folds, x)
    mse = float(np.mean((folds.price.to_numpy() - predictions) ** 2))


    old_versions = json.loads((ROOT / "environment_versions.json").read_text(encoding="utf-8"))

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": metadata["model_id"], "model_revision": metadata["model_revision"],
        "feature_type": metadata["feature_type"], "feature_shape": list(x.shape),
        "outer_folds": 5, "inner_folds": 3, "inner_cv": "GroupKFold(shuffle=False)",
        "alphas": ALPHAS, "pipeline": "StandardScaler -> Ridge(solver=auto)",
        "target": "original price in thousand USD", "mse_units": "(thousand USD)^2",
        "oof_mse": mse, "fold_mse_sd": float(np.std([r["mse"] for r in results], ddof=1)),
        "fold_alphas": [r["alpha"] for r in results], "historical_oof_mse": baselines,
        "improvement_vs_mean_percent": 100 * (1 - mse / baselines["mean_baseline"]),
        "improvement_vs_resnet50_percent": 100 * (1 - mse / baselines["resnet50_ridge"]),
        "comparison_note": "Baselines recomputed from historical OOF files; not refitted in this run.",
        "historical_sklearn_version": old_versions.get("scikit-learn"),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "input_sha256": {"folds.csv": sha(ROOT / "results" / "folds.csv"),
                         "dinov2_train.npy": metadata["feature_sha256"],
                         "dinov2_train_metadata.json": sha(ROOT / "results" / "dinov2" / "dinov2_train_metadata.json")},
        "evaluation_seconds": time.perf_counter() - started,
        "final_full_data_model_trained": False, "test_predictions_generated": False,
    }


    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / names[1], index=False)
    pd.DataFrame({"imageid": folds.imageid, "fold": folds.fold, "price": folds.price,
                  "prediction": predictions}).to_csv(out / names[0], index=False)
    summary["output_sha256"] = {name: sha(out / name) for name in names[:2]}
    (out / names[2]).write_text(json.dumps(summary, indent=2), encoding="utf-8")


    print(f"\nDINOv2 + Ridge OOF MSE: {mse:.6f}", flush=True)
    print(f"Historical ResNet50 + Ridge OOF MSE: {baselines['resnet50_ridge']:.6f}", flush=True)
    print(f"MSE reduction vs ResNet50: {summary['improvement_vs_resnet50_percent']:.2f}%", flush=True)
    print(f"Saved results: {out}", flush=True)


if __name__ == "__main__":
    main()
