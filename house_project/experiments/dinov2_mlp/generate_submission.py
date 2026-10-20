"""Fit DINOv2 Ridge or MLP on all training images and write a Kaggle CSV."""

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
import mlp_regression as mlp  # noqa: E402


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_checked_inputs(data_zip):
    x, folds, _ = mlp.load_inputs(ROOT / "results", "dinov2")
    cache = ROOT / "results/dinov2"
    test_path = cache / "dinov2_test.npy"
    ids_path = cache / "dinov2_test_ids.csv"
    meta_path = cache / "dinov2_test_metadata.json"
    metadata = json.loads(meta_path.read_text())
    test_x = np.load(test_path, allow_pickle=False)
    if test_x.shape != (3000, 768) or test_x.dtype != np.float32 or not np.isfinite(test_x).all():
        raise ValueError("Test features must be 3000 finite float32 rows of length 768")
    if mlp.sha256(test_path) != metadata["feature_sha256"]:
        raise ValueError("Test feature checksum mismatch")
    train_meta = json.loads((cache / "dinov2_train_metadata.json").read_text())
    for field in ("model_id", "model_revision", "feature_type", "processor"):
        if train_meta[field] != metadata[field]:
            raise ValueError(f"Train/test feature metadata differ: {field}")
    if metadata["split"] != "test" or metadata["count"] != 3000 or metadata["is_pilot"]:
        raise ValueError("Unexpected test feature metadata")
    with zipfile.ZipFile(data_zip) as archive:
        test_csv = archive.read("house_dataset/test.csv")
        sample_csv = archive.read("house_dataset/sample_solution.csv")
    if sha_bytes(test_csv) != metadata["source_csv_sha256"]:
        raise ValueError("Test CSV checksum differs from feature provenance")
    test_ids = pd.read_csv(ids_path)
    raw_test = pd.read_csv(io.BytesIO(test_csv))
    sample = pd.read_csv(io.BytesIO(sample_csv))
    if list(test_ids.columns) != ["imageid"] or list(sample.columns) != ["imageid", "price"]:
        raise ValueError("Unexpected ID or sample-solution columns")
    if not test_ids.imageid.is_unique or not test_ids.imageid.equals(raw_test.imageid):
        raise ValueError("Test feature IDs disagree with test.csv")
    if not test_ids.imageid.equals(sample.imageid):
        raise ValueError("Test feature order disagrees with sample_solution.csv")
    return x, folds, test_x, sample, metadata, test_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regressor", choices=["mlp", "ridge"], default="mlp")
    parser.add_argument("--data-zip", type=Path, default=PROJECT / "data/comp-90086-2026.zip")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / ("results/dinov2_mlp/full_train_submission" if args.regressor == "mlp"
                              else "results/dinov2_ridge/full_train_submission")
    config = json.loads(args.config.read_text())
    x, folds, test_x, sample, test_meta, test_path = load_checked_inputs(args.data_zip)
    if args.check_only:
        print("Inputs passed: 8000 training and 3000 test feature rows; IDs and hashes match.")
        return
    if args.output.exists():
        raise FileExistsError(f"Output exists; choose a new directory: {args.output}")

    y = folds.price.to_numpy(dtype=np.float64)
    groups = folds.duplicate_group.to_numpy()
    inner_splits = mlp.grouped_splits(groups, config["inner_folds"])
    candidates = []
    details = []
    with threadpool_limits(limits=config["threads"]):
        if args.regressor == "ridge":
            alphas = [1, 10, 100, 1000, 10000, 100000, 1000000]
            search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                                  {"ridge__alpha": alphas}, cv=inner_splits,
                                  scoring="neg_mean_squared_error", n_jobs=1, error_score="raise")
            search.fit(x, y)
            for index, alpha in enumerate(alphas):
                candidates.append({"alpha": alpha,
                                   "inner_mse": float(-search.cv_results_["mean_test_score"][index])})
                for inner in range(config["inner_folds"]):
                    details.append({"alpha": alpha, "inner_fold": inner,
                                    "mse": float(-search.cv_results_[f"split{inner}_test_score"][index])})
            selected = {"alpha": int(search.best_params_["ridge__alpha"]),
                        "inner_mse": float(-search.best_score_)}
            model = search.best_estimator_
            predictions = model.predict(test_x)
        else:
            for width in config["hidden_units"]:
                for alpha in config["alpha"]:
                    fold_results = []
                    for inner, (train, valid) in enumerate(inner_splits):
                        result = mlp.inner_fit(
                            x[train], y[train], x[valid], y[valid], width, alpha,
                            config["tuning_seed"], config, lambda *_: None,
                        )
                        fold_results.append(result)
                        details.append({"width": width, "alpha": alpha, "inner_fold": inner,
                                        "mse": result["best_mse"], "best_epoch": result["best_epoch"],
                                        "epochs_run": result["epochs_run"]})
                    candidates.append({"width": width, "alpha": alpha,
                                       "inner_mse": float(np.mean([r["best_mse"] for r in fold_results])),
                                       "epochs": int(np.median([r["best_epoch"] for r in fold_results]))})
            selected = min(candidates, key=lambda item: item["inner_mse"])
            model = mlp.fit_fixed(x, y, selected["width"], selected["alpha"],
                                  config["tuning_seed"], selected["epochs"], config)
            predictions = mlp.predict(model, test_x)

    if predictions.shape != (3000,) or not np.isfinite(predictions).all():
        raise ValueError("Invalid test predictions")
    raw_prediction_min = float(predictions.min())
    negative_count = int(np.count_nonzero(predictions < 0))
    if args.regressor == "ridge":
        predictions = np.maximum(predictions, 0.0)
    if np.any(predictions < 0):
        raise ValueError("Negative house-price predictions require review")
    predictions = predictions.astype(np.float64)
    submission = sample[["imageid"]].copy()
    submission["price"] = predictions
    args.output.mkdir(parents=True)
    joblib.dump(model, args.output / "model.joblib")
    pd.DataFrame(candidates).to_csv(args.output / "tuning_candidates.csv", index=False)
    pd.DataFrame(details).to_csv(args.output / "inner_folds.csv", index=False)
    submission.to_csv(args.output / "submission.csv", index=False)
    record = {
        "model": ("frozen DINOv2-base CLS features + StandardScaler/Ridge" if args.regressor == "ridge"
                  else "frozen DINOv2-base CLS features + one-hidden-layer MLPRegressor"),
        "selection": selected,
        "selection_rule": ("lowest mean inner grouped 3-fold original-price MSE" if args.regressor == "ridge"
                           else "lowest mean inner grouped 3-fold original-price MSE; median best epoch"),
        "final_training_rows": len(folds), "test_rows": len(submission),
        "seed": config["tuning_seed"], "sklearn_version": sklearn.__version__,
        "config_sha256": mlp.sha256(args.config),
        "code_sha256": mlp.sha256(ROOT / "mlp_regression.py"),
        "submission_script_sha256": mlp.sha256(Path(__file__)),
        "train_feature_sha256": mlp.sha256(ROOT / "results/dinov2/dinov2_train.npy"),
        "test_feature_sha256": mlp.sha256(test_path),
        "submission_sha256": mlp.sha256(args.output / "submission.csv"),
        "test_model_revision": test_meta["model_revision"],
        "negative_raw_predictions": negative_count,
        "raw_prediction_min": raw_prediction_min,
        "nonnegative_floor": 0.0 if args.regressor == "ridge" else None,
        "prediction_min": float(predictions.min()), "prediction_max": float(predictions.max()),
        "prediction_mean": float(predictions.mean()),
    }
    (args.output / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    reloaded = joblib.load(args.output / "model.joblib")
    restored_predictions = reloaded.predict(test_x) if args.regressor == "ridge" else mlp.predict(reloaded, test_x)
    if args.regressor == "ridge":
        restored_predictions = np.maximum(restored_predictions, 0.0)
    if not np.allclose(restored_predictions, predictions, rtol=0, atol=1e-10):
        raise ValueError("Saved model does not reproduce predictions")
    reread = pd.read_csv(args.output / "submission.csv")
    if not reread.imageid.equals(sample.imageid) or not np.allclose(
        reread.price.to_numpy(), predictions, rtol=0, atol=1e-10
    ):
        raise ValueError("Saved submission failed read-back verification")
    print(json.dumps({"submission": str(args.output / "submission.csv"), **record["selection"]}, indent=2))


if __name__ == "__main__":
    main()
