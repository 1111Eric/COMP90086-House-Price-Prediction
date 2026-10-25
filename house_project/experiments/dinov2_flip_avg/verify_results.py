"""Verify saved flip-average/ensemble results without training or downloading."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dinov2_flip_eval import load_averaged, read_oof
from dinov2_ridge import load_inputs, sha


def mse(y, prediction):
    return math.fsum(float(error) ** 2 for error in y - prediction) / len(y)


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-7):
        raise ValueError(f"Metric mismatch: {actual} versus {expected}")


def main():
    folds, original, original_meta, _ = load_inputs()
    out = ROOT / "results" / "dinov2_flip_avg"
    averaged, metadata = load_averaged(out, folds, original, original_meta)
    integrity = json.loads((Path(__file__).parent / "baseline_integrity.json").read_text(encoding="utf-8"))
    code_version_matches = True
    for name, digest in integrity["sha256"].items():
        if sha(ROOT / name) != digest:
            if Path(name).suffix == ".py":
                code_version_matches = False
                print(f"Warning: current source differs from the historical run: {name}")
            else:
                raise ValueError(f"An original artifact changed: {name}")
    ridge_summary = json.loads((out / "ridge_summary.json").read_text(encoding="utf-8"))
    comparison = json.loads((out / "comparison_summary.json").read_text(encoding="utf-8"))
    for name, digest in ridge_summary["output_sha256"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Saved result hash mismatch: {name}")
    predictions = {
        "resnet50_ridge": read_oof(ROOT / "results" / "ridge_oof.csv", folds),
        "dinov2_original_ridge": read_oof(ROOT / "results" / "dinov2" / "ridge_oof.csv", folds),
        "dinov2_flip_avg_ridge": read_oof(out / "ridge_oof.csv", folds),
    }
    ensemble = pd.read_csv(out / "ensemble_oof.csv")
    if not ensemble.imageid.equals(folds.imageid) or not np.array_equal(ensemble.fold, folds.fold) or not np.array_equal(ensemble.price, folds.price):
        raise ValueError("Ensemble OOF row mapping differs from folds.csv.")
    for name, weights in comparison["ensemble_weights"].items():
        if len(weights) != 2 or any(weight != 0.5 for weight in weights.values()):
            raise ValueError("The experiment must use predefined 50/50 ensemble weights.")
        first, second = weights
        expected = (predictions[first] + predictions[second]) * 0.5
        actual = ensemble[name].to_numpy(dtype=np.float64)
        if not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=1e-12, atol=1e-9):
            raise ValueError(f"Prediction averaging identity failed: {name}")
        predictions[name] = actual
    if comparison["weights_selected_from_validation_labels"] is not False:
        raise ValueError("Ensemble weights must not be tuned on outer validation labels.")
    y = folds.price.to_numpy(dtype=np.float64)
    scores = {name: mse(y, prediction) for name, prediction in predictions.items()}
    for name, score in scores.items():
        close(score, comparison["oof_mse"][name])
        close(100 * (1 - score / scores["dinov2_original_ridge"]), comparison["improvement_vs_original_percent"][name])
    close(scores["dinov2_flip_avg_ridge"], ridge_summary["oof_mse"])
    per_fold = pd.read_csv(out / "comparison_folds.csv")
    ridge_folds = pd.read_csv(out / "ridge_fold_results.csv")
    if sorted(per_fold.fold.tolist()) != list(range(5)) or sorted(ridge_folds.fold.tolist()) != list(range(5)):
        raise ValueError("Expected exactly five fold results.")
    fold_scores = []
    for fold in range(5):
        valid = folds.fold.to_numpy() == fold
        if valid.sum() != 1600:
            raise ValueError("Invalid validation-fold size.")
        saved = per_fold.loc[per_fold.fold == fold].iloc[0]
        row = {"fold": fold}
        for name, prediction in predictions.items():
            row[name] = mse(y[valid], prediction[valid])
            close(row[name], float(saved[name]))
        close(row["dinov2_flip_avg_ridge"], float(ridge_folds.loc[ridge_folds.fold == fold, "mse"].iloc[0]))
        fold_scores.append(row)
    close(float(np.std([r["dinov2_flip_avg_ridge"] for r in fold_scores], ddof=1)), ridge_summary["fold_mse_sd"])
    report = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "feature_shape": list(averaged.shape), "features_finite": True,
        "feature_averaging_identity": True, "image_ids_and_folds_match": True,
        "historical_code_version_matches": code_version_matches,
        "original_numerical_artifacts_unchanged": True,
        "original_artifact_count": len(integrity["sha256"]),
        "output_hashes_match": True, "fixed_ensemble_averages_verified": True,
        "oof_mse": scores, "fold_mse": fold_scores,
        "models_retrained_during_verification": False,
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Verification passed: feature averaging, ID alignment, OOF metrics, fixed ensembles and baseline preservation.")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
