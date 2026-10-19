"""Recompute saved original/log-price experiment metrics without retraining."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dinov2_flip_eval import read_oof
from dinov2_ridge import sha


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-7):
        raise ValueError(f"Metric mismatch: {actual} versus {expected}")


def mse(y, prediction):
    return math.fsum(float(v) ** 2 for v in y - prediction) / len(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=ROOT / "results" / "dinov2_log_price",
    )
    args = parser.parse_args()

    out = args.result_dir.resolve()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    alphas = summary["alphas"]
    for name, digest in summary["input_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if sha(path) != digest:
            if path.suffix == ".py":
                raise ValueError(
                    f"Historical code version differs from the recorded run: {name}. "
                    "This does not by itself indicate damaged predictions. "
                    "Strict provenance verification requires the recorded code version."
                )
            raise ValueError(f"A guarded prior artifact changed: {name}")
    for name, digest in summary["output_sha256"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Output checksum mismatch: {name}")
    if sha(ROOT / "dinov2_log_price.py") != summary["experiment_code_sha256"]:
        raise ValueError(
            "Experiment code version differs from the recorded run. "
            "This does not by itself indicate damaged predictions. "
            "Strict provenance verification requires the recorded code version."
        )
    if summary["log_transform"] != "natural log(price)" or summary["inverse_transform"] != "exp(predicted log price)":
        raise ValueError("The experiment must use log/exp, not log1p/expm1.")
    if summary["bias_correction"] != "none" or summary["prediction_clipping"] != "none":
        raise ValueError("This is the direct-exp base experiment.")
    folds = pd.read_csv(ROOT / "results" / "folds.csv")
    y = folds.price.to_numpy(dtype=np.float64)
    predictions = {mode: read_oof(out / f"{mode}_price_oof.csv", folds) for mode in ["original", "log"]}
    old = read_oof(ROOT / "results" / "dinov2_flip_avg" / "ridge_oof.csv", folds)
    np.testing.assert_allclose(predictions["original"], old, rtol=1e-10, atol=1e-7)
    results = pd.read_csv(out / "fold_results.csv")
    tuning = pd.read_csv(out / "inner_tuning.csv")
    expected_evaluations = summary["outer_folds"] * 2
    expected_candidates = expected_evaluations * len(alphas)

    if len(results) != expected_evaluations or len(tuning) != expected_candidates:
        raise ValueError("Unexpected evaluation or alpha-candidate count.")
    scores, fold_scores = {}, []
    for mode, pred in predictions.items():
        scores[mode] = mse(y, pred)
        close(scores[mode], summary["oof_mse"][mode])
        mode_scores = []
        for fold in range(5):
            valid = folds.fold.to_numpy() == fold
            score = mse(y[valid], pred[valid])
            rows = results[(results.fold == fold) & (results.target_mode == mode)]
            if len(rows) != 1 or int(rows.iloc[0].n_valid) != 1600 or int(rows.iloc[0].n_train) != 6400:
                raise ValueError("Invalid fold evaluation row.")
            row = rows.iloc[0]
            close(score, float(row.mse_original_units))
            candidates = tuning[(tuning.outer_fold == fold) & (tuning.target_mode == mode)]
            if sorted(candidates.alpha.tolist()) != sorted(alphas):
                raise ValueError("Saved candidates do not match the recorded alpha grid.")
            selected = candidates[candidates.selected]
            if len(selected) != 1 or int(selected.iloc[0].alpha) != int(row.alpha):
                raise ValueError("Saved inner selection disagrees with the outer refit.")
            close(float(selected.iloc[0].mean_inner_mse_original_units), float(candidates.mean_inner_mse_original_units.min()))
            close(float(row.inner_cv_mse_original_units), float(selected.iloc[0].mean_inner_mse_original_units))
            for _, candidate in candidates.iterrows():
                close(float(candidate.mean_inner_mse_original_units), sum(float(candidate[f"inner_{i}_mse_original_units"]) for i in range(3)) / 3)
            mode_scores.append(score)
            fold_scores.append({"fold": fold, "target_mode": mode, "mse_original_units": score, "alpha": int(row.alpha)})
        close(float(np.std(mode_scores, ddof=1)), summary["fold_mse_sd"][mode])
    close(100 * (1 - scores["log"] / scores["original"]), summary["log_improvement_vs_original_percent"])
    if min(scores, key=scores.get) != summary["preferred_target_on_this_cv"]:
        raise ValueError("Preferred target does not match original-unit OOF MSE.")
    report = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "all_prior_artifact_hashes_unchanged": True, "saved_output_hashes_match": True,
        "row_ids_labels_folds_match": True, "original_price_control_reproduced": True,
        "alpha_selection_matches_original_unit_inner_mse": True,
        "oof_mse_original_units": scores, "fold_results": fold_scores,
        "models_retrained_during_verification": False,
    }
    print("Verification passed: original-unit MSE, inner alpha choices, OOF mapping and preserved baselines.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
