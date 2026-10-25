import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from joblib import parallel_backend
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dinov2_flip_eval import load_averaged, read_oof
from dinov2_ridge import ROOT, load_inputs, sha

# Compare original-price and natural-log-price Ridge on fixed flip-average features.

# Keep the original grid to reproduce the existing log-price experiment
ALPHAS = [1, 10, 100, 1000, 10000, 100000, 1000000]


# # GridSearchCV sees prices, and predict() inverses the log before scoring.
def make_log_search():
    ridge_model = make_pipeline(StandardScaler(), Ridge())

    model = TransformedTargetRegressor(
        regressor=ridge_model,
        func=np.log,
        inverse_func=np.exp,
        check_inverse=True,
    )

    return GridSearchCV( model,{"regressor__ridge__alpha": ALPHAS},cv=GroupKFold(3),scoring="neg_mean_squared_error",n_jobs=2,error_score="raise")

def make_search():
    model = make_pipeline(StandardScaler(), Ridge())

    return GridSearchCV(model,{"ridge__alpha": ALPHAS},cv=GroupKFold(3),scoring="neg_mean_squared_error",n_jobs=2,error_score="raise")


def checked_inputs(feature_dir):
    folds, original, original_meta, _ = load_inputs()
    x, metadata = load_averaged(feature_dir, folds, original, original_meta)
    summary = json.loads((feature_dir / "ridge_summary.json").read_text(encoding="utf-8"))

    versions = {"numpy": np.__version__, "pandas": pd.__version__,"scipy": scipy.__version__, "scikit-learn": sklearn.__version__}

    if versions != summary["versions"]:
        raise ValueError("Use the same numerical environment as the flip-average baseline.")
    
    if summary["input_sha256"]["averaged_features"] != metadata["feature_sha256"]:
        raise ValueError("Existing Ridge results used a different feature cache.")
    
    for name, digest in summary["output_sha256"].items():
        if sha(feature_dir / name) != digest:
            raise ValueError(f"Prior result checksum mismatch: {name}")
        
    baseline_pred = read_oof(feature_dir / "ridge_oof.csv", folds)
    y = folds.price.to_numpy(dtype=np.float64)

    if not np.isfinite(np.log(y)).all():
        raise ValueError("Natural log requires finite positive training prices.")
    
    baseline_mse = float(np.mean((y - baseline_pred) ** 2))
    if not np.isclose(baseline_mse, summary["oof_mse"], rtol=0, atol=1e-7):
        raise ValueError("Prior flip-average MSE disagrees with saved OOF.")
    
    print("Inputs passed: fixed features, IDs, folds, positive prices and baseline environment.", flush=True)
    return folds, x, metadata, baseline_pred, baseline_mse, versions


def evaluate_targets(folds, x):
    y = folds.price.to_numpy(dtype=np.float64)
    groups = folds.duplicate_group.to_numpy()
    fold_ids = folds.fold.to_numpy()

    predictions = {}
    coverage = {}

    for mode in ["original", "log"]:
        predictions[mode] = np.full(len(y), np.nan)
        coverage[mode] = np.zeros(len(y), dtype=int)

    results = []
    tuning = []

    with threadpool_limits(limits=4), parallel_backend("loky", inner_max_num_threads=4):
        for fold in range(5):
            valid = fold_ids == fold
            train = fold_ids != fold

            if set(groups[train]) & set(groups[valid]):
                raise ValueError("Duplicate group overlap across the outer split.")
            
            for mode in predictions:
                started = time.perf_counter()

                if mode == "original":
                    search = make_search()
                else:
                    search = make_log_search()
                    
                
                for inner_train, inner_valid in search.cv.split(x[train], y[train], groups[train]):
                    if set(groups[train][inner_train]) & set(groups[train][inner_valid]):
                        raise ValueError("Duplicate group overlap across an inner split.")
                    
                print(f"Fold {fold + 1}/5: {mode} target; tuning alpha by ORIGINAL-price MSE", flush=True)
                search.fit(x[train], y[train], groups=groups[train])
                pred = search.predict(x[valid]).astype(np.float64)

                if not np.isfinite(pred).all():
                    raise ValueError("Non-finite price predictions.")
                
                estimator = search.best_estimator_
                if mode == "original":
                    pipeline = estimator
                else:
                    pipeline = estimator.regressor_

                scaler = pipeline.named_steps["standardscaler"]
                if scaler.n_samples_seen_ != int(train.sum()):
                    raise ValueError("Outer-refit scaler saw the wrong number of training samples.")
                
                np.testing.assert_allclose(scaler.mean_, np.mean(x[train], axis=0, dtype=np.float64), rtol=0, atol=1e-10)

                if mode == "log":
                    direct_exp = np.exp(estimator.regressor_.predict(x[valid])).astype(np.float64)
                    np.testing.assert_array_equal(pred, direct_exp)
                    
                    manual_mse = float(np.mean((y[valid] - direct_exp) ** 2))
                    scorer_mse = float(-get_scorer("neg_mean_squared_error")(estimator, x[valid], y[valid]))

                    if not np.isclose(manual_mse, scorer_mse, rtol=0, atol=1e-7):
                        raise ValueError("Scorer did not evaluate inverse-transformed original prices.")
                
                predictions[mode][valid] = pred
                coverage[mode][valid] += 1
                if mode == "original":
                    alpha_key = "ridge__alpha"
                else:
                    alpha_key = "regressor__ridge__alpha"

                row = {"fold": fold, "target_mode": mode, "alpha": search.best_params_[alpha_key],
                       "mse_original_units": float(np.mean((y[valid] - pred) ** 2)),
                       "inner_cv_mse_original_units": float(-search.best_score_),
                       "n_train": int(train.sum()), "n_valid": int(valid.sum()),
                       "seconds": time.perf_counter() - started}
                
                results.append(row)
                
                for index, params in enumerate(search.cv_results_["params"]):
                    candidate = {"outer_fold": fold, "target_mode": mode, "alpha": params[alpha_key],
                                 "mean_inner_mse_original_units": float(-search.cv_results_["mean_test_score"][index]),
                                 "rank_within_target": int(search.cv_results_["rank_test_score"][index]),
                                 "selected": params[alpha_key] == row["alpha"]}
                    
                    for inner in range(3):
                        score_key = f"split{inner}_test_score"
                        output_key = f"inner_{inner}_mse_original_units"
                        candidate[output_key] = float(-search.cv_results_[score_key][index])

                    tuning.append(candidate)

                print(f"Fold {fold + 1}/5 {mode}: alpha={row['alpha']}, MSE={row['mse_original_units']:.6f}", flush=True)
    for mode, pred in predictions.items():
        if not np.isfinite(pred).all():
            raise ValueError(f"Invalid OOF predictions: {mode}")

        if not (coverage[mode] == 1).all():
            raise ValueError(f"Each image must receive one OOF prediction: {mode}")
    
    return predictions, results, tuning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "results" / "dinov2_flip_avg")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "dinov2_log_price")
    parser.add_argument("--check-only", action="store_true")

    args = parser.parse_args()
    args.feature_dir, args.output_dir = args.feature_dir.resolve(), args.output_dir.resolve()
    folds, x, metadata, baseline_pred, baseline_mse, versions = checked_inputs(args.feature_dir)

    if args.check_only:
        return
    
    for previous in [ROOT / "results" / "dinov2", args.feature_dir]:
        if args.output_dir == previous.resolve() or previous.resolve() in args.output_dir.parents:
            raise ValueError("Keep log-price results outside the prior experiment directories.")
        
    if args.output_dir.exists():
        raise SystemExit("Output directory exists; choose a new --output-dir to preserve the previous run.")
    
    guarded = []

    for directory in [ROOT / "results" / "dinov2", args.feature_dir]:
        for path in directory.iterdir():
            if path.is_file():
                guarded.append(path)

    guarded.extend([
        ROOT / "results" / "folds.csv",
        ROOT / "dinov2_ridge.py",
        ROOT / "dinov2_flip_eval.py",
    ])

    hashes_before = {}

    for path in guarded:
        if path.is_relative_to(ROOT):
            key = str(path.relative_to(ROOT))
        else:
            key = str(path)

        hashes_before[key] = sha(path)
        
    started = time.perf_counter()

    predictions, results, tuning = evaluate_targets(folds, x)
    np.testing.assert_allclose(predictions["original"], baseline_pred, rtol=1e-10, atol=1e-7)

    y = folds.price.to_numpy(dtype=np.float64)
    scores = {}

    for mode, pred in predictions.items():
        errors = y - pred
        scores[mode] = float(np.mean(errors ** 2))

    if not np.isclose(scores["original"], baseline_mse, rtol=0, atol=1e-7):
        raise ValueError("The original-price control did not reproduce the prior score.")
    
    for path in guarded:
        if path.is_relative_to(ROOT):
            key = str(path.relative_to(ROOT))
        else:
            key = str(path)

        if sha(path) != hashes_before[key]:
            raise ValueError("A prior artifact changed during this experiment.")
    
    out = args.output_dir
    out.mkdir(parents=True)

    for mode, pred in predictions.items():
        pd.DataFrame({"imageid": folds.imageid, "fold": folds.fold, "price": y,
                      "prediction": pred}).to_csv(out / f"{mode}_price_oof.csv", index=False)
    pd.DataFrame(results).to_csv(out / "fold_results.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "inner_tuning.csv", index=False)

    # Collect the five fold scores and alphas for each target
    fold_mse_sd = {}
    fold_alphas = {}

    for mode in scores:
        mode_mses = []
        mode_alphas = []

        for result in results:
            if result["target_mode"] == mode:
                mode_mses.append(result["mse_original_units"])
                mode_alphas.append(result["alpha"])

        fold_mse_sd[mode] = float(np.std(mode_mses, ddof=1))
        fold_alphas[mode] = mode_alphas

    # Record checksums of the CSV files saved above
    output_hashes = {}

    for path in out.glob("*.csv"):
        output_hashes[path.name] = sha(path)

    # Collect experiment details and results
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": metadata["model_id"],
        "model_revision": metadata["model_revision"],
        "feature_type": metadata["feature_type"],
        "feature_shape": list(x.shape),
        "outer_folds": 5,
        "inner_folds": 3,
        "alphas": ALPHAS,
        "pipeline": "StandardScaler -> Ridge(solver=auto)",
        "log_transform": "natural log(price)",
        "inverse_transform": "exp(predicted log price)",
        "bias_correction": "none",
        "prediction_clipping": "none",
        "versions": versions,
        "tuning_metric": "MSE after inverse transform in original thousand-USD units",
        "mse_units": "(thousand USD)^2",
        "oof_mse": scores,
        "fold_mse_sd": fold_mse_sd,
        "fold_alphas": fold_alphas,
        "log_improvement_vs_original_percent": 100 * (
            1 - scores["log"] / scores["original"]
        ),
        "preferred_target_on_this_cv": min(scores, key=scores.get),
        "selection_scope": (
            "Preference based on these fixed OOF comparisons; "
            "not an independent test score or a final full-data fit."
        ),
        "original_baseline_reproduced": True,
        "original_artifacts_unchanged": True,
        "input_sha256": hashes_before,
        "experiment_code_sha256": sha(Path(__file__)),
        "output_sha256": output_hashes,
        "evaluation_seconds": time.perf_counter() - started,
        "test_predictions_generated": False,
    }

    # Save the summary as a JSON file
    summary_text = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(summary_text, encoding="utf-8")


    print(f"\nOriginal-price OOF MSE: {scores['original']:.6f}")
    print(f"Log-price OOF MSE (after exp): {scores['log']:.6f}")
    print(f"Log MSE reduction: {summary['log_improvement_vs_original_percent']:+.2f}%")
    print(f"Preferred target on this CV: {summary['preferred_target_on_this_cv']}")
    print(f"Saved results: {out}")


if __name__ == "__main__":
    main()
