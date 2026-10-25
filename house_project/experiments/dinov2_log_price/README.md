# Original versus natural-log prices on DINOv2 flip-average features

Completed locally on 14 October 2026 with AI-assisted implementation and execution. This experiment changes only the Ridge training target. It is independent of the pending final full-data MLP configuration and does not generate Kaggle predictions.

## Meaning of logarithmic prices

The raw-price model learns `price`. The log-price model learns the natural logarithm `log(price)`, then converts its predictions back with `exp` before scoring. Price values remain in thousand USD.

| Price | Natural log of price |
| ---: | ---: |
| 100 | 4.605170 |
| 500 | 6.214608 |
| 1000 | 6.907755 |

The transform compresses the target's numerical range and changes the training objective. Better fit in log space does not necessarily mean lower squared error after returning to prices. This first comparison uses direct exponentiation only: **not log1p/expm1, no bias correction and no prediction clipping**.

## Controlled protocol

- Fixed frozen DINOv2 ViT-B/14 horizontal-flip-averaged CLS features, `(8000, 768)`, float32; no additional image extraction.
- Same `folds.csv`, five outer folds of 1600 images, and duplicate groups kept together.
- Same inner `GroupKFold(3, shuffle=False)`, alpha grid `1, 10, 100, 1000, 10000, 100000, 1000000`, and StandardScaler/Ridge workflow.
- Both branches use search functions defined in `dinov2_log_price.py`.
- This file keeps its own original seven-value alpha grid, independent of the refined grid in `dinov2_ridge.py`.
- The log branch wraps the same scaler/Ridge pipeline in `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`.
- Both branches receive raw positive training prices. The log wrapper transforms the relevant training labels internally and returns inverse-transformed price predictions from `predict()`.
- Both inner alpha selection and outer evaluation use `neg_mean_squared_error` / MSE in **original-price units**. Log-space MSE is not used to select configurations.
- Scalers are fitted only inside the relevant training subsets. Outer-refit sample counts and training means, inner group boundaries, direct-exp prediction identity and original-unit scorer identity were checked during actual fitting.
- Same numerical environment as the previous flip-average experiment: NumPy 2.5.2, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1. Two CV workers with four numerical-library threads each.

See the [scikit-learn target-transform documentation](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html) for the transform-on-fit / inverse-on-predict behavior.

## Results and choice

| Outer fold | Original-price training MSE | Log-price training MSE after exp | Alpha, both branches |
| --- | ---: | ---: | ---: |
| 0 | 94673.296174 | 94722.484874 | 1000 |
| 1 | 93818.830080 | 99788.876812 | 1000 |
| 2 | 96522.444724 | 99209.343518 | 1000 |
| 3 | 90736.073733 | 94128.366556 | 1000 |
| 4 | 90669.091107 | 94969.536595 | 1000 |
| Overall OOF | **93283.947164** | **96563.721671** | |

Direct log/exp training increases original-unit OOF MSE by **3.515905%**. It is worse in all five outer folds. The preferred target for this controlled Ridge comparison is therefore **original price**. All folds in both branches selected alpha 1000 using original-unit inner MSE. Fold-MSE sample standard deviations are 2551.146217 (original) and 2704.786229 (log).

The original-price control was refitted and reproduced the previous OOF predictions and overall score. Fitting/tuning/export took 12.75 seconds, excluding process startup and environment installation. These are validation results and a preference on this fixed split, not an independent final test estimate, a Kaggle score, or a decision about the teammate's separate MLP model. This result does not rule out differently configured log-target methods or a training-only inverse-bias correction, neither of which was included here.

## Reproduction

Run from the Git checkout's `house_project` directory. This workspace reuses the existing environment in the older experiment directory:

```powershell
$pricePython = "../../COMP90086_Project/house_project/.venv-dinov2/Scripts/python.exe"

# Validate existing inputs without fitting.
& $pricePython dinov2_log_price.py --check-only

# Independent full comparison. Choose a new output directory for every rerun.
& $pricePython dinov2_log_price.py --output-dir results/dinov2_log_price/reproduction_run

# Strictly verify the readable-code reproduction without writing reports.
& $pricePython experiments/dinov2_log_price/verify_results.py --result-dir results/dinov2_log_price_readable_check
```

The original run used the default `results/dinov2_log_price/` output directory. Existing output directories are rejected. On another machine, install the recorded DINOv2 environment and restore/regenerate the original and flip-average caches first. `--feature-dir` selects an explicit flip-average input directory. This experiment needs training features and labels only; raw images, downloaded model weights and test features are not accessed by the regression runner.

The verifier's `--result-dir` selects an existing result directory; the default remains the historical `results/dinov2_log_price/`. Verification prints its report and does not overwrite `verification.json`. Historical code hashes are preserved. Strict verification against any recorded run requires its matching code versions, including guarded imported scripts. The readable-code reproduction has its own recorded hashes, but later edits to `dinov2_flip_eval.py` also make its strict code-version check stop. A code-version mismatch does not by itself mean that predictions are damaged. Numerical result checks and strict code-provenance checks are separate; do not change historical hashes to make the latter pass.

The original/log target comparison uses the old grid for both branches. Do not treat the refined flip-average score 93145.360957 versus the old-grid log score 96563.721671 as a target-only controlled comparison.

## Artifacts and verification

All new outputs are in `results/dinov2_log_price/`:

- `original_price_oof.csv`, `log_price_oof.csv`: 8000 OOF price predictions per method, with canonical image IDs, fold labels and original prices.
- `fold_results.csv`: selected alpha, original-unit inner/outer MSE, fold sizes and timing for each method/fold.
- `inner_tuning.csv`: all 70 target-mode/alpha candidates, including the three original-unit inner fold scores and their mean/rank.
- `summary.json`: transformations, controls, overall metrics, preference, environment and guarded input/output hashes.
- `verification.json`: independently recomputed OOF/fold scores, inner parameter choices, row mappings and file integrity.

Verification passed. The 24 guarded original DINOv2 and flip-average artifacts/fold/code files remained unchanged. No new feature arrays, final full-data model or test submission CSV were created. The separate MLP submission workflow still needs its final full-data configuration or selection rule from Zihao.
