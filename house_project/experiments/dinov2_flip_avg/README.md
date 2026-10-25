# Horizontal-flip feature averaging and fixed prediction ensembles

Completed locally on 13 October 2026 with AI-assisted implementation and execution. This experiment uses the original DINOv2 model, processor, float32 precision, image order, validation folds and Ridge tuning implementation. Original experiment artifacts were preserved and verified by SHA256.

## What is averaged?

Horizontal-flip feature averaging happens **before regression**:

```text
original photo -> DINOv2 -> original CLS vector (already cached)
mirrored photo -> DINOv2 -> flipped CLS vector
average vector = (original vector + flipped vector) / 2
average vector -> independently fitted Ridge -> predicted price
```

The photograph is mirrored after EXIF correction and RGB conversion, then passed through the same checkpoint processor. The 768 feature coordinates are not reversed. Both vectors are float32. No new feature normalization is added before averaging; StandardScaler remains inside the original nested regression pipeline.

Prediction ensembling happens **after regression**: two constituent models' predicted prices are averaged with fixed 50/50 weights. The following three pairs were specified in the code before their scores were computed:

1. Historical ResNet-50 Ridge + original DINOv2 Ridge.
2. Historical ResNet-50 Ridge + flip-averaged DINOv2 Ridge.
3. Original DINOv2 Ridge + flip-averaged DINOv2 Ridge.

Weights are not fitted or selected from outer validation labels. MLP OOF predictions were not supplied, so MLP is not part of these ensemble experiments.

## Protocol and controls

- `facebook/dinov2-base`, revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`, frozen and in evaluation mode.
- Same checkpoint processor: shortest-edge resize 256, center crop 224, ImageNet normalization; no autocast.
- Canonical image order from `results/folds.csv`; full training cache `(8000, 768)`.
- Same five outer folds (1600 images each), grouped duplicate handling and inner `GroupKFold(3, shuffle=False)`.
- Direct reuse of `evaluate()` and `make_search()` in `dinov2_ridge.py`, including StandardScaler/Ridge and alpha candidates `1, 10, 100, 1000, 10000, 100000, 1000000`.
- Original-price targets and MSE in `(thousand USD)^2`.
- The DINOv2 original and flip runs use the same recorded NumPy/pandas/SciPy/scikit-learn environment. ResNet predictions are historical (scikit-learn 1.8.0) and were not refitted; the DINOv2 environment uses 1.9.1.

## Results

| Outer fold | Original DINOv2 Ridge | Flip-average DINOv2 Ridge | Selected alpha |
| --- | ---: | ---: | ---: |
| 0 | 95339.411603 | 94673.296174 | 1000 |
| 1 | 95018.807501 | 93818.830080 | 1000 |
| 2 | 97218.757812 | 96522.444724 | 1000 |
| 3 | 91476.821110 | 90736.073733 | 1000 |
| 4 | 90715.010052 | 90669.091107 | 1000 |
| Overall OOF | 93953.761616 | **93283.947164** | |

Flip averaging reduces overall OOF MSE by **0.712919%** (669.814452 MSE units), with a reduction in each of these five folds. Its fold-MSE sample standard deviation is 2551.146217. This is a modest improvement on this fixed validation split; it is not evidence of a guaranteed Kaggle improvement or cross-seed stability.

The tables above preserve the historical seven-candidate experiment. Later alpha refinement is recorded separately:

| Features | Alpha grid | OOF MSE |
| --- | --- | ---: |
| Original | Historical, 7 candidates | 93953.761616 |
| Original | Refined, 14 candidates | 93751.786684 |
| Flip average | Historical, 7 candidates | 93283.947164 |
| Flip average | Refined, 14 candidates | 93145.360957 |

The saved `alpha_refinement/comparison_summary.json` compares refined-grid flip-average predictions with historical original-image predictions. Its top-level `alphas` describes the newly fitted flip-average model only. It does not describe every constituent model's grid. The original-image OOF is `results/dinov2/ridge_oof.csv`; the refined flip-average OOF is `results/dinov2_flip_avg/alpha_refinement/ridge_oof.csv`. The historical ResNet OOF is `results/ridge_oof.csv`; its summary records the old seven-candidate grid. A missing historical `alphas` field must be treated as unknown, not inferred.

For a matched refined-grid feature comparison, use `results/dinov2/alpha_refinement/ridge_oof.csv` (93751.786684) and `results/dinov2_flip_avg/alpha_refinement/ridge_oof.csv` (93145.360957). Existing CSV/JSON files and hashes remain unchanged. Updated code records per-model grids and OOF paths for future runs; it does not retrofit historical summaries.

The following ensemble table also belongs to the historical seven-candidate run:

| Fixed 50/50 prediction ensemble | Overall OOF MSE |
| --- | ---: |
| ResNet + original DINOv2 | 98171.179032 |
| ResNet + flip-average DINOv2 | 97816.514437 |
| Original + flip-average DINOv2 | 93441.115097 |

None of these ensembles beats the flip-average DINOv2 Ridge result. The original/flip-average DINOv2 residual correlation is 0.996209, consistent with their limited error diversity. ResNet/DINOv2 correlations are about 0.845; this alone does not make their equal-weight ensembles better than the stronger constituent. All per-fold ensemble scores and residual correlations are saved in the comparison artifacts.

## Checks and timing

The 100-image pilot verified shape, finite values, canonical IDs, exact elementwise averaging and non-identical original/flipped features. Reversed IDs, incorrect original row mappings and changed feature dtype were rejected. Double image flipping restores the original pixels.

The model re-extracted the first 32 original images using the original batch size and matched their cached features exactly (maximum absolute difference 0). Matching the batch size matters for this compatibility check: a four-image microbatch triggered float32 rounding differences during the initial check. The cache paths are resolved to absolute paths because the installed Hugging Face cache lookup did not recognize the relative cache path.

Full flipped training-feature extraction took **103.79 seconds** and nested Ridge evaluation took **6.55 seconds**, excluding setup/model-loading overhead. `verify_results.py` independently recomputed saved MSEs and ensemble identities, checked feature and result hashes, and confirmed all 14 guarded original artifacts remained unchanged. Saved verification does not retrain models or download weights.

## Running in this workspace

New code/results live in the Git checkout. The existing Python environment, data ZIP and downloaded checkpoint live in the older `COMP90086_Project` directory. From the Git checkout's `house_project` directory, these PowerShell commands reuse them:

```powershell
$flipPython = "../../COMP90086_Project/house_project/.venv-dinov2/Scripts/python.exe"
$flipDataZip = "../../COMP90086_Project/data/comp-90086-2026.zip"
$flipModelCache = "../../COMP90086_Project/house_project/.cache/huggingface"

# Pilot: a valid existing pilot is checked and reused.
& $flipPython dinov2_flip_extract.py --limit 100 --data-zip $flipDataZip --model-cache $flipModelCache

# Full training features: a valid existing cache is checked and reused.
& $flipPython dinov2_flip_extract.py --data-zip $flipDataZip --model-cache $flipModelCache

# Input checks without training.
& $flipPython dinov2_flip_eval.py --check-only

# Evaluation using the current refined grid against historical original OOF.
# This is not a rerun of the historical matched-grid experiment.
& $flipPython dinov2_flip_eval.py --output-dir results/dinov2_flip_avg/reproduction_run

# Verify the original saved experiment without retraining.
& $flipPython experiments/dinov2_flip_avg/verify_results.py
```

On a fresh checkout, follow the original DINOv2 environment instructions first, provide the raw ZIP and model cache at their default locations, and restore or regenerate the original feature cache. `--data-zip`, `--model-cache` and `--original-dir` allow explicit paths. The default split is `train`; `--split test` can generate the averaged test features later, after choosing a final configuration. This completed evaluation does not require or generate test-price predictions.

## Artifacts

All new artifacts are under `results/dinov2_flip_avg/`; the pilot is in `pilot/first_100/`.

- `dinov2_train_flipped.npy`: flipped CLS vectors.
- `dinov2_train.npy`: elementwise averaged vectors.
- `dinov2_train_ids.csv`, `dinov2_train_metadata.json`: IDs, exact preprocessing, provenance and checksums.
- `ridge_oof.csv`, `ridge_fold_results.csv`, `ridge_summary.json`: five-fold Ridge results.
- `ensemble_oof.csv`: three fixed prediction ensembles.
- `comparison_folds.csv`, `comparison_summary.json`: all per-fold/overall metrics and ensemble weights.
- `verification.json`: saved independent artifact-verification results.

New NPY arrays and pilot artifacts remain local and are ignored by Git. The original DINOv2 arrays were separately added to this branch by the user. `baseline_integrity.json` in this experiment directory records their pre-experiment hashes. Original DINOv2 code/results, raw images and the shared fold table are not overwritten. No Kaggle submission, final full-data model, MLP integration or DINOv3 experiment is included.
