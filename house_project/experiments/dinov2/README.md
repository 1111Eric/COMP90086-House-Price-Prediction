# DINOv2 ViT-B/14 features and nested Ridge evaluation

Completed on 8 October 2026 by Yijie Wang with AI-assisted code preparation and guided local execution. The experiment replaces the frozen ResNet-50 feature extractor with `facebook/dinov2-base` and evaluates Ridge using the existing shared validation protocol.

## Results

| Method | Overall OOF MSE |
| --- | ---: |
| Historical mean-price baseline | 156686.944041 |
| Historical ResNet-50 + Ridge | 119566.596431 |
| DINOv2 ViT-B/14 + Ridge | **93953.761616** |

DINOv2 reduces MSE by 21.42% relative to the historical ResNet result and 40.04% relative to the mean baseline. Price units are thousand USD, so MSE units are `(thousand USD)^2`. These are cross-validation results, not Kaggle scores. Historical baselines are recomputed from their saved OOF predictions and have not been refitted here: their recorded scikit-learn version is 1.8.0, compared with 1.9.1 for DINOv2.

| Outer fold | Selected alpha | Validation MSE |
| --- | ---: | ---: |
| 0 | 1000 | 95339.411603 |
| 1 | 1000 | 95018.807501 |
| 2 | 1000 | 97218.757812 |
| 3 | 1000 | 91476.821110 |
| 4 | 1000 | 90715.010052 |

The sample standard deviation of fold MSE is 2754.055861. This measures variation between these five folds, not stability across independent random seeds.

The tables above preserve the historical seven-candidate experiment. Later alpha refinement is recorded separately:

| Features | Alpha grid | OOF MSE |
| --- | --- | ---: |
| Original | Historical, 7 candidates | 93953.761616 |
| Original | Refined, 14 candidates | 93751.786684 |
| Flip average | Historical, 7 candidates | 93283.947164 |
| Flip average | Refined, 14 candidates | 93145.360957 |

The refined grid is `1, 10, 100, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 10000, 100000, 1000000`. Its original-image results are in `results/dinov2/alpha_refinement/`; flip-average results are in `results/dinov2_flip_avg/alpha_refinement/`. Historical CSV/JSON files and hashes remain unchanged.

## Features and protocol

- Frozen `facebook/dinov2-base`, revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`.
- Float32 CLS representation: `last_hidden_state[:, 0, :]`, with 768 features per image; no autocast.
- Checkpoint-provided preprocessing: RGB and EXIF correction, shortest edge 256, center crop 224, ImageNet normalization.
- Training cache `(8000, 768)` follows `results/folds.csv` exactly; test cache `(3000, 768)` follows the supplied `test.csv`.
- Existing five outer folds, 1600 images each, with duplicate groups kept together. No replacement of `folds.csv`.
- Inner `GroupKFold(3, shuffle=False)`, using the outer training subset's `duplicate_group` values.
- A single `StandardScaler -> Ridge` pipeline; learned preprocessing is fitted only on each relevant training subset.
- Original-price target and `neg_mean_squared_error` tuning; alpha candidates `1, 10, 100, 1000, 10000, 100000, 1000000`.

## Local setup

The recorded execution environment is Windows, Python 3.12.4, RTX 4060 Laptop GPU, PyTorch 2.9.1+cu128 and Transformers 4.57.6. All installed package versions are preserved in `requirements.txt` in this directory. This is the DINOv2 environment, separate from the historical root requirements file.

The current extraction scripts read the data ZIP from the sibling directory `COMP90086_Project/data/comp-90086-2026.zip` and the model cache from `COMP90086_Project/house_project/.cache/huggingface`. The ZIP must include `house_dataset/train/`, `house_dataset/test/` and the supplied CSVs. These resource paths are relative to the script location, not the terminal's working directory.

The following commands describe creating an environment on another machine; they are not needed for this workspace, which reuses the sibling project's existing environment. Creating a local environment alone does not supply the sibling data/model-cache paths expected by the current extraction scripts. Run from the repository root:

```powershell
cd house_project
python -m venv .venv-dinov2
.\.venv-dinov2\Scripts\python.exe -m pip install --upgrade pip
.\.venv-dinov2\Scripts\python.exe -m pip install -r experiments/dinov2/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

This preserves the recorded versions. Installation of this pinned environment on a fresh machine has not been independently verified; record any unavailable package rather than silently replacing its version. CUDA is required by the extraction scripts. Model weights are obtained from Meta's official `facebook/dinov2-base` Hugging Face repository.

## Reproduction commands

From the Git checkout's `house_project` directory, use the existing environment and locally cached checkpoint. The current smoke script uses `local_files_only=True` and does not download missing weights:

```powershell
$dinov2Python = "../../COMP90086_Project/house_project/.venv-dinov2/Scripts/python.exe"
& $dinov2Python dinov2_smoke.py
```

Then optionally extract a pilot and extract all features:

```powershell
& $dinov2Python dinov2_extract.py --split train --limit 100
& $dinov2Python dinov2_extract.py
```

The smoke script and batch extractor both require the checkpoint to be already present in the sibling project's model cache. The extractor records model revision, processor settings, image order, extraction time, dependency versions and feature hashes. Pilot artifacts live in `results/dinov2/pilot/first_100/`; full artifacts live in `results/dinov2/`. Existing complete caches are validated before reuse. Incomplete or inconsistent caches fail explicitly.

Validate Ridge inputs and run a new evaluation using the current refined alpha grid. This does not reproduce the historical seven-value-grid experiment. These are reproduction instructions, not actions performed during the documentation update:

```powershell
& $dinov2Python dinov2_ridge.py --check-only
& $dinov2Python dinov2_ridge.py --output-dir results/dinov2/reproduction_run
```

The original run used `python dinov2_ridge.py` and wrote its results directly into `results/dinov2/`. The script refuses to overwrite existing evaluation artifacts. It uses two CPU CV workers with four numerical-library threads per worker. The recorded feature-extraction times are 110.09 seconds for train and 53.43 seconds for test; nested Ridge evaluation took 6.62 seconds. These timings exclude installation/download overhead and are not portable performance guarantees.

## Files and handover

Tracked artifacts in `results/dinov2/`:

- `dinov2_train_ids.csv`, `dinov2_test_ids.csv`: cache row mappings.
- `dinov2_train_metadata.json`, `dinov2_test_metadata.json`: extraction configuration and cache checksums.
- `ridge_oof.csv`: 8000 validation predictions, each generated without training on that row's outer fold.
- `ridge_fold_results.csv`: alpha choices and fold MSE.
- `ridge_summary.json`: overall MSE, comparison, versions, hashes and protocol.

Feature NPY arrays, raw images/ZIPs, virtual environments and downloaded weights are excluded from Git under the repository's existing policy. Share `dinov2_train.npy` and `dinov2_test.npy` through restricted team storage, together with their tracked IDs and metadata, or regenerate them. A fresh clone alone cannot run `dinov2_ridge.py --check-only` until the training feature cache is restored or regenerated. Pilot artifacts remain local.

`.gitattributes` preserves result files byte-for-byte across platforms so their recorded SHA256 values remain valid. Do not apply newline normalization to these artifacts. `verification.json` in this experiment directory records the branch-preparation checks against the original local feature files and saved OOF predictions.

This experiment produces validation results only. It does not train a final model on all training images, generate test-price predictions, submit to Kaggle/Canvas or implement DINOv3. Course AI-use permission and any disclosure requirements remain subject to the course's instructions; the AI assistance in these scripts and experiment guidance is recorded here.
