# House-price prediction: execution and reproduction

Predict sale price from supplied images in thousand USD. Mean baseline OOF MSE is 156686.944041; frozen ResNet-50 + nested Ridge is 119566.596431; the primary small-MLP result is 122824.027421. These are validation scores, not Kaggle scores. See [STATUS.md](STATUS.md) for responsibilities and required submissions, and [the experiment note](experiments/resnet_mlp/EXPERIMENT_REPORT.md) for comparisons and limitations.

## Files and data

```text
COMP90086_Project/
├── README.md
├── docs/                 Official PDF and plan; internal disclosure record
├── data/                 comp-90086-2026.zip (not in Git)
├── backups/              Original and cleanup archives (not in Git)
└── house_project/
    ├── audit.py
    ├── resnet_ridge.py
    ├── mlp_regression.py
    ├── predict_ridge.py
    ├── verify_existing.py
    ├── README.md
    ├── STATUS.md
    ├── requirements.txt
    ├── experiments/resnet_mlp/
    └── results/
```

The original scripts read ../data/comp-90086-2026.zip relative to their own location. ZIP members are house_dataset/train.csv, test.csv, sample_solution.csv and train/ and test/ image directories. No extraction or hardcoded machine paths are needed. Raw data, features, model weights and images are excluded from Git and must be obtained from the restricted handover or regenerated.

## Original audit and ResNet/Ridge workflow

The original requirements.txt/environment_versions.json preserve supplied package versions. The complete original environment, extraction and Ridge training have not been independently reproduced on this machine; the original hardware, Python version, weight checksum and complete training logs were not supplied. Installation commands for an isolated original environment:

```sh
cd house_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Use a separate reproduction copy before running commands that overwrite results:

1. `python audit.py` decodes images, screens duplicates, creates provisional group-aware folds and evaluates the mean baseline.
2. Review duplicate_candidates.csv and duplicate_review.jpg before accepting provisional folds. Preserve existing folds.csv for all current comparisons; Yijie's independent review is outstanding.
3. `python resnet_ridge.py` initializes official ResNet50 IMAGENET1K_V2, extracts missing feature caches and reruns nested Ridge. It may download weights even with cached features, and overwrites Ridge outputs.

The original Ridge script requires a prior ID-order check and omits the manually recorded improvement/fold-SD fields when rewriting its summary. Record installation failures rather than silently changing recorded versions.

For a read-only check, run `python3 verify_existing.py` from house_project. This uses the standard library to check ZIP CRCs, filenames, labels, duplicate groups/folds, feature shape/finiteness/ID order, baseline/Ridge scores and original backup agreement. It requires the raw ZIP, original backup and feature files, does not decode images or train, and prints JSON. It does not read handover_verification.json as an input.

## MLP comparison

Run the following commands from COMP90086_Project. The tested environment used Python 3.13 on macOS arm64. The local .venv-mlp is retained for development and excluded from Git; create a separate environment for reproduction:

```sh
python3.13 -m venv house_project/experiments/resnet_mlp/.venv
house_project/experiments/resnet_mlp/.venv/bin/python -m pip install -r house_project/experiments/resnet_mlp/requirements.txt
house_project/experiments/resnet_mlp/.venv/bin/python house_project/mlp_regression.py --check-only
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/test_protocol.py
house_project/experiments/resnet_mlp/.venv/bin/python house_project/mlp_regression.py --output house_project/results/resnet_mlp/reproduction
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/verify_run.py house_project/results/resnet_mlp/reproduction
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/plot_results.py house_project/results/resnet_mlp/reproduction
```

Default configuration: experiments/resnet_mlp/config_regularization_check.json. Existing output directories are rejected. Inputs are results/resnet50_train.npy, its ID CSV, folds.csv and the existing Ridge OOF/fold/summary files. No test features are used and no ResNet weights are downloaded for MLP training.

The retained run is results/resnet_mlp/run_20261008_regularization_check/. It contains 120 inner fits, 15 outer fits, three-seed OOF/fold results, selections, curves, error statistics, runtime, environment and plots. It took 148.68 seconds with one CPU thread, excluding installation/plotting. Feature storage is about 65.5 MB; conservatively allow at least 1 GB available memory. Peak memory was not measured; other machines may differ.

verify_run.py checks current numerical input hashes, group boundaries, inner selections and scores, preprocessing statistics and all 15 saved checkpoints. It does not require deleted documentation or source snapshots. Its source hashes remain descriptive run metadata; Git history and cleanup archives preserve older sources. After cloning, full model verification requires checkpoints from private sharing or a reproduction run. `--repeat-one-fit` additionally retrains fold zero and compares its predictions. The four protocol tests cover grouping, train-only scaling, deterministic fitting and rejection of reordered IDs.

plot_results.py reads the saved results. Add `--image-panels` to generate local validation panels; this additionally requires the raw ZIP. It reads labeled training images only. JPG panels and plot caches are excluded from Git.

## Prepared Kaggle baselines

Using the same numerical environment, run from COMP90086_Project:

```sh
house_project/experiments/resnet_mlp/.venv/bin/python house_project/predict_ridge.py --output house_project/results/submission_baselines_reproduction
```

Existing outputs are in results/submission_baselines/: mean_submission.csv, ridge_submission.csv and ridge_clipped_submission.csv, plus a fitted ridge.joblib and concise summary.json. All three CSVs contain exactly 3,000 rows in supplied test order, imageid/price columns and finite prices in thousand USD; exported values and restored-model predictions were checked. The full-data Ridge uses alpha=10000 because all five existing nested inner searches selected it. Input scaling is fitted on training features only; test features are used only for inference. Full-data fit/export took 7.78 seconds in the tested environment.

The clipped candidate uses training bounds 195–2000 and changes four test predictions; its validation diagnostic uses each outer training fold's own bounds. Preserve the original raw Ridge score. No Kaggle registration, rule acceptance or external submission was performed. This is a ResNet baseline, not the final cross-method selection. Use the correctly registered team and record which file is submitted.

## Final packaging

Build a separate code package, not a ZIP of this working repository. Include the model/experiment code used in the report, configuration, dependencies, a runnable README, necessary numerical results and the final imageid/price test prediction CSV. Exclude supplied images/raw ZIP, virtual environments, caches, backup archives and redundant internal workflow records. If omitting verification tools, update the README accordingly; if including them, include their required inputs or document regeneration.

The separate report must be an IEEE conference PDF with at most four A4 content pages and references extending at most to page five. The experiment Markdown is source material, not that final report. The ResNet baseline fit and test CSVs are prepared; final cross-method selection, the report PDF and Kaggle/Canvas submissions remain incomplete.
