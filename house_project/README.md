# COMP90086 house-price prediction

The 2026-10-07 handover organized existing artifacts and checked paths and saved results without retraining. The subsequent ResNet-feature Ridge/MLP comparison is completed and documented in [its README](experiments/resnet_mlp/README.md). The original handover README and code remain in ../backups/COMP90086_phase1_results.zip.

## Layout and input

```text
COMP90086_Project/
├── docs/       Official PDF, completed plan and requirements mapping
├── data/       Original comp-90086-2026.zip; extraction is unnecessary
├── backups/    Unmodified phase-one archive
└── house_project/
    ├── audit.py
    ├── resnet_ridge.py
    ├── mlp_regression.py
    ├── verify_existing.py
    ├── README.md
    ├── DATA_REPORT.md
    ├── PROJECT_STATUS.md
    ├── requirements.txt
    ├── environment_versions.json
    ├── experiments/resnet_mlp/
    └── results/
```

The original scripts resolve ../data/comp-90086-2026.zip relative to their own location. Archive members are house_dataset/train.csv, test.csv, sample_solution.csv and the train/ and test/ image directories. There are no hardcoded local absolute paths.

## Read-only handover checks

From house_project:

```sh
python3 verify_existing.py
```

This standard-library check validates archive CRCs, image filenames/CSV alignment, positive finite labels, folds, duplicate groups, feature shape/finiteness/ID order, saved OOF and fold MSE, original result-file agreement with the backup, and Python syntax. It prints JSON without decoding images, downloading weights or training. Editable prose is not required to remain byte-identical to the original backup. Previous verification reports remain historical records.

Feature arrays total approximately 90 MB. The check requires the excluded raw archive, backup, features and original result files; a Git clone alone is insufficient. Peak memory was not measured.

## Original extraction and Ridge workflow

requirements.txt and environment_versions.json preserve the original recorded versions. The original Python version, hardware, weight checksum and complete training logs were not supplied. Installation of the full original environment and end-to-end extraction/Ridge reproduction has not been verified on this machine. Use an isolated environment and record version failures rather than silently substituting dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Use a reproduction copy to protect existing artifacts:

1. `python audit.py` decodes all images, screens duplicates, creates provisional folds and evaluates the mean baseline. It overwrites corresponding result files.
2. Review duplicate_candidates.csv and duplicate_review.jpg, record reviewer/date/decisions, and accept the provisional folds only after review. The existing folds.csv is already fixed; do not silently replace it.
3. `python resnet_ridge.py` initializes ResNet50 IMAGENET1K_V2, extracts missing feature caches and always reruns nested Ridge, overwriting its result files. It may download weights even if the caches exist.

The original Ridge script does not itself check cached feature ID order; verify the caches before using them. Its regenerated summary omits the existing improvement and fold-SD fields. These remain limitations of the original script, not verified fixes.

## Existing evaluation

- Seed 90086; fixed five folds with 1,600 images each; detected training duplicate groups stay within one fold.
- Mean baseline predictions use only each outer training partition's mean.
- Frozen ResNet50 IMAGENET1K_V2 features: train=(8000,2048), test=(3000,2048), float32, accompanied by ID CSVs.
- Ridge uses three inner GroupKFold splits and a StandardScaler/Ridge Pipeline. Alpha grid: 1, 10, 100, 1000, 10000, 100000, 1000000.
- Mean OOF MSE=156686.944041; Ridge=119566.596431, a 23.69% reduction. MLP primary OOF MSE=122824.027421, 2.7244% worse than Ridge.
- Prices are in thousand USD; MSE is in (thousand USD)^2. These are validation scores, not Kaggle scores.
- The 63-bit pHash threshold is Hamming distance <=4. All 18 candidates still require Yijie's independent review; different views of the same house may remain undetected.

## Submission and assistance

A final full-data model, test-price prediction CSV, final IEEE PDF and Kaggle/Canvas submissions are not complete. Test feature arrays are not test predictions. Exclude supplied images and the raw ZIP from the final code package. Include runnable model code, predictions, a README and required reproduction files.

The user confirmed AI permission on 2026-10-08. Assistance includes organization, code review and implementation, experiment execution and documentation. Preserve the record and follow the course's disclosure requirements.
