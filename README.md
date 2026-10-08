# COMP90086 House Price Prediction

Private project repository for Zihao Luo and Yijie Wang.

Code, execution instructions and existing validation results are in [house_project/README.md](house_project/README.md). Current responsibilities and pending tasks are recorded in [house_project/PROJECT_STATUS.md](house_project/PROJECT_STATUS.md). Official requirements and their evidence mapping are in [docs/REQUIREMENTS_MAP.md](docs/REQUIREMENTS_MAP.md).

This repository contains existing work only. Mean baseline OOF MSE: 156686.944041; frozen ResNet-50 + nested Ridge OOF MSE: 119566.596431. These are validation results, not Kaggle scores.

Raw data, images (including duplicate_review.jpg), archives, cached NPY/NPZ features and weights are intentionally excluded from Git. Obtain these from the restricted team handover and preserve the documented directory layout. In particular, place the supplied ZIP at data/comp-90086-2026.zip and feature caches in house_project/results/ alongside their tracked ID CSVs. Running verify_existing.py requires the excluded raw ZIP, backup ZIP, image preview and feature files; a fresh Git clone alone is insufficient for that complete check.

Small result CSV/JSON files, including folds and image ID mappings, remain tracked. The original handover verification JSON describes the full local handover snapshot, not the contents of a Git clone.

The user confirmed AI assistance permission on 2026-10-08. The ResNet Ridge/MLP comparison is completed and documented in [its experiment README](house_project/experiments/resnet_mlp/README.md). Final disclosure follows course requirements. No Kaggle or Canvas submission has been performed.
