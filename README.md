# COMP90086 House Price Prediction

Private project repository for Zihao Luo and Yijie Wang.

Code, execution instructions and existing validation results are in [house_project/README.md](house_project/README.md). Current responsibilities and pending tasks are recorded in [house_project/PROJECT_STATUS.md](house_project/PROJECT_STATUS.md). Official requirements and their evidence mapping are in [docs/REQUIREMENTS_MAP.md](docs/REQUIREMENTS_MAP.md).

Mean baseline OOF MSE: 156686.944041; frozen ResNet-50 + nested Ridge OOF MSE: 119566.596431; frozen DINOv2 ViT-B/14 + nested Ridge OOF MSE: 93953.761616. These are validation results, not Kaggle scores.

The completed DINOv2 experiment, its reproduction commands and environment requirements are documented in [house_project/experiments/dinov2/README.md](house_project/experiments/dinov2/README.md). Its CSV/JSON artifacts are in `house_project/results/dinov2/`. The MSE is 21.42% lower than the historical ResNet-50 OOF result; both use the same folds and nested tuning protocol, but their recorded scikit-learn versions differ.

The [horizontal-flip averaging and fixed ensemble experiment](house_project/experiments/dinov2_flip_avg/README.md) uses the same DINOv2/Ridge protocol and environment. Flip-averaged features achieve OOF MSE **93283.947164**, a **0.71%** reduction relative to original DINOv2. Three predefined 50/50 prediction ensembles were evaluated; none beats flip-averaged DINOv2 alone. Results are in `house_project/results/dinov2_flip_avg/`.

The [original/log-price comparison](house_project/experiments/dinov2_log_price/README.md) keeps those features and validation settings fixed. Direct natural-log training with exp inversion yields original-unit OOF MSE **96563.721671**, **3.52% higher** than original-price training. This controlled Ridge comparison therefore retains original-price targets. Results are in `house_project/results/dinov2_log_price/`.

Raw data, images (including duplicate_review.jpg), archives, cached NPY/NPZ features and weights are intentionally excluded from Git. Obtain these from the restricted team handover and preserve the documented directory layout. In particular, place the supplied ZIP at data/comp-90086-2026.zip and feature caches in house_project/results/ alongside their tracked ID CSVs. Running verify_existing.py requires the excluded raw ZIP, backup ZIP, image preview and feature files; a fresh Git clone alone is insufficient for that complete check.

Small result CSV/JSON files, including folds and image ID mappings, remain tracked. The original handover verification JSON describes the full local handover snapshot, not the contents of a Git clone.

Course AI assistance permission remains unconfirmed in the supplied course materials. Do not treat repository synchronization as confirmation of that permission. The original synchronization added no experiments or external course submissions. Subsequent AI-assisted DINOv2 code preparation, local feature extraction and Ridge evaluation are recorded in the experiment documentation; this branch does not include a final full-data model or Kaggle predictions.
