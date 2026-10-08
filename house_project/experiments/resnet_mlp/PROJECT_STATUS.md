# Zihao's MLP comparison handover

Branch: zihao/resnet-mlp. Experiment date: 2026-10-08.

Completed: nested five-fold Ridge/MLP comparison on frozen ResNet features. Initial run: 60 inner/15 outer models. A documented inner-boundary review expanded the regularization grid: 120 inner/15 outer models. Three-seed OOF/fold scores, learning curves, checkpoints, environment, hashes, logs, error analysis and review records are saved.

Ridge MSE=119566.596431; primary MLP MSE=122824.027421, 2.7244% worse. Both additional seeds are worse. The expanded grid still selects alpha=100 in all folds, with exactly the same three OOF prediction vectors. Retain Ridge on the current ResNet features.

Four original protocol tests passed. All 15 checkpoints reproduce predictions, preprocessing statistics match their training partitions, and a primary-seed fold-zero refit reproduces predictions. Original run inputs were unchanged. Automated review does not replace Yijie's independent review.

The original implementation added mlp_regression.py, experiments/resnet_mlp/ and results/resnet_mlp/. The user subsequently requested English throughout, so shared documentation is now translated and updated. Numerical artifacts, responsibilities and original Ridge/audit training logic remain unchanged. Feature arrays, weights and image panels remain excluded from Git.

Yijie: independently review the original 18 candidate pairs, then complete DINOv2+Ridge on the same folds. Use the saved comparison tables without overwriting folds. DINOv2+MLP is not completed; decide jointly whether it is justified if DINOv2 becomes the selected feature representation.

Zihao: integrate genuine methods/results into the final report, maintain reproduction instructions and verify final model/predictions. Full-data fitting, test predictions, the final PDF, Kaggle/Canvas and individual assessments remain unfinished.

Submission distinction: README is required; experiment and audit Markdown files are supporting notes. The separate IEEE PDF is still required. Historical source snapshots accompany the verifier so working documents can be edited without changing old experimental provenance.
