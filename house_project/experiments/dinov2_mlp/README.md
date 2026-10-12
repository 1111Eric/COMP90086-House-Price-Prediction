# Ridge versus a small MLP on DINOv2 features

This comparison uses Yijie's frozen facebook/dinov2-base CLS features, revision f9e44c814b77203eaa57a6bdbbd535f21ede1415. Five unmodified input/result records were imported from yijie/dinov2-ridge commit 9345238; the branch was not merged. The recorded historical Ridge OOF MSE is 93953.761616.

## Inputs and current execution status

Formal evaluation has not run: dinov2_train.npy is not available on this machine. Obtain the existing training cache from restricted team storage and place it in house_project/results/dinov2/. No test cache is needed. Expected shape is (8000,768), dtype float32, SHA256 9116ac87aa4e20ff3656c9550e349dbfc5c6d9278851aac3d4394567917feb9d. The runner checks the stored metadata, checkpoint revision, source-fold checksum, row IDs, positive finite labels and group boundaries before creating outputs. Pilot caches are rejected. No feature re-extraction or test-label access is part of this experiment.

## Fixed comparison

Hypothesis: the selected DINOv2 representation may support nonlinear price relationships better than the earlier ResNet representation, but the MLP may still overfit or underperform Ridge. Keep the same labels, outer five folds, duplicate groups, original price units and three grouped inner partitions. Reuse the established MLP implementation rather than a separate trainer.

One hidden ReLU layer: 32/64 units; Adam learning rate 0.001; batch 128; alpha 0.1/1/10/100/1000/10000; maximum 160 epochs; patience 20. The extra adjacent alpha decades bracket the previous regularization search before observing any DINOv2 MLP outer result. Input and reversible target scaling are fitted on each relevant training subset. Inner validation selects configuration and epoch count; the median inner best epoch count determines full outer-training refits. Outer labels do not select parameters, epochs or seeds. Report boundary/epoch-cap selections as limitations rather than claiming a global optimum.

Tuning seed 90086; outer refits 90086/90087/90088. The primary result is 90086; all seed scores and fold results are reported without selecting a lucky seed. Seed stability is conditional on the selected configurations. No log-price transform, clipping, ensemble or augmentation is changed in this comparison.

Ridge is reevaluated in the same local environment as MLP because the historical Ridge used scikit-learn 1.9.1, while the tested local numerical environment uses 1.8.0. Retain the historical score separately. The same outer/inner splits and train-only StandardScaler/Ridge pipeline search alpha 1/10/100/1000/10000/100000/1000000. Ridge and MLP have different optimization/search budgets; this is a controlled practical comparison, not a proof that nonlinearity alone causes any difference.

## Execution

Use the numerical environment described in ../../README.md and dependencies in ../resnet_mlp/requirements.txt. From COMP90086_Project:

```sh
.venv-mlp/bin/python house_project/mlp_regression.py --encoder dinov2 --check-only
.venv-mlp/bin/python house_project/mlp_regression.py --encoder dinov2
.venv-mlp/bin/python house_project/experiments/resnet_mlp/verify_run.py house_project/results/dinov2_mlp/run_20261012
```

Use --output with a new directory for reproduction; existing results are never overwritten. The runner uses training features only. It will save the common-environment Ridge OOF/tuning/fold scores, MLP OOF/selection/fold/seed scores, curves, environment, concise summary and validation error statistics. Model files remain excluded from Git. No separate workflow or translation reports are generated. If figures are needed, the existing ../resnet_mlp/plot_results.py also selects the matching same-environment Ridge results for this encoder.

The retained ResNet run is unchanged. Existing models can be checked with the same verifier; four original protocol tests plus pilot-cache rejection and a synthetic grouped Ridge-reference test cover the adapter. These checks do not constitute completed DINOv2 evaluation. Numerical training and conclusions require the missing original cache.
