# Ridge versus a small MLP on DINOv2 features

This comparison uses Yijie's frozen facebook/dinov2-base CLS features, revision f9e44c814b77203eaa57a6bdbbd535f21ede1415. Five unmodified input/result records were imported from yijie/dinov2-ridge commit 9345238; the branch was not merged. The recorded historical Ridge OOF MSE is 93953.761616.

## Inputs and execution status

Completed on 2026-10-13 after restoring dinov2_train.npy from Yijie's commit 88be3ce. The cache passed shape (8000,768), float32, finite-value, row-ID, source-fold and SHA256 checks. The feature checksum is 9116ac87aa4e20ff3656c9550e349dbfc5c6d9278851aac3d4394567917feb9d. The file remains excluded from this branch's Git index. No test cache, feature extraction or test labels were used.

The same numerical environment reevaluated Ridge before MLP. Its score 93953.762967 differs from Yijie's recorded 93953.761616 by only 0.001351; all five Ridge folds still select alpha 1000. The original result files remain unchanged.

## Fixed comparison

Hypothesis: the selected DINOv2 representation may support nonlinear price relationships better than the earlier ResNet representation, but the MLP may still overfit or underperform Ridge. Keep the same labels, outer five folds, duplicate groups, original price units and three grouped inner partitions. Reuse the established MLP implementation rather than a separate trainer.

One hidden ReLU layer: 32/64 units; Adam learning rate 0.001; batch 128; alpha 0.1/1/10/100/1000/10000; maximum 160 epochs; patience 20. The extra adjacent alpha decades bracket the previous regularization search before observing any DINOv2 MLP outer result. Input and reversible target scaling are fitted on each relevant training subset. Inner validation selects configuration and epoch count; the median inner best epoch count determines full outer-training refits. Outer labels do not select parameters, epochs or seeds. Report boundary/epoch-cap selections as limitations rather than claiming a global optimum.

Tuning seed 90086; outer refits 90086/90087/90088. The primary result is 90086; all seed scores and fold results are reported without selecting a lucky seed. Seed stability is conditional on the selected configurations. No log-price transform, clipping, ensemble or augmentation is changed in this comparison.

Ridge is reevaluated in the same local environment as MLP because the historical Ridge used scikit-learn 1.9.1, while the tested local numerical environment uses 1.8.0. Retain the historical score separately. The same outer/inner splits and train-only StandardScaler/Ridge pipeline search alpha 1/10/100/1000/10000/100000/1000000. Ridge and MLP have different optimization/search budgets; this is a controlled practical comparison, not a proof that nonlinearity alone causes any difference.

## Execution

Use the numerical environment described in ../../README.md and dependencies in ../resnet_mlp/requirements.txt. From COMP90086_Project:

```sh
.venv-mlp/bin/python house_project/mlp_regression.py --encoder dinov2 --check-only
.venv-mlp/bin/python house_project/mlp_regression.py --encoder dinov2 --output house_project/results/dinov2_mlp/reproduction
.venv-mlp/bin/python house_project/experiments/resnet_mlp/verify_run.py house_project/results/dinov2_mlp/reproduction
```

Use --output with a new directory for reproduction; existing results are never overwritten. The recorded run is in ../../results/dinov2_mlp/run_20261013/. The runner uses training features only and saves the common-environment Ridge OOF/tuning/fold scores, MLP OOF/selection/fold/seed scores, curves, environment, concise summary and validation error statistics. Model files remain excluded from Git. No separate workflow or translation reports are generated. If figures are needed, the existing ../resnet_mlp/plot_results.py also selects the matching same-environment Ridge results for this encoder.

The retained ResNet run is unchanged. Existing models can be checked with the same verifier; four original protocol tests plus pilot-cache rejection and a synthetic grouped Ridge-reference test cover the adapter. These tests supplement, rather than substitute for, the completed real-cache evaluation below. The run summary contains the executed verification result, avoiding a separate audit document.

## Results and decision limits

| Method / seed | OOF MSE | Fold MSE sample SD |
|---|---:|---:|
| Ridge, matched environment |93953.762967|2754.062171|
| MLP 90086, prespecified primary |92708.803720|3323.742732|
| MLP 90087 |92653.333303|2315.802477|
| MLP 90088 |92932.915450|4173.551157|

The primary MLP reduces MSE by 1.3251%; all three fixed seeds improve on Ridge. Mean seed MSE is 92765.017491, sample SD 148.025455. No best seed was selected or seed predictions averaged into a new model. The primary seed improves all five outer fold scores. Selected widths are 32/32/32/32/64, alpha 10 in every fold, and refit epochs 33/25/55/33/13. Alpha is interior to the grid; none of 180 inner MLP fits hits the 160-epoch cap. These are limited tested configurations, not globally optimal neural architectures.

A descriptive duplicate-group bootstrap interval for primary MLP-minus-Ridge MSE is [-2667.341689,251.834288]. It includes zero, so do not claim a clear population-level statistical advantage. This interval conditions on existing OOF predictions, does not account for retraining or overlapping CV training sets, and is not used to select the model. Seed stability also conditions on configuration selection using seed 90086.

Primary MLP MSE is lower in the <400 and 400–<700 price bands (69037.77/41017.97 versus Ridge 74519.10/46110.68), but higher in 700–<1000 and >=1000 (46547.63/318755.53 versus 41459.50/315228.79). There is no uniform improvement across prices. Signed residuals conditioned on true price do not alone establish miscalibration. A descriptive regression of true price on OOF prediction has slope/intercept 0.9745/18.01 for Ridge and 0.9918/9.42 for MLP; neither diagnostic proves subgroup or nonlinear calibration. No calibration correction was applied.

The runner fitted 180 inner and 15 outer MLP models, plus 105 inner and 5 outer Ridge models, in 91.44 seconds using one CPU thread on macOS arm64/Python 3.13. This includes saving and paired analysis, excluding plotting, installation and subsequent verification. Package versions and input/code hashes are in environment.json. Peak memory was not measured.

Verification passed numerical input hashes, grouped boundaries, inner score/epoch selections, training-only scaling, all 15 MLP and 5 Ridge restored-model predictions, OOF/fold scores and a fresh fold-zero primary MLP refit (predictions reproduced within 1e-10). All prior ResNet results and its numerical MLP functions were preserved. This is implementation/artifact review, not an independent teammate review or a guarantee of marks.

Treat MLP as a modestly better candidate on current CV, while retaining Ridge as a simple baseline and possible complementary ensemble member. Subsequent flip/log-target comparisons must use a fixed regressor within each controlled comparison; the current small gain does not establish which complete final pipeline is best. At the time of this comparison, no full-data DINOv2 model or test predictions had been generated.

## Full-data candidate submission

The separate full-data fit on 14 October used the same fixed MLP grid and tuning seed. Grouped three-fold validation within all 8,000 labelled images selected 32 hidden units, alpha 10 and 22 epochs (median of the three selected inner best epochs). The inner MSE of 91616.701391 is a tuning score, not an independent test or Kaggle score. The final model was then fitted on all 8,000 training features and applied to Yijie's 3,000 original-image test features. No test labels were used.

Run from `COMP90086_Project` with the original data ZIP, verified training cache and test cache in their documented locations:

```sh
.venv-mlp/bin/python house_project/experiments/dinov2_mlp/generate_submission.py --check-only
.venv-mlp/bin/python house_project/experiments/dinov2_mlp/generate_submission.py --output house_project/results/dinov2_mlp/new_full_train_submission
```

The recorded CSV is `house_project/results/dinov2_mlp/full_train_submission/submission.csv`. Its 3,000 unique IDs match `test.csv` and `sample_solution.csv` in order; columns are `imageid,price`, and every prediction is finite and positive. The same directory contains the inner-fold scores, selected configuration and checksums. `model.joblib` is ignored by Git. This is a candidate submission file; a later screenshot shows completed Kaggle entries, but this repository does not yet record which file produced each public score.

For a DINOv2 Ridge candidate using the same verified feature cache, run `generate_submission.py --regressor ridge`. It applies the existing StandardScaler/Ridge alpha grid with grouped three-fold training-only selection, then refits on all 8,000 labels. The recorded output is `house_project/results/dinov2_ridge/full_train_submission/submission.csv`. Alpha 1000 was selected; its inner MSE of 93527.508382 is a tuning score. One negative raw test prediction was floored to zero because sale prices cannot be negative; this does not establish a better validation score. All 3,000 IDs and prices passed saved-file checks. Confirm Kaggle file-to-score attribution from the submission history before reporting either public score for a model.
