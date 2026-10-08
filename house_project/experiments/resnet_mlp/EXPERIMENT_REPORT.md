# Ridge versus a small MLP: experimental results

Experiment date: 2026-10-08. Inputs are 8,000 fixed training samples and frozen 2,048-dimensional ResNet50 IMAGENET1K_V2 features. The primary metric is OOF MSE in original price units, (thousand USD)^2. Original labels, features, folds and Ridge results are unchanged. Test features and labels are not used.

This note reports the expanded regularization check. The initial run and its original protocol are retained in Git history and ../backups/cleanup_20261008.zip, relative to house_project. Expansion did not change selected models or any of the three OOF prediction vectors. This is a supporting note, not the final IEEE report PDF.

## Main results

| Method / seed | OOF MSE | Sample SD of five fold MSE values |
|---|---:|---:|
| Mean baseline, existing result | 156686.944041 | 2438.235801 |
| Ridge, existing nested evaluation | 119566.596431 | 3455.902964 |
| MLP, 90086, prespecified primary result | 122824.027421 | 3928.675026 |
| MLP, 90087 | 124232.266272 | 4622.390664 |
| MLP, 90088 | 124752.165939 | 4054.029662 |

Primary MLP MSE exceeds Ridge by 3257.430990, or 2.7244%. All three seeds are worse; their mean MSE is 123936.153210 and sample SD is 997.592975. No best seed is selected and averaged seed predictions are not evaluated as an ensemble. MLP improves on the mean baseline but does not justify replacing Ridge.

| Outer fold | Selected width | Alpha | Refit epochs | Ridge MSE | Primary MLP MSE |
|---|---:|---:|---:|---:|---:|
| 0 | 32 | 100 | 7 | 123615.812274 | 125455.752998 |
| 1 | 64 | 100 | 4 | 118271.928839 | 123690.718200 |
| 2 | 32 | 100 | 8 | 122686.940711 | 127369.480726 |
| 3 | 32 | 100 | 7 | 115465.745999 | 119525.885418 |
| 4 | 32 | 100 | 5 | 117792.554332 | 118078.299764 |

Primary MLP is worse in all five folds. Duplicate-group bootstrap of existing paired OOF errors gives a descriptive 95% interval of [2002.972222, 4528.879382] for MLP-minus-Ridge MSE. MLP has smaller squared error on 46.3625% of images. The interval excludes retraining, changed splits and overlapping CV training sets; it is not a complete generalization-significance test.

## Method and rationale

Ridge is regularized linear regression on standardized frozen features. The MLP has one ReLU hidden layer of 32 or 64 units and a linear output, with 65,601 or 131,201 parameters. Nonlinearity can express combinations of visual features, but parameter counts exceed sample count, motivating restricted capacity, regularization and training-duration selection within validation.

StandardScaler is fitted only on each training partition. The MLP also reversibly standardizes targets using training mean/SD to improve Adam's numerical conditioning. Predictions are inverse-transformed for original-unit MSE. No logarithmic targets, additional features, augmentation or clipping are used. Training in standardized units remains a squared-error objective; regularization and optimization differ from Ridge, so this is a practical regressor comparison rather than an isolation of nonlinearity alone.

Each outer training set contains 6,400 samples. Three-fold GroupKFold prevents duplicate groups from crossing inner partitions. Search widths 32/64 and alpha 1/10/100/1000, using Adam with learning rate 0.001, batch size 128, at most 160 epochs and patience 20 without validation-MSE improvement. Inner scores select configuration and best epochs; outer labels do not select the model. Choose configuration by the sample-weighted mean of three inner best scores, then refit all outer training data for their median best epoch count before scoring 1,600 held-out samples.

Epoch transfer is a reproducible heuristic, not a guarantee of the optimal duration on a larger training set. Inner minima are selected scores, not independent generalization estimates. Ridge and MLP have different optimization and search budgets.

## Regularization and optimization

Mean inner best MSE across five outer partitions:

| Width | Alpha | Mean inner MSE, for selection only |
|---|---:|---:|
| 32 | 1 | 170265.751706 |
| 32 | 10 | 129275.439955 |
| 32 | 100 | 121517.291924 |
| 32 | 1000 | 136496.084300 |
| 64 | 1 | 144077.162665 |
| 64 | 10 | 129327.643566 |
| 64 | 100 | 122176.181992 |
| 64 | 1000 | 134785.916589 |

At a fixed width, alpha=100 outperforms weaker tested regularization. This supports the importance of regularization in this setup and is consistent with weakly regularized high-dimensional models generalizing poorly; it does not establish the causal mechanism. Logged training objectives include L2 penalties and are not original-unit training MSE.

The initial four candidates all selected boundary alpha=100. After review, add 10 and 1000 with an explicit amendment; initial outer results had already been observed. The expanded grid was not prespecified before the first run, and the better outer-scoring run is not selected retrospectively. None of the 120 inner fits reaches the 160-epoch cap. Every fold still selects the now-interior alpha=100, with 4–8 refit epochs, and all three OOF vectors are identical to the initial run. Alpha=1000 does not improve inner results. This alleviates the tested boundary issue without demonstrating a global optimum or a universal disadvantage of MLPs.

Because the outer folds were observed during development, these are development-stage CV results, not a fresh independent holdout. Nested selection protects each model's fitting/selection boundary but cannot remove research-process selection bias. The amendment did not improve outer scores and the initial evidence is retained.

## Quantitative error analysis

Primary-seed predictions use the same OOF samples. Bias is prediction minus true price: positive denotes overestimation.

| True price band, thousand USD | N | Ridge MSE | MLP MSE | Ridge bias | MLP bias |
|---|---:|---:|---:|---:|---:|
| <400 | 1685 | 109879.690069 | 122757.907965 | +294.175636 | +326.078283 |
| 400–<700 | 3031 | 44417.361979 | 40614.084924 | +127.139735 | +142.034248 |
| 700–<1000 | 2005 | 35384.525127 | 26273.549267 | −63.230568 | −68.734340 |
| >=1000 | 1279 | 442385.063835 | 469089.434530 | −590.974809 | −619.799630 |

MLP improves middle-price bands but worsens overestimation at low prices and underestimation at high prices. The >=1000 band represents 15.99% of samples and contributes 61.06% of MLP squared error, versus 59.15% for Ridge, identifying the high-price tail as a major error source.

True-price sample SD is 395.86, versus 187.87 for Ridge predictions and 149.14 for MLP. The price bands above condition on the true outcome, not on the predicted value. Their endpoint residuals and the smaller prediction variance do not by themselves establish miscalibration. With limited predictive information, squared-error predictors can concentrate around the mean, producing overestimation among low observed prices and underestimation among high observed prices even when predictions are reasonably calibrated. Limited information in the current image representation is a plausible interpretation; these statistics do not establish the cause or isolate a regularization effect.

A descriptive least-squares regression of true price on Ridge OOF prediction gives slope 1.025898 and intercept -18.459812 thousand USD; mean prediction-minus-price is -0.198448. These are close to identity in an aggregate linear diagnostic, but do not establish nonlinear, subgroup or price-range calibration. This regression is diagnostic only and is not used to recalibrate predictions. Both models still have substantial individual prediction errors. Original Ridge OOF includes two negative predictions and 14 below 195; MLP's minimum is 50.85. The reported experiment uses original predictions without clipping or score changes.

## Validation-image cases and interpretation limits

error_cases.csv ranks examples deterministically by error or model difference, six per category, rather than selecting favorable cases manually. Largest-error, improvement and deterioration panels were actually inspected.

- 2138.jpg, fold 2: true 1995.0, Ridge 381.7, MLP 551.6. The image shows a house with wooden exterior walls and a single-story appearance. MLP improves the estimate but still severely underestimates; visible appearance cannot establish whether the price is reasonable or its cause.
- 4214.jpg, fold 4: true 1999.0, Ridge 591.1, MLP 578.6. A close entrance/partial-building view provides limited evidence of total floor area.
- 935.jpg, fold 1: true 1995.0, Ridge 1074.3, MLP 772.3. The aerial view includes buildings, lawn and a pool and is a major deterioration case. It does not demonstrate a causal pool-price effect.
- 2581.jpg, fold 0: true 240.0, Ridge 1287.8, MLP 789.6. MLP reduces but does not resolve overestimation, illustrating uncertainty between exterior appearance and price.
- 6974.jpg, fold 0: true 1600.0, Ridge 301.1, MLP 659.4. The image primarily shows land with a red boundary annotation and little exterior-building information. Representation mismatch is plausible, but land/aerial categories have not been independently annotated and evaluated across the dataset.

These are local observations, not dataset-wide condition-effect estimates. There is no evidence that aerial views, lighting or occlusion causally explain aggregate errors. Individual photos do not supply transaction timing, precise location, interior condition or land/legal details. Prohibited original SoCal metadata was not added to test these explanations.

## Execution and conclusion

The expanded run fitted 120 inner and 15 outer models in 148.678132 seconds; the initial run fitted 60 inner and 15 outer models in 65.918992 seconds. Both used one CPU thread on macOS arm64, Python 3.13; package versions are in environment.json. Times include fitting, saving and paired analysis but exclude installation/plotting. Peak memory was not measured. Seed stability conditions on fixed selected configurations, without changing outer splits or repeating the full tuning process for each seed.

Retain Ridge as the primary regressor on these ResNet features. The contribution is a traceable comparison of the nonlinear-regression hypothesis and evidence of price-tail and prediction-concentration limitations, not a claimed leaderboard improvement. This does not establish MLP behavior on DINOv2 features. Full-data ResNet+Ridge baseline test predictions were prepared afterwards (results/submission_baselines/); no final model selection or Kaggle submission was completed.

## Subsequent diagnostics

After the comparison, read-only analysis found two negative Ridge OOF predictions and 14 below the training minimum. Clipping each held-out prediction to its own outer training fold's price range gives MSE 119488.698922, versus the unmodified 119566.596431. The reduction is about 0.0652%; this is a candidate postprocessing rule, not a replacement for the original score. Fold 1's training maximum is 1999.999; the other maxima are 2000, and all minima 195. Future test bounds must use training data only; observed training endpoints are not guaranteed bounds for future sale prices.

An equal-weight average of Ridge and primary-seed MLP OOF predictions gives MSE 119635.754673. The other seed averages give 120277.778073 and 120541.533372. These diagnostics do not support the tested equal-weight ensemble; they do not rule out every possible ensemble. No weights were tuned using these outer results.
