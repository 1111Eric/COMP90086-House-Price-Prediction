# Initial protocol: Ridge versus a small MLP on ResNet-50 features

The configuration was fixed before the initial run on 2026-10-08. Hypothesis: frozen visual features may contain nonlinear price relationships that Ridge cannot express. A small MLP could reduce original-unit MSE, but high dimensionality and limited samples could also impair generalization.

Held constant: original labels, 8,000 training images, 2,048-dimensional ResNet50 IMAGENET1K_V2 caches, image order, detected duplicate groups, five outer folds, original price units and three group-aware inner folds. The reference is the existing nested Ridge OOF result. No features are re-extracted and no test features or labels are used.

Changed: Ridge is replaced by a one-hidden-layer ReLU MLP trained with Adam. Inner candidates are widths 32/64 and alpha 1/100. Learning rate is 0.001, batch size 128, maximum 160 epochs and patience 20 epochs without improvement. Input scaling and reversible target standardization use only the current training partition. Predictions are inverse-transformed before MSE evaluation in thousand USD. No log transform, clipping or price correction is applied.

For each outer training partition, GroupKFold(3) evaluates every configuration and epoch. Inner labels select hyperparameters and best epochs; these selected inner scores are not independent generalization estimates. Select the configuration by the sample-weighted average of the three inner best MSE values. Use their median best epoch count to refit from scratch on all outer training samples. Outer validation labels are used only for final scoring. MLP also searches epoch count, so its tuning budget differs from Ridge's.

Tuning seed: 90086. After fixing each outer configuration/epoch count, refit with seeds 90086, 90087 and 90088 to assess initialization and batch-order stability. Do not select the best seed using outer scores. Primary result: seed 90086 OOF MSE; also report the three-seed mean/SD and fold scores. This is stability conditional on selected configurations, not repeated splitting or full retuning.

Compare paired squared errors on the same validation images and summarize MSE/signed bias by true price band. Bootstrap existing OOF errors 2,000 times by duplicate group. This describes the current paired predictions, not retraining uncertainty, causal effects or universal superiority.

Save configuration, input/code hashes, environment, inner assignments, learning curves, selections, OOF/fold scores, checkpoints, runtime, price-band statistics and deterministic error examples. Existing output directories must not be overwritten. Review leakage, fairness, reproduction and conclusion limits.

References:

- [MLPRegressor documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html)
- [GroupKFold documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
- [Common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html)

The user explicitly confirmed full AI permission and authorized implementation/evaluation on 2026-10-08. Assistance covered code, execution checks and experiment documentation. Final disclosure follows course requirements.

This is an English translation. Exact original run-time source bytes are preserved in each run's historical_sources.json and checked against the original environment hashes; this editable translation is not presented as byte-identical to the original protocol.
