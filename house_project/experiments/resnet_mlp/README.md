# Ridge versus a small MLP on frozen ResNet features

Completed on 2026-10-08. Ridge OOF MSE is 119566.596431. The prespecified MLP primary seed, 90086, gives 122824.027421, a 2.72% increase. Both additional seeds are also worse. Retain Ridge as the preferred regressor on these ResNet features.

Results and limitations are in [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md); checks are in [REVIEW.md](REVIEW.md). [PROTOCOL.md](PROTOCOL.md) describes the initial run, [REGULARIZATION_CHECK_PROTOCOL.md](REGULARIZATION_CHECK_PROTOCOL.md) records the amendment, and [INITIAL_RESULTS.md](INITIAL_RESULTS.md) preserves the first-run account. The user confirmed AI permission on 2026-10-08; the assistance record remains in the protocol.

## Installation

Run from the COMP90086_Project root. The actual experiment used Python 3.13 on macOS arm64. Create an isolated environment:

```sh
python3.13 -m venv house_project/experiments/resnet_mlp/.venv
house_project/experiments/resnet_mlp/.venv/bin/python -m pip install -r house_project/experiments/resnet_mlp/requirements.txt
```

The local execution environment was .venv-mlp, excluded from Git. The commands above do not depend on it. Exact installed versions and platform/Python information are recorded in each run's installed_requirements.txt and environment.json.

## Inputs and reproduction

Obtain house_project/results/resnet50_train.npy through the private team handover and use its tracked resnet50_train_ids.csv. Other inputs are folds.csv, ridge_oof.csv, ridge_fold_results.csv and ridge_summary.json in the same results directory. The experiment needs no test features, weight download or image feature extraction. Default inputs resolve relative to mlp_regression.py.

The expanded run is results/resnet_mlp/run_20261008_regularization_check/; the initial run is run_20261008/. Their OOF predictions are identical. Choose a new output directory; existing runs are not overwritten:

```sh
house_project/experiments/resnet_mlp/.venv/bin/python house_project/mlp_regression.py --check-only
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/test_protocol.py
house_project/experiments/resnet_mlp/.venv/bin/python house_project/mlp_regression.py --config house_project/experiments/resnet_mlp/config_regularization_check.json --output house_project/results/resnet_mlp/reproduction
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/verify_run.py house_project/results/resnet_mlp/reproduction --repeat-one-fit
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/plot_results.py house_project/results/resnet_mlp/reproduction
```

Verification prints JSON; saved historical checks are in verification.json. The expanded run fitted 120 inner and 15 outer models in 148.68 seconds; the initial run fitted 60 inner and 15 outer models in 65.92 seconds. Both used one CPU thread. Times include fitting, saving and analysis, but exclude installation and plotting. Training features occupy about 65.5 MB. Allow at least 1 GB of available memory as a conservative recommendation; peak memory was not measured and runtime is machine-dependent.

Outputs include learning curves, inner assignments/scores/selections, three-seed OOF and fold results, paired errors, price-band statistics, ranked examples, summary, environment, logs and statistical plots. Fifteen outer models are saved under checkpoints/, excluded from Git along with plotting caches. Full verification after cloning requires these separately shared models or a reproduction run.

Image panels additionally require the supplied data ZIP:

```sh
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/plot_results.py house_project/results/resnet_mlp/reproduction --image-panels
```

Only labeled training/validation images are read. Generated JPG panels are ignored by Git. Statistical plot PDFs remain tracked.

## Editable documents and historical provenance

historical_sources.json preserves exact run-time code, configuration and protocol bytes as base64 records, each anchored to the SHA-256 already recorded in environment.json. Base64 is a storage encoding, not encryption. The original Chinese protocol is preserved as historical source evidence while the current documents are English.

verify_run.py checks historical source bytes and current numerical inputs separately. Editing, translating or renaming current prose does not invalidate old results. Changing an input feature, fold or prediction remains detectable. Future runs automatically save their own snapshots. Historical snapshots are part of this verification workflow and should accompany it in a reproduction package. Existing scores, environment records and original verification reports were not rewritten.

## Collaboration and submission

MLP development added dedicated source, experiment and result paths on zihao/resnet-mlp without changing existing numerical artifacts. The subsequent English revision updates shared documentation at the user's request, so coordinate those files with Yijie when merging. DINOv2 implementation and independent duplicate review remain Yijie's responsibilities.

A runnable README is officially required in the code submission. EXPERIMENT_REPORT.md and REVIEW.md are supporting research/audit notes, not additional mandatory reports. Integrate relevant methods/results into the separate IEEE PDF, whose content is limited to four A4 pages with references extending to page five. Preserve code, configurations and required reproduction files; exclude supplied images. This comparison does not complete DINOv2+MLP, final full-data training or Kaggle submission.
