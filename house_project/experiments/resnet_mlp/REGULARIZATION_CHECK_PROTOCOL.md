# Regularization-range check after review

On 2026-10-08, the initial run was complete and its outer scores had been observed. All five outer training partitions selected the largest initial inner alpha candidate, 100. Add 10 and 1000 to obtain the grid 1, 10, 100, 1000, checking an intermediate order of magnitude and stronger regularization. Width, learning rate, epoch limit, folds, scaling and tuning/evaluation seeds remain unchanged.

This is an amendment motivated by the inner search boundary, not a claim that the expanded grid was registered before the initial run. Preserve the initial files and write the new run to run_20261008_regularization_check. Report the expanded grid's inner selection rather than choosing between the two runs using outer scores. Do not extend widths, learning rates or seeds further in this comparison. Selecting an interior alpha alleviates the tested boundary issue but does not establish a global optimum.

The outer folds have been observed during method development. These are development-stage CV results, not a fresh independent holdout. Independent evaluation would be needed to quantify the complete development process's selection bias. No public leaderboard tuning or test-label lookup is used.
