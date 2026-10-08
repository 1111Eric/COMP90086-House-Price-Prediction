# Data audit and mean-price baseline

The original audit decoded all 11,000 images and reported zero corrupt images. All training prices are finite and positive. There are 8,000 training images and 3,000 test images. Training prices have mean 720.648, median 639.9 and range 195–2000, in thousand USD.

Decoded-pixel SHA-256 identifies exact duplicates. A 63-bit non-DC DCT perceptual hash with Hamming distance at most four screens near duplicates. There are 18 candidate pairs, including six exact pairs and 11 cross-split pairs. The original visual review identified identical photographs or minor variants; Yijie's independent review is still outstanding. The screening does not guarantee detection of different views of the same property.

The training data contains 7,995 duplicate groups. Price-decile stratification and group-aware splitting produce five fixed folds of 1,600 images. Grouping prevents detected training duplicates from crossing validation folds. Cross-split matches are not used to copy test prices. Original labels are retained even when duplicate photographs have different prices.

The mean baseline uses the other four folds' mean for each validation fold. Overall OOF MSE is 156686.944041; the sample standard deviation of fold MSE is 2438.235801. MSE units are (thousand USD)^2.

Independent review should inspect all 18 candidate pairs, check group/fold consistency and feature ID order, independently recalculate OOF MSE, and follow the documented verification commands.

## ResNet-50 + Ridge

Frozen ResNet-50 IMAGENET1K_V2 features and official preprocessing produced float32 arrays with 2,048 dimensions for all 8,000 training and 3,000 test images. Ridge uses five outer folds and three group-aware inner folds. StandardScaler is fitted within the inner training partitions through a Pipeline. The alpha candidates are 1, 10, 100, 1000, 10000, 100000 and 1000000.

OOF MSE is 119566.596431, a 23.69% reduction from the mean baseline. The sample standard deviation of fold MSE is 3455.902964. These are validation results, not Kaggle scores.

The original report describes extending an initial alpha upper bound of 10000 to 1000000 because all folds selected the boundary. The initial search's complete logs were not supplied. Final parameters and scores are in ridge_fold_results.csv. No final full-data model or Kaggle submission has been completed.

## Subsequent MLP comparison

The completed ResNet-feature MLP comparison is documented in experiments/resnet_mlp/EXPERIMENT_REPORT.md. The primary seed's OOF MSE is 122824.027421, worse than Ridge by 2.7244%; both additional seeds are also worse. Expanding the regularization grid left all three seeds' OOF predictions unchanged.

AI assistance was not confirmed in the initial handover. The user explicitly confirmed permission on 2026-10-08. The assistance record is retained in the experiment protocol; final disclosure should follow course requirements.
