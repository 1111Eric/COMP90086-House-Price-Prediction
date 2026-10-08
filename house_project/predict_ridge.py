"""Fit the validated frozen-feature Ridge baseline and generate test CSVs."""
import argparse
import json
from pathlib import Path
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/submission_baselines')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory; existing predictions are never overwritten')
    results = ROOT/'results'
    folds = pd.read_csv(results/'folds.csv')
    with zipfile.ZipFile(ROOT.parent/'data/comp-90086-2026.zip') as archive:
        train = pd.read_csv(archive.open('house_dataset/train.csv'))
        test = pd.read_csv(archive.open('house_dataset/test.csv'))
        sample = pd.read_csv(archive.open('house_dataset/sample_solution.csv'))
    if list(sample.columns) != ['imageid', 'price']:
        raise ValueError('Unexpected sample solution format')
    for column in ['imageid', 'price']:
        if not np.array_equal(folds[column].to_numpy(), train[column].to_numpy()):
            raise ValueError('Training fold order/labels disagree with supplied CSV')
    if not np.array_equal(sample.imageid, test.imageid):
        raise ValueError('Sample and test ID order differ')
    features = {}
    for split, table, count in [('train', train, 8000), ('test', test, 3000)]:
        ids = pd.read_csv(results/f'resnet50_{split}_ids.csv')
        values = np.load(results/f'resnet50_{split}.npy', allow_pickle=False)
        if len(table) != count or not table.imageid.is_unique:
            raise ValueError('Invalid supplied IDs/count for ' + split)
        if not np.array_equal(ids.imageid, table.imageid):
            raise ValueError('Feature ID order differs for ' + split)
        if values.shape != (count, 2048) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError('Invalid frozen feature array for ' + split)
        features[split] = values
    y = train.price.to_numpy(dtype=np.float64)
    if not np.isfinite(y).all() or not (y > 0).all():
        raise ValueError('Invalid training prices')
    selected = pd.read_csv(results/'ridge_fold_results.csv')
    if len(selected) != 5 or set(selected.fold) != set(range(5)) or selected.alpha.nunique() != 1:
        raise ValueError('Outer inner-search selections differ; define a full-data tuning rule before inference')
    alpha = float(selected.alpha.iloc[0])
    started = time.perf_counter()
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    with threadpool_limits(limits=1):
        model.fit(features['train'], y)
        predictions = model.predict(features['test']).astype(np.float64)
    if predictions.shape != (3000,) or not np.isfinite(predictions).all():
        raise ValueError('Invalid test predictions')
    args.output.mkdir(parents=True)
    checkpoint = args.output/'ridge.joblib'
    joblib.dump(model, checkpoint)
    with threadpool_limits(limits=1):
        restored = joblib.load(checkpoint).predict(features['test']).astype(np.float64)
    np.testing.assert_array_equal(predictions, restored)
    variants = {'mean_submission.csv': np.full(3000, y.mean()),
                'ridge_submission.csv': predictions,
                'ridge_clipped_submission.csv': np.clip(predictions, y.min(), y.max())}
    for name, values in variants.items():
        frame = pd.DataFrame({'imageid': test.imageid, 'price': values})
        path = args.output/name
        frame.to_csv(path, index=False)
        check = pd.read_csv(path)
        assert list(check.columns) == ['imageid', 'price'] and len(check) == 3000
        assert np.array_equal(check.imageid, test.imageid)
        assert np.isfinite(check.price).all()
        np.testing.assert_allclose(check.price, values, rtol=0, atol=1e-9)
    oof = pd.read_csv(results/'ridge_oof.csv')
    for column in ['imageid', 'price', 'fold']:
        np.testing.assert_array_equal(oof[column], folds[column])
    clipped_oof = oof.prediction.to_numpy(copy=True)
    for fold in range(5):
        fit = folds.fold.to_numpy() != fold
        valid = ~fit
        clipped_oof[valid] = np.clip(clipped_oof[valid], y[fit].min(), y[fit].max())
    summary = {'method': 'frozen ResNet50 IMAGENET1K_V2 features + StandardScaler + Ridge',
               'alpha': alpha, 'alpha_selection': 'All five existing nested inner searches selected the same alpha',
               'n_train': 8000, 'n_test': 3000, 'price_unit': 'thousand USD',
               'training_mean': float(y.mean()), 'training_price_bounds': [float(y.min()), float(y.max())],
               'ridge_oof_mse_original': float(np.mean((y-oof.prediction.to_numpy())**2)),
               'ridge_oof_mse_training_fold_clipped': float(np.mean((y-clipped_oof)**2)),
               'test_prediction_range_raw': [float(predictions.min()), float(predictions.max())],
               'test_predictions_changed_by_clipping': int(np.count_nonzero(variants['ridge_clipped_submission.csv'] != predictions)),
               'fit_and_export_seconds': time.perf_counter()-started,
               'checkpoint_roundtrip': 'passed', 'csv_checks': 'passed',
               'kaggle_submission_performed': False, 'final_project_model_selected': False}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
