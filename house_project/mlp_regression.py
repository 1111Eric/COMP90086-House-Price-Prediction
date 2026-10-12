"""Nested grouped evaluation of a small MLP on existing frozen image features."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'experiments/resnet_mlp/config_regularization_check.json'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def input_paths(result_dir, encoder='resnet50'):
    if encoder not in {'resnet50', 'dinov2'}:
        raise ValueError('Unsupported encoder')
    cache = result_dir if encoder == 'resnet50' else result_dir/'dinov2'
    return {'folds': result_dir/'folds.csv', 'features': cache/f'{encoder}_train.npy',
            'ids': cache/f'{encoder}_train_ids.csv', 'ridge': cache/'ridge_oof.csv',
            'ridge_folds': cache/'ridge_fold_results.csv', 'ridge_summary': cache/'ridge_summary.json',
            'metadata': cache/'dinov2_train_metadata.json' if encoder == 'dinov2' else None}


def load_inputs(result_dir, encoder='resnet50'):
    """Validate cache provenance, row order and shared validation boundaries."""
    paths = input_paths(result_dir, encoder)
    if not paths['features'].is_file():
        raise FileNotFoundError(f"Training feature cache required: {paths['features']}. No extraction was performed.")
    folds = pd.read_csv(paths['folds'])
    ids = pd.read_csv(paths['ids'])
    features = np.load(paths['features'], allow_pickle=False)
    ridge = pd.read_csv(paths['ridge'])
    if len(folds) != 8000 or not folds.imageid.is_unique or folds.isna().any().any():
        raise ValueError('Expected 8000 unique training IDs and a complete fold table')
    if not np.array_equal(ids.imageid.to_numpy(), folds.imageid.to_numpy()):
        raise ValueError('Feature IDs do not match folds in order')
    dimensions = 2048 if encoder == 'resnet50' else 768
    if features.shape != (8000, dimensions) or features.dtype != np.float32:
        raise ValueError(f'Expected float32 {encoder} features of shape (8000,{dimensions})')
    if not np.isfinite(features).all():
        raise ValueError('Non-finite features')
    if not np.isfinite(folds.price).all() or not (folds.price > 0).all():
        raise ValueError('Invalid prices')
    if folds.fold.value_counts().sort_index().to_dict() != {i: 1600 for i in range(5)}:
        raise ValueError('Unexpected fixed validation folds')
    if (folds.groupby('duplicate_group').fold.nunique() != 1).any():
        raise ValueError('Duplicate group crosses outer folds')
    for col in ['imageid', 'fold', 'price']:
        if not np.array_equal(folds[col].to_numpy(), ridge[col].to_numpy()):
            raise ValueError('Ridge OOF does not match folds: ' + col)
    if not np.isfinite(ridge.prediction).all():
        raise ValueError('Non-finite Ridge predictions')
    saved = json.loads(paths['ridge_summary'].read_text())
    if not np.isclose(mean_squared_error(folds.price, ridge.prediction), saved['oof_mse'], rtol=0, atol=1e-7):
        raise ValueError('Existing Ridge MSE disagrees with its summary')
    if encoder == 'dinov2':
        meta = json.loads(paths['metadata'].read_text())
        expected = {'model_id': 'facebook/dinov2-base', 'split': 'train', 'count': 8000,
                    'is_pilot': False, 'shape': [8000, 768], 'dtype': 'float32',
                    'feature_type': 'last_hidden_state[:, 0, :] (CLS)',
                    'source_csv_sha256': sha256(paths['folds']),
                    'feature_sha256': sha256(paths['features']),
                    'model_revision': saved['model_revision']}
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError('DINOv2 cache metadata mismatch: ' + key)
    return features, folds, ridge


def evaluate_ridge(features, folds, out):
    """Repeat nested Ridge in the exact environment used for the MLP comparison."""
    y = folds.price.to_numpy(dtype=np.float64)
    groups = folds.duplicate_group.to_numpy()
    pred = np.full(len(y), np.nan)
    results, tuning = [], []
    alphas = [1, 10, 100, 1000, 10000, 100000, 1000000]
    for fold in range(5):
        valid = folds.fold.to_numpy() == fold
        train = ~valid
        if set(groups[train]) & set(groups[valid]):
            raise ValueError('Group overlap in Ridge evaluation')
        started = time.perf_counter()
        search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                              {'ridge__alpha': alphas}, cv=grouped_splits(groups[train], 3),
                              scoring='neg_mean_squared_error', n_jobs=1, error_score='raise')
        search.fit(features[train], y[train])
        pred[valid] = search.predict(features[valid])
        path = out/'checkpoints'/f'ridge_fold_{fold}.joblib'
        joblib.dump(search.best_estimator_, path)
        results.append({'fold': fold, 'alpha': search.best_params_['ridge__alpha'],
                        'mse': float(mean_squared_error(y[valid], pred[valid])),
                        'seconds': time.perf_counter()-started, 'checkpoint_sha256': sha256(path)})
        for alpha, score in zip(alphas, search.cv_results_['mean_test_score']):
            tuning.append({'fold': fold, 'alpha': alpha, 'mean_inner_mse': float(-score)})
        print(f'RIDGE fold={fold} alpha={results[-1]["alpha"]} MSE={results[-1]["mse"]:.6f}', flush=True)
    if not np.isfinite(pred).all():
        raise ValueError('Incomplete Ridge OOF predictions')
    frame = folds[['imageid', 'fold', 'price']].copy()
    frame['prediction'] = pred
    frame.to_csv(out/'ridge_oof.csv', index=False)
    pd.DataFrame(results).to_csv(out/'ridge_fold_results.csv', index=False)
    pd.DataFrame(tuning).to_csv(out/'ridge_tuning.csv', index=False)
    return frame


def grouped_splits(groups, n_splits):
    splits = list(GroupKFold(n_splits).split(np.zeros(len(groups)), groups=groups))
    for train, valid in splits:
        if set(groups[train]) & set(groups[valid]):
            raise ValueError('Duplicate group crosses inner split')
    return splits


def scale_training(x, y):
    scaler = StandardScaler().fit(x)
    mean, sd = float(np.mean(y)), float(np.std(y))
    if sd <= 0 or not np.isfinite(sd):
        raise ValueError('Training targets have zero or invalid standard deviation')
    return scaler, mean, sd, scaler.transform(x), ((y - mean) / sd).astype(np.float32)


def make_mlp(width, alpha, seed, config):
    return MLPRegressor(
        hidden_layer_sizes=(int(width),), activation='relu', solver='adam',
        alpha=float(alpha), batch_size=int(config['batch_size']),
        learning_rate_init=float(config['learning_rate_init']),
        max_iter=1, early_stopping=False, shuffle=True,
        random_state=int(seed), tol=0, n_iter_no_change=config['max_epochs'] + 1,
    )


def predict(bundle, features):
    values = bundle['model'].predict(bundle['scaler'].transform(features))
    result = values.astype(np.float64) * bundle['target_sd'] + bundle['target_mean']
    if not np.isfinite(result).all():
        raise ValueError('Non-finite model predictions')
    return result


def fit_fixed(x, y, width, alpha, seed, epochs, config, curve_callback=None):
    """No validation labels accepted; epochs must be selected in inner CV."""
    scaler, mean, sd, xs, ys = scale_training(x, y)
    model = make_mlp(width, alpha, seed, config)
    for epoch in range(1, int(epochs) + 1):
        model.partial_fit(xs, ys)
        if curve_callback:
            curve_callback(epoch, float(model.loss_))
    return {'model': model, 'scaler': scaler, 'target_mean': mean,
            'target_sd': sd, 'epochs': int(epochs), 'seed': int(seed),
            'hidden_units': int(width), 'alpha': float(alpha)}


def inner_fit(x, y, xv, yv, width, alpha, seed, config, callback):
    scaler, mean, sd, xs, ys = scale_training(x, y)
    xvs = scaler.transform(xv)
    model = make_mlp(width, alpha, seed, config)
    best_mse, best_epoch, stale = float('inf'), 0, 0
    started = time.perf_counter()
    for epoch in range(1, config['max_epochs'] + 1):
        model.partial_fit(xs, ys)
        pv = model.predict(xvs).astype(np.float64) * sd + mean
        mse = float(mean_squared_error(yv, pv))
        if not np.isfinite(mse):
            raise ValueError('Non-finite inner MSE')
        callback(epoch, float(model.loss_), mse)
        if mse < best_mse:
            best_mse, best_epoch, stale = mse, epoch, 0
        else:
            stale += 1
        if stale >= config['patience']:
            break
    return {'best_mse': best_mse, 'best_epoch': best_epoch,
            'epochs_run': epoch, 'seconds': time.perf_counter() - started,
            'n_train': len(y), 'n_valid': len(yv),
            'reached_epoch_limit': epoch == config['max_epochs']}


def analyze(folds, ridge, oof, config, out):
    y = folds.price.to_numpy(dtype=np.float64)
    rp = ridge.prediction.to_numpy(dtype=np.float64)
    primary = oof[f'prediction_seed_{config["evaluation_seeds"][0]}'].to_numpy()
    error = pd.DataFrame({'imageid': folds.imageid, 'fold': folds.fold,
                          'duplicate_group': folds.duplicate_group, 'price': y,
                          'ridge_prediction': rp, 'mlp_prediction': primary,
                          'ridge_error': rp-y, 'mlp_error': primary-y,
                          'ridge_squared_error': (rp-y)**2,
                          'mlp_squared_error': (primary-y)**2})
    error['mlp_minus_ridge_squared_error'] = error.mlp_squared_error - error.ridge_squared_error
    error.to_csv(out/'paired_errors.csv', index=False)
    bins = [0, 400, 700, 1000, float('inf')]
    labels = ['<400', '400–<700', '700–<1000', '>=1000']
    error['price_band'] = pd.cut(y, bins, labels=labels, right=False)
    bands = []
    for name, table in error.groupby('price_band', observed=True):
        for model in ['ridge', 'mlp']:
            bands.append({'price_band': str(name), 'model': model, 'n':len(table),
                          'mse': float(table[model+'_squared_error'].mean()),
                          'mae': float(table[model+'_error'].abs().mean()),
                          'bias_prediction_minus_price': float(table[model+'_error'].mean())})
    pd.DataFrame(bands).to_csv(out/'price_band_metrics.csv', index=False)
    cases = []
    for category, indices in [
        ('largest_mlp_error', error.nlargest(6, 'mlp_squared_error').index),
        ('largest_mlp_improvement', error.nsmallest(6, 'mlp_minus_ridge_squared_error').index),
        ('largest_mlp_deterioration', error.nlargest(6, 'mlp_minus_ridge_squared_error').index),
        ('smallest_mlp_error', error.nsmallest(6, 'mlp_squared_error').index),
    ]:
        subset = error.loc[indices].copy()
        subset.insert(0, 'selection', category)
        cases.append(subset)
    pd.concat(cases).to_csv(out/'error_cases.csv', index=False)
    grouped = error.groupby('duplicate_group').agg(
        difference_sum=('mlp_minus_ridge_squared_error', 'sum'), n=('imageid', 'size'))
    sums, counts = grouped.difference_sum.to_numpy(), grouped.n.to_numpy()
    rng = np.random.default_rng(config['bootstrap_seed'])
    samples = []
    for _ in range(config['bootstrap_repeats']):
        ids = rng.integers(0, len(grouped), len(grouped))
        samples.append(float(sums[ids].sum()/counts[ids].sum()))
    return {'mlp_minus_ridge_mse': float(error.mlp_minus_ridge_squared_error.mean()),
            'bootstrap_95_percent_interval': np.quantile(samples,[.025,.975]).tolist(),
            'bootstrap_unit': 'duplicate_group', 'bootstrap_repeats':len(samples),
            'fraction_images_mlp_smaller_squared_error': float((error.mlp_squared_error < error.ridge_squared_error).mean()),
            'interpretation': 'Descriptive uncertainty conditional on these OOF predictions; does not include retraining or CV dependence.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', choices=['resnet50', 'dinov2'], default='resnet50')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    default_config = DEFAULT_CONFIG if args.encoder == 'resnet50' else ROOT/'experiments/dinov2_mlp/config.json'
    args.config = (args.config or default_config).resolve()
    default_output = ROOT/'results/resnet_mlp/run_20261008_regularization_check' if args.encoder == 'resnet50' else ROOT/'results/dinov2_mlp/run_20261012'
    args.output = args.output or default_output
    config = json.loads(args.config.read_text())
    if len(config['evaluation_seeds']) != 3 or config['evaluation_seeds'][0] != config['tuning_seed'] or len(set(config['evaluation_seeds'])) != 3:
        raise ValueError('Expected tuning seed followed by three distinct evaluation seeds')
    x, folds, ridge = load_inputs(ROOT/'results', args.encoder)
    if args.check_only:
        print(f'Input validation passed: {args.encoder}, 8000 aligned rows, grouped five-fold CV and Ridge OOF.')
        return
    if args.output.exists():
        raise FileExistsError('Choose a new output directory; existing results are never overwritten')
    out = args.output
    out.mkdir(parents=True)
    (out/'checkpoints').mkdir()
    os.environ['MPLCONFIGDIR'] = str(out/'plot_cache')
    import logging
    log = logging.getLogger('resnet_mlp')
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.addHandler(logging.FileHandler(out/'run.log'))
    paths = input_paths(ROOT/'results', args.encoder)
    sources = [ROOT/'mlp_regression.py', args.config, *[p for p in paths.values() if p is not None]]
    hashes = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name: sha256(p) for p in sources}
    started = time.perf_counter()
    metadata = {'started_at':datetime.now(ZoneInfo('Australia/Melbourne')).isoformat(),
                'python':sys.version, 'platform':platform.platform(), 'machine':platform.machine(),
                'processor':platform.processor(), 'logical_cpu_count':os.cpu_count(),
                'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','matplotlib']},
                'input_and_code_sha256':hashes, 'config':config,
                'test_data_accessed':False, 'encoder': args.encoder}
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
    historical_ridge_mse = float(mean_squared_error(folds.price, ridge.prediction))
    if args.encoder == 'dinov2':
        with threadpool_limits(limits=config['threads']):
            ridge = evaluate_ridge(x, folds, out)
    y = folds.price.to_numpy(dtype=np.float64)
    all_groups = folds.duplicate_group.to_numpy()
    oof = folds[['imageid','fold','price']].copy()
    predictions = {seed:np.full(len(folds),np.nan) for seed in config['evaluation_seeds']}
    inner_results, selections, outer_results, assignments = [], [], [], []
    import csv
    with threadpool_limits(limits=config['threads']), (out/'learning_curves.csv').open('w',newline='') as curvefile:
        metadata['threadpools'] = threadpool_info()
        (out/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
        writer = csv.DictWriter(curvefile,fieldnames=['stage','outer_fold','inner_fold','width','alpha','seed','epoch','training_objective_standardized','validation_mse'], lineterminator='\n')
        writer.writeheader()
        for fold in range(5):
            valid = np.flatnonzero(folds.fold.to_numpy()==fold)
            train = np.flatnonzero(folds.fold.to_numpy()!=fold)
            assert not set(all_groups[valid]) & set(all_groups[train])
            inner_splits = grouped_splits(all_groups[train],config['inner_folds'])
            for inner, (_, iv) in enumerate(inner_splits):
                for idx in train[iv]:
                    assignments.append({'outer_fold':fold,'imageid':folds.imageid.iloc[idx],
                                        'duplicate_group':int(all_groups[idx]),'inner_validation_fold':inner})
            candidates = []
            for width in config['hidden_units']:
                for alpha in config['alpha']:
                    values = []
                    for inner, (it, iv) in enumerate(inner_splits):
                        tr, va = train[it], train[iv]
                        def callback(epoch, loss, mse):
                            writer.writerow({'stage':'inner','outer_fold':fold,'inner_fold':inner,
                                'width':width,'alpha':alpha,'seed':config['tuning_seed'],
                                'epoch':epoch,'training_objective_standardized':loss,'validation_mse':mse})
                        row = inner_fit(x[tr], y[tr], x[va], y[va], width, alpha, config['tuning_seed'], config, callback)
                        row.update(outer_fold=fold,inner_fold=inner,width=width,alpha=alpha)
                        inner_results.append(row); values.append(row)
                        curvefile.flush()
                        log.info('outer=%s inner=%s width=%s alpha=%s best_epoch=%s MSE=%.6f seconds=%.2f',
                                 fold,inner,width,alpha,row['best_epoch'],row['best_mse'],row['seconds'])
                    score = sum(r['best_mse']*r['n_valid'] for r in values)/sum(r['n_valid'] for r in values)
                    candidates.append({'outer_fold':fold,'width':width,'alpha':alpha,
                                       'inner_mse':score,'epochs':int(np.median([r['best_epoch'] for r in values]))})
            selection = min(candidates,key=lambda r:r['inner_mse'])
            for r in candidates:
                r['selected'] = r is selection
                selections.append(r)
            pd.DataFrame(inner_results).to_csv(out/'inner_results.csv',index=False)
            pd.DataFrame(selections).to_csv(out/'configuration_selection.csv',index=False)
            pd.DataFrame(assignments).to_csv(out/'inner_assignments.csv',index=False)
            for seed in config['evaluation_seeds']:
                t0 = time.perf_counter()
                def final_callback(epoch, loss):
                    writer.writerow({'stage':'outer_refit','outer_fold':fold,'inner_fold':'',
                                     'width':selection['width'],'alpha':selection['alpha'],
                                     'seed':seed,'epoch':epoch,'training_objective_standardized':loss,
                                     'validation_mse':''})
                bundle = fit_fixed(x[train],y[train],selection['width'],selection['alpha'],seed,selection['epochs'],config,final_callback)
                pv = predict(bundle,x[valid])
                predictions[seed][valid] = pv
                checkpoint = out/'checkpoints'/f'fold_{fold}_seed_{seed}.joblib'
                joblib.dump(bundle,checkpoint)
                restored = joblib.load(checkpoint)
                if not np.array_equal(pv,predict(restored,x[valid])):
                    raise ValueError('Checkpoint prediction roundtrip mismatch')
                mse = float(mean_squared_error(y[valid],pv))
                outer_results.append({'fold':fold,'seed':seed,'width':selection['width'],
                    'alpha':selection['alpha'],'epochs':selection['epochs'],'mse':mse,
                    'seconds':time.perf_counter()-t0,'checkpoint_sha256':sha256(checkpoint),
                    'parameter_count':sum(a.size for a in bundle['model'].coefs_+bundle['model'].intercepts_)})
                curvefile.flush()
                log.info('EVALUATION fold=%s seed=%s width=%s alpha=%s epochs=%s MSE=%.6f',
                         fold,seed,selection['width'],selection['alpha'],selection['epochs'],mse)
            pd.DataFrame(outer_results).to_csv(out/'fold_results.csv',index=False)
    scores = []
    for seed, values in predictions.items():
        assert np.isfinite(values).all()
        oof[f'prediction_seed_{seed}'] = values
        scores.append({'seed':seed,'oof_mse':float(mean_squared_error(y,values)),
                       'fold_mse_sd':float(pd.DataFrame(outer_results).query('seed == @seed').mse.std(ddof=1))})
    oof.to_csv(out/'mlp_oof.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'seed_results.csv',index=False)
    paired = analyze(folds,ridge,oof,config,out)
    ridge_mse = float(mean_squared_error(y,ridge.prediction))
    summary = {'status':'completed','completed_at':datetime.now(ZoneInfo('Australia/Melbourne')).isoformat(),
               'encoder':args.encoder,'historical_ridge_oof_mse':historical_ridge_mse,
               'ridge_refitted_same_environment':args.encoder == 'dinov2',
               'primary_seed':config['evaluation_seeds'][0],'primary_mlp_oof_mse':scores[0]['oof_mse'],
               'ridge_oof_mse':ridge_mse,'primary_improvement_percent':100*(1-scores[0]['oof_mse']/ridge_mse),
               'seed_mse_mean':float(np.mean([r['oof_mse'] for r in scores])),
               'seed_mse_sd':float(np.std([r['oof_mse'] for r in scores],ddof=1)),
               'seed_results':scores,'paired_analysis':paired,
               'inner_models_fitted':len(inner_results),'outer_models_fitted':len(outer_results),
               'inner_models_at_epoch_limit':sum(r['reached_epoch_limit'] for r in inner_results),
               'total_seconds':time.perf_counter()-started,
               'checkpoint_roundtrip':'all 15 passed','original_inputs_unchanged':all(sha256(p)==hashes[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name] for p in sources)}
    if not summary['original_inputs_unchanged']:
        raise ValueError('Source files changed during the experiment')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    log.info('COMPLETED primary MLP MSE=%.6f Ridge MSE=%.6f improvement=%.3f%% elapsed=%.2fs',
             scores[0]['oof_mse'],ridge_mse,summary['primary_improvement_percent'],summary['total_seconds'])


if __name__ == '__main__':
    main()
