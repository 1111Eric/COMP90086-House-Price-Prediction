"""Audit completed experiment from stored predictions, splits and checkpoints."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlp_regression import ROOT, load_inputs, predict, sha256, fit_fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--repeat-one-fit',action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    if not (run/'checkpoints').is_dir():
        parser.error('Full verification requires checkpoints/. Reproduce the run in a new output directory to generate checkpoints.')
    config = json.loads((run/'config.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    environment = json.loads((run/'environment.json').read_text())
    encoder = environment.get('encoder', 'resnet50')
    x, folds, ridge = load_inputs(ROOT/'results', encoder)
    if encoder == 'dinov2':
        ridge = pd.read_csv(run/'ridge_oof.csv')
        for col in ['imageid','fold','price']:
            np.testing.assert_array_equal(ridge[col],folds[col])
        ridge_folds = pd.read_csv(run/'ridge_fold_results.csv')
        for row in ridge_folds.itertuples():
            valid = folds.fold.to_numpy()==row.fold
            path = run/'checkpoints'/f'ridge_fold_{row.fold}.joblib'
            assert sha256(path)==row.checkpoint_sha256
            model = joblib.load(path)
            assert model[0].n_samples_seen_==6400
            np.testing.assert_allclose(model[0].mean_,x[~valid].mean(axis=0,dtype=np.float64),rtol=0,atol=1e-10)
            with threadpool_limits(limits=config['threads']):
                pred = model.predict(x[valid])
            np.testing.assert_allclose(pred,ridge.loc[valid,'prediction'],rtol=0,atol=1e-10)
            assert np.isclose(mean_squared_error(folds.price[valid],pred),row.mse,atol=1e-7,rtol=0)
        assert np.isclose(mean_squared_error(folds.price,ridge.prediction),summary['ridge_oof_mse'],atol=1e-7,rtol=0)
    oof = pd.read_csv(run/'mlp_oof.csv')
    for col in ['imageid','fold','price']:
        np.testing.assert_array_equal(oof[col],folds[col])
    recorded = environment['input_and_code_sha256']
    for relative, expected in recorded.items():
        if relative.startswith('results/'):
            assert sha256(ROOT/relative) == expected, relative
    inner = pd.read_csv(run/'inner_assignments.csv')
    assert len(inner)==32000
    for outer in range(5):
        assignments = inner[inner.outer_fold==outer]
        expected = folds[folds.fold!=outer]
        assert len(assignments)==6400 and assignments.imageid.is_unique
        assert set(assignments.imageid)==set(expected.imageid)
        merged = assignments.merge(expected,on='imageid',validate='one_to_one',suffixes=('_inner','_outer'))
        np.testing.assert_array_equal(merged.duplicate_group_inner,merged.duplicate_group_outer)
        assert (assignments.groupby('duplicate_group').inner_validation_fold.nunique()==1).all()
        assert set(assignments.inner_validation_fold)=={0,1,2}
    results = pd.read_csv(run/'fold_results.csv')
    inner_scores = pd.read_csv(run/'inner_results.csv')
    candidates = pd.read_csv(run/'configuration_selection.csv')
    curves = pd.read_csv(run/'learning_curves.csv')
    expected_candidates = 5 * len(config['hidden_units']) * len(config['alpha'])
    assert len(inner_scores)==expected_candidates*config['inner_folds']
    assert len(candidates)==expected_candidates and len(results)==5*len(config['evaluation_seeds'])
    for row in inner_scores.itertuples():
        c = curves[(curves.stage=='inner') & (curves.outer_fold==row.outer_fold) &
                   (curves.inner_fold==row.inner_fold) & (curves.width==row.width) & (curves.alpha==row.alpha)]
        assert len(c)==row.epochs_run
        best = c.loc[c.validation_mse.idxmin()]
        assert int(best.epoch)==row.best_epoch
        assert np.isclose(best.validation_mse,row.best_mse,rtol=0,atol=1e-7)
    for outer in range(5):
        options = candidates[candidates.outer_fold==outer]
        picked = options[options.selected]
        assert len(picked)==1 and np.isclose(picked.iloc[0].inner_mse,options.inner_mse.min(),atol=1e-8,rtol=0)
        for row in options.itertuples():
            scores = inner_scores[(inner_scores.outer_fold==outer) & (inner_scores.width==row.width) & (inner_scores.alpha==row.alpha)]
            assert len(scores)==3
            assert np.isclose(np.average(scores.best_mse,weights=scores.n_valid),row.inner_mse,rtol=0,atol=1e-7)
            assert int(np.median(scores.best_epoch))==row.epochs
        evaluated = results[results.fold==outer]
        for column in ['width','alpha','epochs']:
            assert (evaluated[column]==picked.iloc[0][column]).all()
    for row in results.itertuples():
        path = run/'checkpoints'/f'fold_{row.fold}_seed_{row.seed}.joblib'
        assert sha256(path)==row.checkpoint_sha256
        bundle = joblib.load(path)
        train = folds.fold.to_numpy()!=row.fold
        valid = ~train
        assert bundle['scaler'].n_samples_seen_==int(train.sum())
        assert bundle['target_mean']==float(np.mean(folds.price.to_numpy()[train]))
        assert bundle['target_sd']==float(np.std(folds.price.to_numpy()[train]))
        np.testing.assert_allclose(bundle['scaler'].mean_,x[train].mean(axis=0,dtype=np.float64),rtol=0,atol=1e-10)
        assert bundle['epochs']==row.epochs
        with threadpool_limits(limits=config['threads']):
            values = predict(bundle,x[valid])
        np.testing.assert_allclose(values,oof.loc[valid,f'prediction_seed_{row.seed}'],rtol=0,atol=1e-10)
        mse = mean_squared_error(folds.price.to_numpy()[valid],values)
        assert np.isclose(mse,row.mse,rtol=0,atol=1e-7)
        c = curves[(curves.stage=='outer_refit') & (curves.outer_fold==row.fold) & (curves.seed==row.seed)]
        assert len(c)==row.epochs and c.validation_mse.isna().all()
    for row in summary['seed_results']:
        mse = float(mean_squared_error(folds.price,oof[f'prediction_seed_{row["seed"]}']))
        assert np.isclose(mse,row['oof_mse'],rtol=0,atol=1e-7)
    replica = 'not requested'
    if args.repeat_one_fit:
        row = results[(results.fold==0) & (results.seed==config['evaluation_seeds'][0])].iloc[0]
        train = folds.fold.to_numpy()!=0
        with threadpool_limits(limits=config['threads']):
            bundle = fit_fixed(x[train],folds.price.to_numpy()[train],row.width,row.alpha,int(row.seed),int(row.epochs),config)
            values = predict(bundle,x[~train])
        np.testing.assert_allclose(values,oof.loc[~train,f'prediction_seed_{int(row.seed)}'],rtol=0,atol=1e-10)
        replica = 'fold 0 primary seed retrained from features; predictions reproduced within 1e-10'
    report = {'status':'passed','training_input_hashes':'passed',
              'grouped_outer_and_inner_boundaries':'passed',
              'configuration_and_epoch_selection_from_inner_curves':'passed',
              'all_15_checkpoint_predictions':'passed','scaler_and_target_training_statistics':'passed',
              'oof_and_fold_scores':'passed','outer_validation_used_only_for_final_scores':'passed',
              'repeat_training_check':replica,
              'scope':'Verification covers saved artifacts and implementation checks.'}
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
