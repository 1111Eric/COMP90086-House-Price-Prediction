"""Checks for alignment, grouped splitting and reproducible train-only fitting."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mlp_regression import grouped_splits, scale_training, fit_fixed, predict, load_inputs, evaluate_ridge, ROOT


class ProtocolTests(unittest.TestCase):
    def test_duplicate_groups_never_cross_inner_splits(self):
        groups = np.array([0,0,1,2,2,3,4,5,6,7,8,9])
        held = []
        for train, valid in grouped_splits(groups,3):
            self.assertFalse(set(groups[train]) & set(groups[valid]))
            held.extend(valid)
        self.assertEqual(sorted(held),list(range(len(groups))))

    def test_scaling_statistics_use_training_only(self):
        x = np.array([[1,3],[3,7],[5,11]],dtype=np.float32)
        y = np.array([10,20,30],dtype=np.float64)
        scaler, mean, sd, xs, ys = scale_training(x,y)
        np.testing.assert_allclose(scaler.mean_,x.mean(axis=0))
        self.assertEqual(mean,20)
        np.testing.assert_allclose(ys.astype(float)*sd+mean,y,atol=1e-6)
        before = scaler.mean_.copy()
        scaler.transform(np.array([[1e9,-1e9]],dtype=np.float32))
        np.testing.assert_array_equal(before,scaler.mean_)

    def test_fixed_training_is_deterministic_and_has_no_validation_input(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(24,8)).astype(np.float32)
        y = 600+50*x[:,0].astype(float)
        config = {'batch_size':8,'learning_rate_init':.001,'max_epochs':3}
        with threadpool_limits(limits=1):
            a = fit_fixed(x,y,4,1,12,3,config)
            b = fit_fixed(x,y,4,1,12,3,config)
        np.testing.assert_array_equal(predict(a,x),predict(b,x))
        self.assertTrue(np.isfinite(predict(a,x)).all())

    def test_reordered_feature_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            for name in ['folds.csv','ridge_oof.csv','ridge_summary.json']:
                shutil.copy2(ROOT/'results'/name,dest/name)
            (dest/'resnet50_train.npy').symlink_to(ROOT/'results/resnet50_train.npy')
            ids = pd.read_csv(ROOT/'results/resnet50_train_ids.csv')
            ids.iloc[::-1].to_csv(dest/'resnet50_train_ids.csv',index=False)
            with self.assertRaisesRegex(ValueError,'Feature IDs'):
                load_inputs(dest)


class DinoProtocolTests(unittest.TestCase):
    def test_dinov2_pilot_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copy2(ROOT/'results/folds.csv',root/'folds.csv')
            cache = root/'dinov2'
            cache.mkdir()
            for name in ['dinov2_train_ids.csv','ridge_oof.csv','ridge_summary.json']:
                shutil.copy2(ROOT/'results/dinov2'/name,cache/name)
            import json
            meta = json.loads((ROOT/'results/dinov2/dinov2_train_metadata.json').read_text())
            meta['is_pilot'] = True
            (cache/'dinov2_train_metadata.json').write_text(json.dumps(meta))
            np.save(cache/'dinov2_train.npy',np.zeros((8000,768),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,'is_pilot'):
                load_inputs(root,'dinov2')

    def test_ridge_reference_predictions_use_held_out_rows(self):
        import joblib
        rng = np.random.default_rng(31)
        x = rng.normal(size=(120,4)).astype(np.float32)
        groups = np.repeat(np.arange(60),2)
        folds = pd.DataFrame({'imageid':[f'toy_{i}' for i in range(120)],
                              'price':600+30*x[:,0], 'duplicate_group':groups,
                              'fold':groups%5})
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out/'checkpoints').mkdir()
            with threadpool_limits(limits=1):
                oof = evaluate_ridge(x,folds,out)
            self.assertTrue(np.isfinite(oof.prediction).all())
            for fold in range(5):
                train = folds.fold.to_numpy()!=fold
                model = joblib.load(out/'checkpoints'/f'ridge_fold_{fold}.joblib')
                self.assertEqual(model[0].n_samples_seen_,int(train.sum()))
                np.testing.assert_allclose(model[0].mean_,x[train].mean(axis=0,dtype=np.float64),atol=1e-12,rtol=0)
                with threadpool_limits(limits=1):
                    pred = model.predict(x[~train])
                np.testing.assert_allclose(pred,oof.loc[~train,'prediction'],rtol=0,atol=1e-10)


if __name__ == '__main__':
    unittest.main()
