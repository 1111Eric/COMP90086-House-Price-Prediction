"""Create publication-style plots and local-only validation image panels."""
import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--image-panels',action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    os.environ['MPLCONFIGDIR'] = str(run/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    config = json.loads((run/'config.json').read_text())
    folds = pd.read_csv(run/'fold_results.csv')
    root = Path(__file__).resolve().parents[2]
    environment = json.loads((run/'environment.json').read_text())
    encoder = environment.get('encoder', 'resnet50')
    if encoder not in ('resnet50', 'dinov2'):
        raise ValueError(f'Unknown encoder: {encoder}')
    ridge_path = run/'ridge_fold_results.csv' if encoder == 'dinov2' else root/'results/ridge_fold_results.csv'
    ridge = pd.read_csv(ridge_path)
    primary = folds[folds.seed==config['evaluation_seeds'][0]].sort_values('fold')
    fig,ax = plt.subplots(figsize=(5.5,3.0),layout='constrained')
    xs = np.arange(5)
    ax.bar(xs-.18,ridge.mse/1000,width=.36,label='Ridge')
    ax.bar(xs+.18,primary.mse/1000,width=.36,label=f'MLP (seed {config["evaluation_seeds"][0]})')
    ax.set(xticks=xs,xticklabels=xs,xlabel='Outer validation fold',ylabel='MSE / 1000 [(thousand USD)²]')
    ax.legend(frameon=False)
    fig.savefig(run/'fold_comparison.pdf');plt.close(fig)
    bands = pd.read_csv(run/'price_band_metrics.csv')
    fig,axes = plt.subplots(1,2,figsize=(7,3),layout='constrained')
    for model in ['ridge','mlp']:
        sub = bands[bands.model==model]
        axes[0].plot(sub.price_band,sub.mse/1000,'o-',label=model)
        axes[1].plot(sub.price_band,sub.bias_prediction_minus_price,'o-',label=model)
    axes[0].set(ylabel='MSE / 1000 [(thousand USD)²]',xlabel='True validation price (thousand USD)')
    axes[1].set(ylabel='Mean prediction − price (thousand USD)',xlabel='True validation price (thousand USD)')
    axes[1].axhline(0,color='gray',linestyle='--',linewidth=1)
    for ax in axes: ax.legend(frameon=False);ax.tick_params(axis='x',labelrotation=25)
    fig.savefig(run/'price_band_comparison.pdf');plt.close(fig)
    curves = pd.read_csv(run/'learning_curves.csv')
    fig,axes = plt.subplots(1,2,figsize=(7,3),layout='constrained')
    for width in config['hidden_units']:
        for alpha in config['alpha']:
            sub = curves[(curves.stage=='inner') & (curves.outer_fold==0) & (curves.inner_fold==0) & (curves.width==width) & (curves.alpha==alpha)]
            label = f'{width} units, alpha={alpha:g}'
            axes[0].plot(sub.epoch,sub.validation_mse/1000,label=label)
            axes[1].plot(sub.epoch,sub.training_objective_standardized,label=label)
    axes[0].set(xlabel='Epoch',ylabel='Inner validation MSE / 1000',title='Outer 0 / inner 0')
    axes[1].set(xlabel='Epoch',ylabel='Standardized training objective',title='Includes L2 penalty; not raw MSE')
    axes[0].legend(frameon=False,fontsize=7)
    fig.savefig(run/'learning_curves_example.pdf');plt.close(fig)
    error = pd.read_csv(run/'paired_errors.csv')
    fig,ax = plt.subplots(figsize=(4,3.5),layout='constrained')
    ax.scatter(error.price,error.mlp_prediction,s=4,alpha=.15,rasterized=True)
    ax.plot([195,2000],[195,2000],color='black',linestyle='--',linewidth=1)
    ax.set(xlabel='True validation price (thousand USD)',ylabel='MLP OOF prediction (thousand USD)')
    fig.savefig(run/'mlp_prediction_scatter.pdf');plt.close(fig)
    if args.image_panels:
        import zipfile
        from PIL import Image,ImageOps
        cases = pd.read_csv(run/'error_cases.csv')
        with zipfile.ZipFile(root.parent/'data/comp-90086-2026.zip') as z:
            for name, table in cases.groupby('selection',sort=False):
                fig,axes = plt.subplots(2,3,figsize=(10,6),layout='constrained')
                for ax,row in zip(axes.ravel(),table.itertuples()):
                    with Image.open(io.BytesIO(z.read(f'house_dataset/train/{row.imageid}'))) as im:
                        ax.imshow(ImageOps.exif_transpose(im).convert('RGB'))
                    ax.set_title(f'{row.imageid} | fold {row.fold}\nTrue {row.price:.1f} | Ridge {row.ridge_prediction:.1f} | MLP {row.mlp_prediction:.1f}',fontsize=8)
                    ax.axis('off')
                fig.suptitle(name.replace('_',' '))
                fig.savefig(run/f'{name}.jpg',dpi=120);plt.close(fig)
    print('Plots generated from saved validation results.')


if __name__=='__main__':
    main()
