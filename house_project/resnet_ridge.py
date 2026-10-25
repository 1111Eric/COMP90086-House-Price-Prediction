"""Frozen ResNet50 IMAGENET1K_V2 + nested group-aware Ridge evaluation."""
import io,zipfile,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image,ImageOps
from torchvision.models import resnet50,ResNet50_Weights
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold,GridSearchCV
root=Path(__file__).resolve().parent;out=root/'results'
torch.set_num_threads(4);torch.manual_seed(90086)
z=zipfile.ZipFile(root.parent/'data/comp-90086-2026.zip')
folds=pd.read_csv(out/'folds.csv');test=pd.read_csv(z.open('house_dataset/test.csv'))
w=ResNet50_Weights.IMAGENET1K_V2
model=resnet50(weights=w);model.fc=torch.nn.Identity();model.eval();pre=w.transforms()
for split,df in [('train',folds),('test',test)]:
 path=out/f'resnet50_{split}.npy'
 if path.exists():continue
 result=[]
 with torch.inference_mode():
  for start in range(0,len(df),32):
   batch=[]
   for id in df.imageid.iloc[start:start+32]:
    with Image.open(io.BytesIO(z.read(f'house_dataset/{split}/{id}'))) as im:
     batch.append(pre(ImageOps.exif_transpose(im).convert('RGB')))
   result.append(model(torch.stack(batch)).numpy())
   if start%320==0:print(split,start,len(df),flush=True)
 np.save(path,np.concatenate(result));df[['imageid']].to_csv(out/f'resnet50_{split}_ids.csv',index=False)
x=np.load(out/'resnet50_train.npy');y=folds.price.to_numpy();pred=np.zeros(len(y));results=[]
for f in range(5):
 valid=folds.fold.to_numpy()==f;train=~valid
 search=GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{'ridge__alpha':[1,10,100,1000,10000,100000,1000000]},cv=GroupKFold(3),scoring='neg_mean_squared_error',n_jobs=2)
 search.fit(x[train],y[train],groups=folds.duplicate_group.to_numpy()[train]);pred[valid]=search.predict(x[valid])
 results.append({'fold':f,'alpha':search.best_params_['ridge__alpha'],'mse':float(np.mean((y[valid]-pred[valid])**2))})
pd.DataFrame(results).to_csv(out/'ridge_fold_results.csv',index=False)
pd.DataFrame({'imageid':folds.imageid,'fold':folds.fold,'price':y,'prediction':pred}).to_csv(out/'ridge_oof.csv',index=False)
(out/'ridge_summary.json').write_text(json.dumps({'oof_mse':float(np.mean((y-pred)**2)),'weights':'ResNet50 IMAGENET1K_V2','fold_status':'visual review completed; independent repeat review not recorded','outer_folds':5,'inner_folds':3,'alphas':[1,10,100,1000,10000,100000,1000000]},indent=2))
