"""Audit supplied images, group exact decoded duplicates, flag near duplicates,
and create deterministic group-aware folds. Never remove expensive homes."""
import zipfile,io,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageOps
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
root=Path(__file__).resolve().parent
out=root/'results';out.mkdir(exist_ok=True)
z=zipfile.ZipFile(root.parent/'data/comp-90086-2026.zip')
train=pd.read_csv(z.open('house_dataset/train.csv'));test=pd.read_csv(z.open('house_dataset/test.csv'))
records=[];hashes=[]
for split,df in [('train',train),('test',test)]:
 for id in df.imageid:
  name=f'house_dataset/{split}/{id}'
  b=z.read(name)
  with Image.open(io.BytesIO(b)) as im:
   im.load();original=im.size;mode=im.mode
   rgb=ImageOps.exif_transpose(im).convert('RGB')
   digest=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
   gray=np.asarray(rgb.convert('L').resize((32,32)),dtype=float)
   coeff=dctn(gray,norm='ortho')[:8,:8].flatten()[1:]
   bits=coeff>np.median(coeff)
   hashes.append(bits)
  records.append(dict(split=split,imageid=id,width=original[0],height=original[1],mode=mode,pixel_sha256=digest))
meta=pd.DataFrame(records);meta.to_csv(out/'image_inventory.csv',index=False)
# pHash is a screening heuristic, not proof of duplicate identity.
knn=NearestNeighbors(metric='hamming',algorithm='brute',n_jobs=2).fit(np.asarray(hashes))
idx=knn.radius_neighbors(np.asarray(hashes),radius=4/63+1e-9,return_distance=False)
pairs=[];parent=list(range(len(meta)))
def find(a):
 while parent[a]!=a: parent[a]=parent[parent[a]];a=parent[a]
 return a
for i,js in enumerate(idx):
 for j in js:
  j=int(j)
  if j<=i:continue
  exact=meta.iloc[i].pixel_sha256==meta.iloc[j].pixel_sha256
  pairs.append(dict(index_a=i,index_b=j,image_a=meta.iloc[i].imageid,image_b=meta.iloc[j].imageid,split_a=meta.iloc[i].split,split_b=meta.iloc[j].split,hamming=int(np.count_nonzero(hashes[i]!=hashes[j])),exact=exact))
  # Conservative grouping avoids leakage; review candidates before finalizing folds.
  parent[find(j)]=find(i)
pd.DataFrame(pairs).to_csv(out/'duplicate_candidates.csv',index=False)
groups=np.array([find(i) for i in range(len(train))])
assert train.imageid.is_unique and test.imageid.is_unique
assert np.isfinite(train.price).all() and (train.price>0).all()
y=train.price.to_numpy();bins=pd.qcut(y,10,labels=False,duplicates='drop')
fold=np.full(len(train),-1)
for f,(_,v) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=90086).split(train,bins,groups)):
 fold[v]=f
train['duplicate_group']=groups;train['fold']=fold
train.to_csv(out/'folds_provisional.csv',index=False)
pred=np.empty(len(y));scores=[]
for f in range(5):
 v=fold==f;mean=float(y[~v].mean());pred[v]=mean
 scores.append(dict(fold=f,n_train=int((~v).sum()),n_valid=int(v.sum()),training_mean=mean,mse=float(np.mean((y[v]-mean)**2))))
assert pd.DataFrame({'g':groups,'f':fold}).groupby('g').f.nunique().max()==1
pd.DataFrame(scores).to_csv(out/'mean_baseline_folds.csv',index=False)
pd.DataFrame({'imageid':train.imageid,'fold':fold,'price':y,'prediction':pred}).to_csv(out/'mean_baseline_oof.csv',index=False)
summary=dict(train_images=len(train),test_images=len(test),decoded_images=len(meta),corrupt_images=0,price_summary=train.price.describe(percentiles=[.01,.1,.5,.9,.99]).to_dict(),near_duplicate_candidates=len(pairs),exact_duplicate_pairs=sum(p['exact'] for p in pairs),cross_split_candidates=sum(p['split_a']!=p['split_b'] for p in pairs),baseline_oof_mse=float(np.mean((y-pred)**2)),fold_mse_mean=float(np.mean([s['mse'] for s in scores])),fold_mse_sd=float(np.std([s['mse'] for s in scores],ddof=1)),fold_status='PROVISIONAL: near-duplicate candidates require visual review',seed=90086)
(out/'audit_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
