"""Regenerate historical M datasets from explicit, checksum-pinned inputs.
No fixed machine paths; parent archive is optional provenance, not a generator input.
"""
import argparse,gzip,hashlib,json,pathlib,zipfile,importlib.util
import numpy as np,pandas as pd
from sklearn.model_selection import GroupShuffleSplit,train_test_split
import original_scaling as m
DIAMOND='9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4'
IMAGES='8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6'
LABELS='f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'
PARENT='7f186a41857930b1d403fc501398c9d712ab4bad2a9367740bff2f59148f247e'
def digest(b):return hashlib.sha256(b).hexdigest()
def run(a):
 out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 def put(n,**d):
  p=out/(n+'.npz');assert not p.exists(),p;np.savez_compressed(p,**d)
 if a.family in ('all','diamond'):
  if a.diamonds:src=pathlib.Path(a.diamonds)
  else:
   spec=importlib.util.find_spec('plotnine');assert spec and spec.origin,'supply --diamonds';src=pathlib.Path(spec.origin).parent/'data'/'diamonds.csv'
  assert digest(src.read_bytes())==DIAMOND,'diamonds input identity mismatch';d=pd.read_csv(src);cols=['carat','depth','table','x','y','z','cut','color','clarity'];g=pd.util.hash_pandas_object(d[cols],index=False).to_numpy();x=pd.get_dummies(d[cols],columns=['cut','color','clarity'],dtype=float).to_numpy(dtype=np.float32);y=d.price.to_numpy(dtype=np.float32);tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=260001).split(x,y,g));va0,te0=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=260002).split(x[rest],y[rest],g[rest]));tr=np.random.default_rng(260003).permutation(tr);va,te=rest[va0],rest[te0];assert not set(g[tr])&set(g[va]) and not set(g[tr])&set(g[te]) and not set(g[va])&set(g[te])
  for s,i in [('train',tr),('val',va),('test',te)]:put('diamond_'+s,x=x[i],y=y[i],idx=i,group=g[i])
 if a.family in ('all','mnist'):
  if a.mnist_zip:
   with zipfile.ZipFile(a.mnist_zip) as z:im=z.read('t10k-images-idx3-ubyte.gz');la=z.read('t10k-labels-idx1-ubyte.gz')
  else:
   assert a.mnist_dir,'supply --mnist-dir or --mnist-zip';p=pathlib.Path(a.mnist_dir);im=(p/'t10k-images-idx3-ubyte.gz').read_bytes();la=(p/'t10k-labels-idx1-ubyte.gz').read_bytes()
  assert digest(im)==IMAGES and digest(la)==LABELS;x=np.frombuffer(gzip.decompress(im),dtype=np.uint8,offset=16).reshape(10000,784);y=np.frombuffer(gzip.decompress(la),dtype=np.uint8,offset=8).astype(np.int64);tr,rest=train_test_split(np.arange(len(y)),train_size=6000,stratify=y,random_state=260004);va,te=train_test_split(rest,train_size=1000,stratify=y[rest],random_state=260005);tr=np.random.default_rng(260006).permutation(tr)
  for s,i in [('train',tr),('val',va),('test',te)]:put('mnist_'+s,x=x[i],y=y[i],idx=i)
 if a.family in ('all','memory'):
  for i,(name,n,L,kind) in enumerate([('train',100000,12,'train'),('val',5000,12,'train'),('clean12',5000,12,'mixed'),('long128',5000,128,'mixed'),('repeat96',5000,96,'repeat'),('coherent264',5000,264,'coherent')]):put('memory_'+name,**m.memory(n,L,260100+i,kind))
 hashes={p.stem:digest(p.read_bytes()) for p in sorted(out.glob('*.npz'))}
 if a.reference_seal:
  ref=json.loads(pathlib.Path(a.reference_seal).read_text())['datasets'];assert all(ref[k]['sha256']==v for k,v in hashes.items())
 (out/'SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n');print(hashes)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',choices=['all','memory','diamond','mnist'],default='all');p.add_argument('--out',required=True);p.add_argument('--diamonds');p.add_argument('--mnist-dir');p.add_argument('--mnist-zip');p.add_argument('--reference-seal');run(p.parse_args())
