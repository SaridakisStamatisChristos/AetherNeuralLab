"""Post-selection paired distractor multiplicity; same prefixes across all lengths."""
import json,hashlib,math
import numpy as np
import torch
import k
from audit import reference,metric

def run():
 rng=np.random.default_rng(998211);n=256;prefix=rng.choice([-1.,1.],(n,8,12)).astype(np.float32);q=rng.choice([-1.,1.],(n,12)).astype(np.float32);v=rng.integers(8,size=(n,8));y=rng.integers(8,size=n);bad=q.copy();wrong=(y+1)%8
 for i in range(n):
  for j in np.flatnonzero(np.all(prefix[i]==q[i],axis=1)):prefix[i,j,0]*=-1
  prefix[i,1]=prefix[i,6]=q[i];v[i,1]=wrong[i];v[i,6]=y[i];bad[i,rng.choice(12,2,replace=False)]*=-1
 noisevals=rng.integers(8,size=(n,256));data={};rows=[]
 for count in (0,8,32,128,256):
  for mode in ('random','coherent'):
   a=np.concatenate((prefix,np.repeat(bad[:,None,:],count,axis=1)),1);b=np.concatenate((v,noisevals[:,:count] if mode=='random' else np.repeat(wrong[:,None],count,axis=1)),1);data[f'{mode}_{count}']=(a,b,q,y)
 np.savez_compressed(k.ROOT/'stress_data.npz',prefix=prefix,values=v,query=q,target=y,distractor=bad,wrong=wrong,random_values=noisevals)
 for p in sorted((k.ROOT/'runs').glob('*/result.json')):
  r=json.loads(p.read_text());m=r['config']['mode'];sd=torch.load(p.parent/'weights.pt',weights_only=True);res={}
  for name,(a,b,q,y) in data.items():res[name]=metric(reference(m,sd,a,b,q),y)
  rows.append(dict(id=p.parent.name,mode=m,seed=r['config']['seed'],metrics=res))
 means={m:{s:float(np.mean([r['metrics'][s]['acc'] for r in rows if r['mode']==m])) for s in data} for m in k.MODES}
 # Independent fresh dataset identity check and exact oracle, including clean raw scores.
 with np.load(k.ROOT/'fresh96.npz',allow_pickle=False) as f:
  a,b,q,y=[f[x] for x in ('k','v','q','y')];ids={hashlib.sha256(x.tobytes()+z.tobytes()+u.tobytes()).hexdigest() for x,z,u in zip(a,b,q)};assert len(ids)==len(y);score=np.einsum('bld,bd->bl',a,q);ix=a.shape[1]-1-score[:,::-1].argmax(1);assert np.array_equal(b[np.arange(len(y)),ix],y)
 # Descriptive paired seed bootstrap, not prespecified confirmatory inference.
 audit=json.loads((k.ROOT/'K5_audit.json').read_text());diff=np.array([next(r['metrics']['fresh96']['acc'] for r in audit['models'] if r['config']['mode']=='max1' and r['config']['seed']==s)-next(r['metrics']['fresh96']['acc'] for r in audit['models'] if r['config']['mode']=='stick' and r['config']['seed']==s) for s in k.SEEDS]);bs=diff[rng.integers(5,size=(10000,5))].mean(1)
 result=dict(rows=rows,means=means,fresh96_oracle=1.,fresh96_unique=len(ids),fresh96_max1_vs_stick=dict(differences=diff.tolist(),mean=float(diff.mean()),bootstrap_95=np.quantile(bs,[.025,.975]).tolist()),scope='post-hoc diagnostic on frozen models, no tuning, repeated distractor prefixes paired across lengths; NumPy replay only, primary full model audit separately passed')
 k.save(k.ROOT/'K4_stress.json',result);print(json.dumps(dict(means=means,fresh=result['fresh96_max1_vs_stick']),indent=2))
if __name__=='__main__':run()
