"""J3: fixed Hebbian Hopfield and content-addressed episodic baselines."""
import math,time
import numpy as np
from scipy.special import softmax
from memorylab import ROOT,save,npz,SEEDS
N=64; LOADS=(4,8,16,32,64); NOISE=(0,.1,.25); TRIALS=32; SWEEPS=8

def hopfield(p,q,order):
 w=p.T@p/N;np.fill_diagonal(w,0);x=q.copy();trace=[float(-.5*x@w@x)]
 for _ in range(SWEEPS):
  old=x.copy()
  for i in order:
   h=w[i]@x
   if h!=0:x[i]=1 if h>0 else -1
  trace.append(float(-.5*x@w@x))
  if np.array_equal(old,x):break
 assert np.max(np.diff(trace),initial=0)<1e-10
 return x,trace

def run():
 rows=[];data={}
 for seed in SEEDS:
  rng=np.random.default_rng(seed)
  for mode in ('independent','correlated'):
   for load in LOADS:
    if mode=='independent':p=rng.choice([-1.,1.],size=(load,N))
    else:
     base=rng.choice([-1.,1.],size=N);p=base[None]*np.where(rng.random((load,N))<.15,-1.,1.)
    order=rng.permutation(N);prefix=f'{seed}_{mode}_{load}';data[prefix+'_patterns']=p;data[prefix+'_order']=order
    for noise in NOISE:
     ids=rng.integers(load,size=TRIALS);q=p[ids]*np.where(rng.random((TRIALS,N))<noise,-1.,1.);tag=prefix+'_'+str(noise);data[tag+'_ids']=ids;data[tag+'_cues']=q;h=[];tr=[];start=time.perf_counter()
     for cue in q:
      x,t=hopfield(p,cue,order);h.append(x);tr.append(t)
     seconds=time.perf_counter()-start;h=np.array(h);score=q@p.T;nearest=p[score.argmax(1)];modern=np.where(softmax(score*.25,axis=1)@p>=0,1.,-1.);data[tag+'_hopfield']=h;data[tag+'_nearest']=nearest;data[tag+'_modern']=modern
     rows.append(dict(seed=seed,mode=mode,load=load,noise=noise,trials=TRIALS,metrics={name:dict(exact=float(np.all(x==p[ids],axis=1).mean()),bit_accuracy=float((x==p[ids]).mean())) for name,x in [('hopfield',h),('nearest',nearest),('softmax',modern)]},energy=tr,hopfield_seconds=seconds,hebbian_bytes=N*N*8,pattern_bank_bytes=p.nbytes))
 npz(ROOT/'J3_patterns.npz',**data);save(ROOT/'J3_results.json',rows);print('J3',len(rows),'conditions',len(rows)*TRIALS,'cues')
if __name__=='__main__':run()
