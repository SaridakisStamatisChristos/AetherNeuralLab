"""Prespecified crossed paired bootstrap and exact seed randomization."""
import itertools,json,pathlib,math
import numpy as np
import lab
ROOT=lab.ROOT
PRIMARY=[('g','test','mpnn','logistic'),('i','shift','gradient','logistic'),('j','repeat','bank','attention'),('k','fresh96','max1','stick')]
SECONDARY=[('g','large','mpnn','logistic'),('g','test','gcn','logistic'),('i','test','gradient','logistic'),('i','flip','gradient','logistic'),('j','long64','bank','last8'),('j','reverse','bank','attention'),('k','long128','max1','stick'),('k','weak128','max1','stick'),('k','coherent264','max1','stick'),('k','fresh96','max2','stick'),('e','test','causal','bidir')]
def correct(f,split,m,z):
 y=z[split+'_y'];ss=lab.SEEDS if m in lab.MODES[f] else (0,);a=np.stack([z[f'{split}_{m}_{s}_pred']==y for s in ss]);return a[:,:,-2] if f=='e' else a
def boot(d,rng):
 nseeds,n=d.shape;out=[];seed_only=[]
 for _ in range(100):
  sc=rng.multinomial(nseeds,np.full(nseeds,1/nseeds),size=100);u=rng.multinomial(n,np.full(n,1/n),size=100);a=sc@d/nseeds;out.extend(np.einsum('bi,bi->b',a,u)/n);seed_only.extend(a.mean(1))
 return np.quantile(out,[.025,.975]).tolist(),np.quantile(seed_only,[.025,.975]).tolist()
def wilson(c,n):
 p=c/n;z=1.959963984540054;den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [max(0,mid-half),min(1,mid+half)]
def run():
 rng=np.random.default_rng(190999);rows=[];summaries=[]
 for f in lab.MODES:
  with np.load(ROOT/'predictions'/f'{f}.npz',allow_pickle=False) as z:
   data=json.loads((ROOT/'predictions'/f'{f}.json').read_text())
   for split,mode in sorted({(r['split'],r['mode']) for r in data}):
    a=correct(f,split,mode,z);rs=[r for r in data if r['split']==split and r['mode']==mode];acc=a.mean(1);ci=wilson(int(a.sum()),a.shape[1]) if len(a)==1 else None;summaries.append(dict(family=f,split=split,mode=mode,n=a.shape[1],seeds=len(a),mean_accuracy=float(acc.mean()),per_seed=acc.tolist(),sd=float(acc.std(ddof=1)) if len(a)>1 else None,deterministic_wilson_95=ci,mean_nll=float(np.mean([r['nll'] for r in rs])) if rs[0]['nll'] is not None else None))
 for f,split,a,b in PRIMARY+SECONDARY:
  with np.load(ROOT/'predictions'/f'{f}.npz',allow_pickle=False) as z:
   x=correct(f,split,a,z);y=correct(f,split,b,z);d=x.astype(float)-y.astype(float);ci,sci=boot(d,rng);per=d.mean(1);p=None
   if (f,split,a,b) in PRIMARY:
    signs=np.array(list(itertools.product((-1,1),repeat=len(per))));p=float(np.mean(np.abs(signs@per/len(per))>=abs(per.mean())-1e-14))
   rows.append(dict(family=f,split=split,candidate=a,control=b,n=d.shape[1],seed_n=len(d),mean=float(per.mean()),per_seed=per.tolist(),crossed_95=ci,seed_only_95=sci,p_randomization=p,primary=p is not None,disposition='candidate advantage exceeds +5pp' if ci[0]>.05 else 'candidate disadvantage exceeds -5pp' if ci[1]<-.05 else 'inconclusive for practical advantage'))
 ix=sorted([i for i,r in enumerate(rows) if r['primary']],key=lambda i:rows[i]['p_randomization']);prev=0.
 for j,i in enumerate(ix):prev=max(prev,min(1.,(len(ix)-j)*rows[i]['p_randomization']));rows[i]['p_holm']=prev
 result=dict(bootstrap_reps=10000,bootstrap_seed=190999,primary_count=4,comparisons=rows,summaries=summaries,scope='Crossed seed/unit bootstrap conditional on fixed shared training data and generator. Exact seed sign-randomization assumes symmetric paired effects under null. No pooling tasks. Deterministic controls Wilson intervals. E intervention separate semantic gate.');lab.save(ROOT/'L3_statistics.json',result)
 print(json.dumps(rows[:4],indent=2));print('ALL summaries:',[(r['family'],r['split'],r['mode'],round(r['mean_accuracy'],5)) for r in summaries])
if __name__=='__main__':run()
