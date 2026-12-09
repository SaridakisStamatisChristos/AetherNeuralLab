"""Post-hoc untrained-model diagnostic; seed-only intervals; no tuning."""
import json,pathlib,torch,numpy as np
import factorial as f
R=f.R
s=json.loads((R/'statistics.json').read_text());rng=np.random.default_rng(270999);out=[]
for row in s:
 a=np.array(row['per_seed']);b=a[rng.integers(len(a),size=(10000,len(a)))].mean(1);out.append({k:row[k] for k in ('n','width','updates')}|{'seed_only_ci':np.quantile(b,[.025,.975]).tolist(),'seed_sd':float(a.std(ddof=1))})
f.save(R/'seed_only.json',out)
assert (R/'freeze.json').exists(); d=f.get('repeat96');t=f.tensor(d);rows=[]
for w in f.WIDTHS:
 for seed in f.SEEDS:
  for m in f.MODES:
   torch.manual_seed(seed);net=f.original.Mem(w,m);z=f.infer(net,t);rows.append(dict(width=w,seed=seed,mode=m,accuracy=float((z.argmax(1)==t[-1]).float().mean())))
f.save(R/'initial_diagnostic.json',{'scope':'Post-hoc untrained-model diagnostic; not a new confirmatory endpoint; no training or selection change.','rows':rows})
for w in f.WIDTHS:
 print(w,[(m,np.mean([x['accuracy'] for x in rows if x['width']==w and x['mode']==m])) for m in f.MODES])
