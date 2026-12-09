"""Post-selection historical graph-overlap and near-tie diagnostics."""
import json,numpy as np,torch
import lab,audit,analyse
ROOT=lab.ROOT
with np.load(ROOT/'predictions'/'g.npz',allow_pickle=False) as z:
 mask=~np.load(ROOT/'g_test_historical_overlap.npy');a=analyse.correct('g','test','mpnn',z)[:,mask];b=analyse.correct('g','test','logistic',z)[:,mask];d=a.astype(float)-b.astype(float);ci,sci=analyse.boot(d,np.random.default_rng(191000));result={'graph_nonhistorical_subset':{'n':int(mask.sum()),'mpnn':float(a.mean()),'logistic':float(b.mean()),'difference':float(d.mean()),'crossed_95':ci,'seed_only_95':sci,'status':'post-hoc sensitivity only'}}
f='e';m='causal';s=127;d=lab.load(f,'test');sd=torch.load(ROOT/'runs'/f'{f}_{m}_{s}'/'weights.pt',weights_only=True);r=audit.refmod(f);a=np.concatenate([audit.reference(f,m,s,{k:v[i:i+64] for k,v in d.items()},sd,{f:r}) for i in range(0,len(d['y']),64)]);b=lab.predict(f,m,s,d);diff=np.argwhere(a.argmax(-1)!=b.argmax(-1));rows=[]
for i,j in diff:
 rows.append({'example':int(i),'token':int(j),'target':int(d['y'][i,j]),'numpy_class':int(a[i,j].argmax()),'torch_class':int(b[i,j].argmax()),'numpy_top2_margin':float(np.sort(a[i,j])[-1]-np.sort(a[i,j])[-2]),'torch_top2_margin':float(np.sort(b[i,j])[-1]-np.sort(b[i,j])[-2]),'max_logit_error':float(np.max(abs(a[i,j]-b[i,j]))),'mode_token':bool(j==14)})
result['numerical_near_ties']=rows;lab.save(ROOT/'L5_sensitivity.json',result);print(json.dumps(result,indent=2))
