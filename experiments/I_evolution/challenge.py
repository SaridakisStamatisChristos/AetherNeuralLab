"""Post-selection paired shortcut intervention; no neural refitting or selection."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from audit import ref_metric,forward
import evolve as e
ROOT=e.ROOT

def run():
 audit=json.loads((ROOT/'I5_audit.json').read_text());rows=[]
 with np.load(ROOT/'heldout.npz',allow_pickle=False) as d:x=d['test_x'];y=d['test_y'];sx=d['shift_x'];sy=d['shift_y']
 flipped=x.copy();flipped[:,5]*=-1;masked=x.copy();masked[:,5]=0
 for r in audit['runs']:
  q=next(q for q in r['evaluated'] if q['winner']);a=q['arch'];p=ROOT/'runs'/r['id']/'weights.npz'
  with np.load(p,allow_pickle=False) as w:v=w[str(q['candidate'])];pred=forward(a,v,x)[0].argmax(1).numpy();f=forward(a,v,flipped)[0].argmax(1).numpy();m=forward(a,v,masked)[0].argmax(1).numpy();rows.append({'id':r['id'],'original_accuracy':float((pred==y).mean()),'flipped_accuracy':float((f==y).mean()),'masked_accuracy':float((m==y).mean()),'flip_disagreement':float((pred!=f).mean()),'mask_disagreement':float((pred!=m).mean())})
 # A mechanism-informed diagnostic baseline, using polynomial features on causal coordinates only.
 tx,ty=e.load('train');poly=PolynomialFeatures(degree=2,include_bias=False);z=poly.fit_transform(tx[:,:4]);model=LogisticRegression(max_iter=1000).fit(z,ty)
 baseline={'test':float((model.predict(poly.transform(x[:,:4]))==y).mean()),'shift':float((model.predict(poly.transform(sx[:,:4]))==sy).mean()),'scope':'post-hoc rule-informed features and omission of known misleading coordinate; not a blind search baseline'}
 result={'intervention':'flip or zero feature 5 on each original test example, leave true labels and all causal features fixed','runs':rows,'diagnostic_baseline':baseline,'scope':'post-hoc frozen-model diagnostic only; not used in architecture selection'};e.save(ROOT/'I5_intervention.json',result);print('intervention means', {k:float(np.mean([r[k] for r in rows])) for k in ('original_accuracy','flipped_accuracy','masked_accuracy','flip_disagreement')},baseline)
if __name__=='__main__':run()
