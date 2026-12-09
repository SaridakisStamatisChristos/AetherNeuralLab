"""Independent float64 recurrence and metrics, same runtime/data. No retraining."""
import json,math,hashlib,sys
from pathlib import Path
import numpy as np,torch
from scipy.special import expit,logsumexp
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
import run
ROOT=Path(__file__).parent

def forward(s,k,x,sequence=False):
 if k=='mlp':z=np.tanh(x.reshape(len(x),-1)@s['core.1.weight'].T+s['core.1.bias'])
 else:
  W,U,b,c=(s['core.'+q+'_l0'] for q in ('weight_ih','weight_hh','bias_ih','bias_hh'));h=np.zeros((len(x),U.shape[1]));cell=h.copy();all_h=[]
  for xt in x.transpose(1,0,2):
   a=xt@W.T+b;d=h@U.T+c
   if k=='rnn':h=np.tanh(a+d)
   elif k=='lstm':
    i,f,g,o=np.split(a+d,4,axis=1);cell=expit(f)*cell+expit(i)*np.tanh(g);h=expit(o)*np.tanh(cell)
   elif k=='gru':
    ar,az,an=np.split(a,3,axis=1);dr,dz,dn=np.split(d,3,axis=1);r=expit(ar+dr);z=expit(az+dz);n=np.tanh(an+r*dn);h=(1-z)*n+z*h
   else:raise ValueError(k)
   all_h.append(h.copy())
  z=np.stack(all_h,axis=1) if sequence else h
 return z@s['head.weight'].T+s['head.bias']
def metrics(p,y,t):
 if t in ('digits','grammar'):
  loss=np.mean(logsumexp(p,axis=-1)-np.take_along_axis(p,y[...,None],axis=-1)[...,0]);a={'loss':float(loss),'accuracy':float(np.mean(p.argmax(-1)==y))}
  if t=='grammar':a.update(perplexity=float(np.exp(loss)),final_mode_accuracy=float(np.mean(p[:,-2].argmax(-1)==y[:,-2])))
  return a
 if t=='adding':return {'loss':float(np.mean((p-y)**2)),'mse':float(np.mean((p-y)**2))}
 return {'loss':float(np.mean(np.logaddexp(0,p)-y*p)),'bit_accuracy':float(np.mean((p>=0)==y)),'exact_accuracy':float(np.mean(((p>=0)==y).all(-1)))}
def check(a,b):
 for k,v in a.items():
  if k in ('accuracy','bit_accuracy','exact_accuracy','final_mode_accuracy'):assert abs(v-b[k])<.003,(k,v,b[k])
  else:assert abs(v-b[k])<1e-4,(k,v,b[k])
 return abs(a['loss']-b['loss'])
def baseline():
 result={}
 (x,y),(vx,vy),(tx,ty)=run.digits();m=LogisticRegression(C=1,max_iter=1500).fit(x.reshape(-1,64),y);p=m.predict_proba(tx.reshape(-1,64));b={'accuracy':float((p.argmax(1)==ty.numpy()).mean()),'loss':log_loss(ty,p),'params':m.coef_.size+m.intercept_.size};assert abs(b['loss']-json.loads((ROOT/'logistic.json').read_text())['loss'])<1e-8;result['logistic']=b
 # finite-memory final 4 positions and analytic exact oracle; use train-only intercept/mean for adding
 for t in ('copy','parity','adding'):
  for L in (12,24,48,96):
   tr,_,te=run.dataset(t,L);x,y=te;x=x.numpy();y=y.numpy();a=x[:,:4,0] if t=='copy' else (x[:,:4,0].sum(1)%2)[:,None] if t=='parity' else (x[:,:,0]*x[:,:,1]).sum(1)[:,None];assert np.array_equal(a,y);assert not np.any(x[:,-4:,1]);tr_y=tr[1].numpy();mean=tr_y.mean(0);r={'oracle_loss':0.,'finite_memory':float(np.mean((y-mean)**2)) if t=='adding' else float(np.mean((mean>=.5)==y))};result[f'{t}_{L}']=r
 # fit smoothed n-gram on train documents only, reset context per document
 tr=run.corpus('train').numpy();te=run.corpus('test').numpy();V=run.V
 for n in (1,2,3,5):
  counts={}
  for doc in tr:
   for j in range(1,len(doc)):
    ctx=tuple(doc[max(0,j-n+1):j]);counts.setdefault(ctx,np.full(V,.5))[doc[j]]+=1
  probs=[];correct=[];mode=[]
  for doc in te:
   for j in range(1,len(doc)):
    ctx=tuple(doc[max(0,j-n+1):j]);c=counts.get(ctx,np.full(V,.5));p=c/c.sum();probs.append(p[doc[j]]);correct.append(p.argmax()==doc[j]);
    if j==16:mode.append(correct[-1])
  nll=float(-np.log(probs).mean());result[f'ngram_{n}']={'loss':nll,'perplexity':math.exp(nll),'accuracy':float(np.mean(correct)),'final_mode_accuracy':float(np.mean(mode))}
 result['grammar_analytic_entropy_per_token']=(math.log(2)+14*math.log(4))/17
 return result

def main():
 rows=[];max_delta=0.;extra_count=0;disjoint=set();gradchecks=0
 for f in sorted(run.OUT.glob('*.json')):
  a=json.loads(f.read_text());w=f.with_suffix('.pt');assert run.sha(w)==a['weight_sha256'] and run.sha(run.__file__)==a['source_sha256'];assert len(a['history'])==a['epochs'];assert min(a['history'],key=lambda r:r['val']['loss'])['epoch']==a['selected_epoch'];data=run.dataset(a['task'],a['length']);assert run.inputs_digest(data)==a['data_sha256'];s={k:v.numpy().astype('float64') for k,v in torch.load(w,weights_only=True,map_location='cpu').items()};assert sum(q.size for q in s.values())==a['params'];x,y=data[2];t=a['task'];p=forward(s,a['kind'],x.numpy(),t=='grammar');delta=check(metrics(p,y.numpy(),t),a);max_delta=max(delta,max_delta)
  if t in ('copy','parity','adding'):
   for L in (48,96):
    x,y=run.synthetic(t,L,'test');q=forward(s,a['kind'],x.numpy());max_delta=max(max_delta,check(metrics(q,y.numpy(),t),a['extra'][str(L)]));extra_count+=1
   if (t,a['length']) not in disjoint:
    sets=[{hashlib.sha256(v.numpy().tobytes()).digest() for v in x} for x,y in data];assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]);disjoint.add((t,a['length']))
  if a['stage']=='D3':
   g=a['extra']['input_gradient_by_step'];assert len(g)==48 and np.isfinite(g).all()
   if a['trunc']:assert max(g[:-a['trunc']])==0
   gradchecks+=1
  if t=='grammar':
   tok=run.corpus('test').numpy()[:,:2].copy()
   for _ in range(16):tok=np.concatenate([tok,forward(s,a['kind'],np.eye(run.V)[tok],True)[:,-1].argmax(-1)[:,None]],axis=1)
   valid=np.mean(((tok[:,2:16]>=3)&(tok[:,2:16]<=6)).all(1)&(tok[:,16]==tok[:,1]+6)&(tok[:,17]==0));assert abs(valid-a['extra']['free_run']['grammar_valid'])<.003;extra_count+=1
  rows.append(a)
 assert len(rows)==99
 # exact document overlap audit
 docs=[set(map(tuple,run.corpus(s).numpy())) for s in ('train','validation','test')];assert not(docs[0]&docs[1] or docs[0]&docs[2] or docs[1]&docs[2]);b=baseline();out={'models':len(rows),'epochs':sum(a['epochs'] for a in rows),'max_loss_delta':max_delta,'extra_replays':extra_count,'truncation_gradient_checks':gradchecks,'synthetic_split_checks':len(disjoint),'grammar_document_disjoint':True,'baselines':b};run.savej(ROOT/'audit.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
