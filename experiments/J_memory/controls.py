"""J4/J5 post-audit task-conditioned control and selected full training reproductions."""
import importlib.util,json,math,pathlib,shutil,time,os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
from memorylab import ROOT,SEEDS,save,sha,batches,cload

def conditioned(x,task):return torch.cat((x,torch.full((len(x),1),float(task),dtype=x.dtype)),1)
def model():return nn.Sequential(nn.Linear(9,24),nn.Tanh(),nn.Linear(24,2))
def metric(m,data):
 x,a,b=data;out={}
 with torch.no_grad():
  for i,y in enumerate((a,b)):
   z=m(conditioned(x,i));out['ab'[i]]={'accuracy':float((z.argmax(1)==y).float().mean()),'nll':float(F.cross_entropy(z,y))}
 return out

def train(method,seed):
 d=ROOT/'control_runs'/f'{method}_{seed}';d.mkdir(parents=True,exist_ok=True);p=d/'result.json';ck=d/'weights.pt';src=sha(__file__);hashes={s:sha(ROOT/f'continual_{s}.npz') for s in ('train','val','test')}
 if p.exists():
  r=json.loads(p.read_text());assert r['source_sha256']==src and r['data_hashes']==hashes and r['weights_sha256']==sha(ck);return r
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=model();x,a,b=cload('train');val=cload('val');buf=rng.choice(len(x),64,replace=False);states={};hist=[];t=time.perf_counter()
 for phase in (0,1):
  opt=torch.optim.Adam(m.parameters(),lr=.004);best=math.inf
  for e in range(20):
   ep=phase*20+e;loss=0.;n=0
   for xx,y in batches((x,(a,b)[phase]),seed*1000+ep):
    l=F.cross_entropy(m(conditioned(xx,phase)),y)
    if phase and method=='replay':
     i=buf[rng.integers(len(buf),size=len(xx))];l=(l+F.cross_entropy(m(conditioned(x[i],0)),a[i]))/2
    opt.zero_grad();l.backward();opt.step();loss+=l.item()*len(y);n+=len(y)
   z=metric(m,val);score=z['a']['nll'] if not phase else (z['a']['nll']+z['b']['nll'])/2;hist.append(dict(epoch=ep+1,phase=phase,train_objective=loss/n,val=z))
   if score<best:best=score;be=ep+1;state={k:v.detach().clone() for k,v in m.state_dict().items()}
  states['ab'[phase]]=state;states['epoch_'+'ab'[phase]]=be;m.load_state_dict(state)
 tmp=ck.with_suffix('.tmp');torch.save(states,tmp);os.replace(tmp,ck);metrics={};max_error=0.;checks=0
 for phase in ('a','b'):
  m.load_state_dict(states[phase]);s={k:v.numpy().astype(float) for k,v in states[phase].items()};metrics[phase]={}
  for split in ('val','test'):
   data=cload(split);x0,a0,b0=data;metrics[phase][split]=metric(m,data)
   for i,y in enumerate((a0,b0)):
    x=np.concatenate((x0.numpy(),np.full((len(x0),1),i)),axis=1);z=np.tanh(x@s['0.weight'].T+s['0.bias'])@s['2.weight'].T+s['2.bias'];nll=float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y.numpy()]));old=metrics[phase][split]['ab'[i]];err=abs(nll-old['nll']);max_error=max(max_error,err);assert err<2e-6 and abs(float((z.argmax(1)==y.numpy()).mean())-old['accuracy'])<1e-7;checks+=1
 r=dict(config=dict(method=method,seed=seed,epochs=40,phase_epochs=20,task_conditioned=True),source_sha256=src,data_hashes=hashes,weights_sha256=sha(ck),params=sum(x.numel() for x in m.parameters()),history=hist,best_epochs={s:states['epoch_'+s] for s in ('a','b')},buffer_indices=buf.tolist(),metrics=metrics,independent_metric_checks=checks,max_nll_error=max_error,seconds=time.perf_counter()-t);save(p,r);print(d.name,metrics['b']['test'],flush=True);return r

def reproduce():
 dst=ROOT/'reproduction';dst.mkdir(exist_ok=True);shutil.copyfile(ROOT/'memorylab.py',dst/'memorylab.py')
 for p in list(ROOT.glob('data_*.npz'))+list(ROOT.glob('continual_*.npz')):shutil.copyfile(p,dst/p.name)
 spec=importlib.util.spec_from_file_location('reproduction_memorylab',dst/'memorylab.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);out=[]
 for stage,kind,seed in [('J1','attention',17),('J2','ntm',17),('J4','replay',17)]:
  rid=f'{stage}_{kind}_{seed}';r=json.loads((ROOT/'runs'/rid/'result.json').read_text());q=m.continual(kind,seed) if stage=='J4' else m.train(kind,seed,stage);assert r['history']==q['history'] and r['metrics']==q['metrics'] and r['weights_sha256']==q['weights_sha256'];out.append(dict(id=rid,history_exact=True,metrics_exact=True,byte_identical_weights=True,epochs=r['config']['epochs'],weight_sha256=q['weights_sha256']))
 save(ROOT/'J5_reproduction.json',out);print('reproduced',len(out))
if __name__=='__main__':
 save(ROOT/'J4_conditioned.json',[train(k,s) for k in ('naive','replay') for s in SEEDS]);reproduce()
