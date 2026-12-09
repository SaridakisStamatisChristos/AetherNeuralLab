"""Independent PyTorch float64 numerical verification and frozen held-out evaluation."""
import collections, itertools, json, math, pathlib, statistics
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
import evolve as e
ROOT=e.ROOT;torch.set_num_threads(1)
def close(a,b,tol=1e-10):
 err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));assert err<=tol,(err,a,b);return err
def ref_arch(a):
 n=6;dims=[]
 for i in range(a['depth']):
  dims.append((n+(6 if i and a['skip'] else 0),a['width']));n=a['width']
 dims.append((n,2));return dims
def forward(a,v,x,grad=False):
 x=torch.as_tensor(x,dtype=torch.float64);v=torch.tensor(v,dtype=torch.float64,requires_grad=grad);h=x;k=0;dims=ref_arch(a)
 for i,(m,n) in enumerate(dims):
  w=v[k:k+m*n].reshape(m,n);b=v[k+m*n:k+m*n+n];k+=m*n+n
  if i and i<len(dims)-1 and a['skip']:h=torch.cat((h,x),1)
  h=F.linear(h,w.T,b)
  if i<len(dims)-1:h={'relu':F.relu,'tanh':torch.tanh,'softsign':F.softsign}[a['act']](h)
 assert k==v.numel();return h,v
def ref_metric(a,v,x,y,grad=False):
 h,vt=forward(a,v,x,grad);l=F.cross_entropy(h,torch.as_tensor(y,dtype=torch.long));ans={'loss':float(l.detach()),'accuracy':float((h.argmax(1).numpy()==y).mean())}
 if grad:l.backward();return ans,vt.grad.numpy()
 return ans

def independent_obj(t,x):
 q=list(x)
 if t=='sphere':return math.fsum(v**2 for v in q)
 if t=='rosenbrock':return math.fsum(100*(b-a*a)**2+(a-1)**2 for a,b in zip(q,q[1:]))
 if t=='rastrigin':return math.fsum(v*v+10*(1-math.cos(2*math.pi*v)) for v in q)
 return sum([1,2,3,4,0][sum(q[i:i+4])] for i in range(0,12,4))
def front(rows):
 a=np.array([r['objectives'] for r in rows]);dom=(a[:,None,:]<=a[None,:,:]).all(-1)&(a[:,None,:]<a[None,:,:]).any(-1);return np.flatnonzero(~dom.any(0)).tolist()
def run():
 objective_checks=0;objerr=0
 for row in json.loads((ROOT/'I1.json').read_text()):
  best=math.inf;assert len(row['history'])==len(row['candidates'])==256
  for i,(rec,x) in enumerate(zip(row['history'],row['candidates'])):
   assert rec['id']==i and all(0<=j<i for j in rec['parents']);assert len(rec['parents'])==(2 if row['method']=='ga' and i>=16 else 0)
   val=independent_obj(row['task'],x);objerr=max(objerr,close(val,rec['value'],1e-8));best=min(best,val);close(best,rec['best'],1e-8);objective_checks+=1
  close(best,row['best'],1e-8)
 exact_trap=min(independent_obj('trap',v) for v in itertools.product((0,1),repeat=12));assert exact_trap==0
 # Only load held-out data after all searches have finished, record all partition hashes.
 card=json.loads((ROOT/'data_card.json').read_text());assert card['sha256']==e.sha(ROOT/'data.npz') and card['heldout_sha256']==e.sha(ROOT/'heldout.npz')
 data={};seen=set();dataset=[]
 for file,names in [('data.npz',('train','val','val_corrupt')),('heldout.npz',('test','test_corrupt','shift'))]:
  with np.load(ROOT/file,allow_pickle=False) as d:
   for s in names:
    x,y=d[s+'_x'],d[s+'_y'];assert x.shape==(len(y),6) and np.isfinite(x).all() and set(y)=={0,1};keys={r.tobytes() for r in x};assert len(keys)==len(y) and not seen&keys;seen|=keys;data[s]=(x,y)
    q=(x[:,0]*x[:,1]+(x[:,2]**2-x[:,3]**2)/2>0).astype(int);agreement=float((q==y).mean());assert 'corrupt' in s or agreement==1;dataset.append({'split':s,'n':len(y),'label_balance':float(y.mean()),'oracle_accuracy':agreement,'spurious_sign_accuracy':float(((x[:,5]>0)==y).mean())})
 # Fit independent classical baselines on training only. Exact rule not learned.
 baseline=[]
 for features in ('all','without_spurious'):
  x,y=data['train'];idx=slice(None) if features=='all' else slice(0,5);m=LogisticRegression(max_iter=1000).fit(x[:,idx],y);row={'kind':'logistic_'+features,'metrics':{}}
  for s in ('val','test','test_corrupt','shift'):
   x,y=data[s];p=m.predict_proba(x[:,idx]);row['metrics'][s]={'accuracy':float((p.argmax(1)==y).mean()),'loss':float(-np.log(p[np.arange(len(y)),y]).mean())}
  baseline.append(row)
 runs=[];maxloss=0.;maxgrad=0.;maxupdate=0.;weights_count=0;gradchecks=0;front_checks=0;frozen_checks=0;training_epochs=0;selected_count=0;initials={};arch_replays=[]
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  r=json.loads(p.read_text());c=r['config'];stage=c['stage'];method=c['method'];rows=r['records'];assert r['source_sha256']==e.sha(ROOT/'evolve.py') and r['data_sha256']==e.sha(ROOT/'data.npz') and r['weights_sha256']==e.sha(p.parent/'weights.npz');x,y=data['train'];vx,vy=data['val'];cx,cy=data['val_corrupt'];records=[]
  with np.load(p.parent/'weights.npz',allow_pickle=False) as w:
   assert all(np.isfinite(w[k]).all() for k in w.files);weights_count+=len(w.files);assert set(w.files)=={str(i) for i in range(len(rows))}|({'initial'} if stage=='I2' else set())
   if stage=='I2':
    a=c['arch'];f=sum(m*n for m,n in ref_arch(a));g=3*f-ref_arch(a)[0][0]*ref_arch(a)[0][1];assert c['budget_per_sample']==243*f;assert len(rows)==(108 if method=='gradient' else 243)
    seed=c['seed'];old=initials.setdefault(seed,w['initial']);assert np.array_equal(old,w['initial']);assert method=='gradient' or np.array_equal(w['0'],w['initial'])
    for i,rec in enumerate(rows):
     assert rec['id']==i and all(0<=j<i for j in rec['parents']);assert rec['mac_per_sample']==(i+1)*(g if method=='gradient' else f)
     if method=='gradient':
      prev=w['initial'] if i==0 else w[str(i-1)];m,gr=ref_metric(a,prev,x,y,True);maxupdate=max(maxupdate,close(prev-.15*gr,w[str(i)]));gradchecks+=1;training_epochs+=1
     else:m=ref_metric(a,w[str(i)],x,y);assert len(rec['parents'])==(2 if method=='ga_weights' and i>=12 else 0)
     maxloss=max(maxloss,close(m['loss'],rec['train_loss']))
    assert rows[-1]['mac_per_sample']==c['budget_per_sample'];checks=r['selected']['validation'];assert len(checks)==9
    for k,q in enumerate(checks):
     assert q['budget']==c['budget_per_sample']*(k+1)//9;end=(k+1)*(12 if method=='gradient' else 27);expected=end-1 if method=='gradient' else min(range(end),key=lambda j:(rows[j]['train_loss'],j));assert q['candidate']==expected;m=ref_metric(a,w[str(expected)],vx,vy);maxloss=max(maxloss,close(m['loss'],q['val_loss']));close(m['accuracy'],q['val_accuracy'])
    assert r['selected']['winner']==min(checks,key=lambda q:(q['val_loss'],q['candidate']))['candidate'];chosen=[r['selected']['winner']]
   else:
    assert len(rows)==c['candidate_count'];assert len({q['init_seed'] for q in rows})==len(rows)
    for i,q in enumerate(rows):
     a=q['arch'];v=w[str(i)];dims=ref_arch(a);f=sum(m*n for m,n in dims);g=3*f-dims[0][0]*dims[0][1];assert q['id']==i and q['params']==len(v)==sum((m+1)*n for m,n in dims) and q['inference_mac']==f;assert q['epochs']==c['max_training_mac_per_sample_per_candidate']//g and q['train_mac_per_sample']==q['epochs']*g and len(q['train_loss_history'])==q['epochs'];training_epochs+=q['epochs'];assert all(0<=j<i for j in q['parents']);assert len(q['parents'])==(2 if method=='evolution' and i>=4 else 0)
     if q['parents']:
      pool=front(rows[:i]) if stage=='I4' else sorted(range(i),key=lambda j:(rows[j]['val_loss'],j))[:min(4,i)];assert set(q['parents'])<=set(pool)
     m=ref_metric(a,v,vx,vy);cm=ref_metric(a,v,cx,cy);maxloss=max(maxloss,close(m['loss'],q['val_loss']),close(cm['loss'],q['corrupt_val_loss']));close(m['accuracy'],q['val_accuracy']);close(cm['accuracy'],q['corrupt_val_accuracy']);close(q['objectives'],[m['loss'],cm['loss'],len(v),f]);m,gr=ref_metric(a,v,x[:16],y[:16],True);_,_,ng=e.evaluate(a,e.unflatten(a,v),x[:16],y[:16],True);maxgrad=max(maxgrad,close(gr,e.flatten(ng)));gradchecks+=1
     # Independently reproduce a complete architecture training trajectory for first and winner in every run.
     if i in (0,r['selected']['winner']):
      initial=e.flatten(e.init(a,np.random.default_rng(q['init_seed'])));v2=initial.copy();maxhist=0.
      for l in q['train_loss_history']:
       m,gr=ref_metric(a,v2,x,y,True);maxhist=max(maxhist,close(m['loss'],l,2e-9));v2-=.15*gr
      er=close(v2,v,2e-8);arch_replays.append({'run':p.parent.name,'candidate':i,'epochs':q['epochs'],'max_weight_error':er,'max_history_error':maxhist})
    expected=front(rows);assert expected==r['selected']['pareto'];front_checks+=1;assert r['selected']['winner']==min(rows,key=lambda q:(q['val_loss'],q['id']))['id'];eligible=[q for q in rows if q['params']<=100];compact=min(eligible,key=lambda q:(max(q['val_loss'],q['corrupt_val_loss']),q['id']))['id'] if eligible else None;assert compact==r['selected']['compact_robust'];chosen=sorted(set(expected+[r['selected']['winner']]+([] if compact is None else [compact]))) if stage=='I4' else [r['selected']['winner']]
   for j in chosen:
    a=c['arch'] if stage=='I2' else rows[j]['arch'];v=w[str(j)];metrics={}
    for s in ('test','test_corrupt','shift'):
     xx,yy=data[s];m=ref_metric(a,v,xx,yy);nll,acc=e.evaluate(a,e.unflatten(a,v),xx,yy);maxloss=max(maxloss,close(m['loss'],nll));close(m['accuracy'],acc);metrics[s]=m;frozen_checks+=1
    records.append({'candidate':j,'arch':a,'params':len(v),'inference_mac':sum(m*n for m,n in ref_arch(a)),'metrics':metrics,'winner':j==r['selected']['winner'],'compact':j==r['selected'].get('compact_robust')});selected_count+=1
  runs.append({'id':p.parent.name,'config':c,'selection':r['selected'],'evaluated':records})
 # independently generated deterministic challenge, no retraining, distinct feature values and labels
 rng=np.random.default_rng(998117);x=rng.uniform(-2,2,(512,6));y=np.array([int(a*b+.5*c*c>.5*d*d) for a,b,c,d,_,_ in x]);x[:,5]=rng.normal(0,1,len(y));assert not seen&{r.tobytes() for r in x};e.npz(ROOT/'fresh_challenge.npz',x=x,y=y);fresh=[]
 for r in runs:
  p=ROOT/'runs'/r['id']/'weights.npz';q=next(q for q in r['evaluated'] if q['winner']);
  with np.load(p,allow_pickle=False) as w:m=ref_metric(q['arch'],w[str(q['candidate'])],x,y)
  fresh.append({'id':r['id'],'metrics':m})
 result={'objective_checks':objective_checks,'objective_max_error':objerr,'trap_exhaustive_states':4096,'trap_optimum':exact_trap,'dataset_audit':dataset,'baselines':baseline,'run_count':len(runs),'weight_vectors_checked':weights_count,'gradient_checks':gradchecks,'max_loss_error':maxloss,'max_gradient_error':maxgrad,'max_update_error':maxupdate,'training_epochs':training_epochs,'pareto_front_checks':front_checks,'frozen_models':selected_count,'frozen_split_checks':frozen_checks,'independent_full_architecture_replays':arch_replays,'runs':runs,'fresh_challenge':fresh,'independence':'Independent PyTorch float64 numerical implementation, independently generated synthetic challenge, same host, not institutional replication.'};e.save(ROOT/'I5_audit.json',result);print({k:v for k,v in result.items() if isinstance(v,(int,float,str))});print('full architecture replays',len(arch_replays))
if __name__=='__main__':run()
