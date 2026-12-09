"""Independent float64 NumPy replay, frozen evaluation, proofs and falsifiers."""
import itertools,json,math,statistics,time,hashlib
import numpy as np
import torch
from scipy.special import expit,softmax,logsumexp
import k as lab
ROOT=lab.ROOT

def reference(m,sd,k,v,q):
 s={n:t.numpy().astype(np.float64) for n,t in sd.items()};k=k.astype(float);q=q.astype(float)
 def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
 a=unit(k@s['key.weight'].T);b=unit(q@s['key.weight'].T);u=np.eye(8)[v]@s['val.weight'].T;scale=min(np.exp(s['scale']),100);cut=expit(s['cut']);z=scale*(np.einsum('bld,bd->bl',a,b)-cut);g=expit(z)
 if m=='delta':
  state=np.zeros((len(k),24,24))
  for p,y in zip(a.transpose(1,0,2),u.transpose(1,0,2)):
   err=y-np.einsum('bvw,bw->bv',state,p);state+=cut*np.einsum('bv,bw->bvw',err,p)
  h=np.einsum('bvw,bw->bv',state,b)*scale/10
 else:
  if m=='content':w=softmax(z,axis=1)
  elif m=='recency':w=softmax(z-min(np.exp(s['cut']),10)*np.arange(k.shape[1]-1,-1,-1),axis=1)
  elif m=='gate':w=g/np.maximum(g.sum(1,keepdims=True),1e-12)
  elif m in ('stick','stick_raw'):
   logw=np.empty_like(z);tail=np.zeros(len(k))
   for i in reversed(range(k.shape[1])):logw[:,i]=-np.logaddexp(0,-z[:,i])+tail;tail-=np.logaddexp(0,z[:,i])
   w=softmax(logw,axis=1) if m=='stick' else np.exp(logw)
  else:
   w=np.empty_like(g);tail=np.zeros(len(k))
   for i in reversed(range(k.shape[1])):w[:,i]=g[:,i]*(1-tail)**(2 if m=='max2' else 1);tail=np.maximum(tail,g[:,i])
   w/=np.maximum(w.sum(1,keepdims=True),1e-12)
  h=np.einsum('bl,blv->bv',w,u)
 return h@s['out.weight'].T+s['out.bias']

def metric(z,y):return dict(nll=float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y])),acc=float(np.mean(z.argmax(1)==y)),n=len(y))
def data_audit():
 card=json.loads((ROOT/'data_card.json').read_text());data={};seen=set();rows={}
 for name,c in card.items():
  p=ROOT/f'data_{name}.npz';assert lab.sha(p)==c['sha256'];d=dict(np.load(p,allow_pickle=False));k,v,q,y,pos=[d[n] for n in ('k','v','q','y','pos')];assert len(y)==c['n'] and k.shape==(len(y),c['length'],12);assert np.isfinite(q).all();assert set(np.unique(k))=={-1,1};assert ((v>=0)&(v<8)).all();nconf=0;pred=[];dist=[]
  for a,b,x,label,j in zip(k,v,q,y,pos):
   seq=hashlib.sha256(a.tobytes()+b.tobytes()+x.tobytes()).hexdigest();assert seq not in seen;seen.add(seq);match=[i for i,t in enumerate(a) if np.array_equal(t,a[j])];assert match[-1]==j and b[j]==label
   if c['mode']=='unique':assert len(match)==1
   else:assert 2<=len(match)<=4 and b[match[0]]!=b[j];nconf+=1
   if c['noise']==0:assert np.array_equal(x,a[j])
   scores=[float(t.astype(float)@x.astype(float)) for t in a];pred.append(b[max(range(len(a)),key=lambda i:(scores[i],i))]);dist.append(len(match))
  acc=float(np.mean(np.array(pred)==y));assert c['noise']!=0 or acc==1;rows[name]=dict(n=len(y),conflicting=nconf,raw_nearest_latest=acc,mean_matches=float(np.mean(dist)));data[name]=(k,v,q,y)
 # separately authored generator: explicit signed bit patterns, latest conflicting write not last, repeated distractor after it
 rng=np.random.default_rng(998133);ks=[];vs=[];qs=[];ys=[]
 for _ in range(384):
  L=96;q=rng.choice([-1.,1.],12).astype(np.float32);a=rng.choice([-1.,1.],(L,12)).astype(np.float32)
  for j in np.flatnonzero(np.all(a==q,axis=1)):a[j,0]*=-1
  first=int(rng.integers(0,20));last=int(rng.integers(20,48));a[first]=a[last]=q;v=rng.integers(8,size=L);v[last]=(v[first]+int(rng.integers(1,8)))%8
  bad=q.copy();bad[rng.choice(12,2,replace=False)]*=-1;a[last+1:]=bad;ks.append(a);vs.append(v);qs.append(q);ys.append(v[last]);assert hashlib.sha256(a.tobytes()+v.tobytes()+q.tobytes()).hexdigest() not in seen
 data['fresh96']=tuple(np.stack(t) for t in (ks,vs,qs,ys));np.savez_compressed(ROOT/'fresh96.npz',**dict(zip(('k','v','q','y'),data['fresh96'])));rows['fresh96']=dict(n=384,conflicting=384,raw_nearest_latest=1.0,mean_matches=2.0)
 return data,rows,len(seen)

def algebra():
 def weights(g,p):return np.array([x*(1-max(g[i+1:],default=0))**p for i,x in enumerate(g)])
 count=0
 for L in range(1,13):
  for g in itertools.product((0,1),repeat=L):
   if not any(g):continue
   for p in (1,2):
    w=weights(g,p);assert w.sum()==1 and w.argmax()==max(i for i,x in enumerate(g) if x);count+=1
 cases=[]
 for n in (1,2,4,8,16,32,64,128,256):
  g=[.9]+[.1]*n;w=weights(g,2);s=np.array([x*math.prod(1-a for a in g[i+1:]) for i,x in enumerate(g)]);assert abs(w[0]-.729)<1e-12;cases.append(dict(distractors=n,max_raw=float(w[0]),stick_raw=float(s[0]),max_normalized=float(w[0]/w.sum()),stick_normalized=float(s[0]/s.sum())))
 assert cases[-1]['max_normalized']<.5;return dict(binary_gate_cases=count,finite_gate_counterexamples=cases,proof='For binary gates with >=1 match, all earlier matches have later maximum 1, all nonmatches have gate 0, and the final match has later maximum 0; its weight alone is 1. Appending a gate no greater than the existing suffix max preserves an existing raw weight; normalization need not preserve its output mass. For a true gate .9 followed by n gates .1, max2 true raw weight=.729, distractors sum=(n-1)*.081+.1, so true normalized mass tends to zero; if all distractor values agree against the true value, classification fails for sufficiently large n. Stick-breaking raw mass=.9*.9**n. No uniform extrapolation claim.')

def run():
 data,da,n=data_audit();al=algebra();rows=[];maxerr=maxnll=0.;checks=pred_diff=0;timings=[]
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  r=json.loads(p.read_text());c=r['config'];sd=torch.load(p.parent/'weights.pt',weights_only=True);assert r['source']==lab.sha(ROOT/'k.py') and r['weights']==lab.sha(p.parent/'weights.pt');assert all(lab.sha(ROOT/f'data_{s}.npz')==v for s,v in r['data'].items());assert all(torch.isfinite(v).all() for v in sd.values()) and r['params']==sum(v.numel() for v in sd.values());assert len(r['history'])==18 and r['best_epoch']==min(r['history'],key=lambda x:x['val']['nll'])['epoch'];m=lab.Net(c['mode']);m.load_state_dict(sd);m.eval();out={}
  for name,(k,v,q,y) in data.items():
   if name=='train':continue
   a=reference(c['mode'],sd,k,v,q)
   with torch.no_grad():b=torch.cat([m(torch.from_numpy(k[i:i+64]),torch.from_numpy(v[i:i+64]),torch.from_numpy(q[i:i+64])) for i in range(0,len(k),64)]).numpy()
   e=float(np.max(abs(a-b)));maxerr=max(maxerr,e);assert e<3e-4,(c,name,e);nll=metric(a,y);other=metric(b.astype(float),y);err=abs(nll['nll']-other['nll']);maxnll=max(maxnll,err);assert err<2e-5;dis=int(np.sum(a.argmax(1)!=b.argmax(1)));pred_diff+=dis;assert dis<=1
   if name=='val':assert abs(nll['nll']-r['history'][r['best_epoch']-1]['val']['nll'])<2e-5
   out[name]=dict(**nll,logit_error=e,prediction_disagreements=dis);checks+=1
  for name in ('test','long128'):
   k,v,q,_=data[name];k,v,q=(torch.from_numpy(x[:32]) for x in (k,v,q));ts=[]
   with torch.no_grad():
    for _ in range(3):m(k,v,q)
    for _ in range(9):t=time.perf_counter_ns();m(k,v,q);ts.append((time.perf_counter_ns()-t)/1e6)
   timings.append(dict(id=p.parent.name,split=name,median_ms=statistics.median(ts),trials_ms=ts))
  rows.append(dict(id=p.parent.name,config=c,params=r['params'],metrics=out));print(p.parent.name,round(out['long128']['acc'],3),round(out['weak128']['acc'],3),flush=True)
 assert len(rows)==40;means={m:{s:float(np.mean([r['metrics'][s]['acc'] for r in rows if r['config']['mode']==m])) for s in data if s!='train'} for m in lab.MODES}
 def paired(a,b,s):
  ds=np.array([next(r['metrics'][s]['acc'] for r in rows if r['config']['mode']==a and r['config']['seed']==seed)-next(r['metrics'][s]['acc'] for r in rows if r['config']['mode']==b and r['config']['seed']==seed) for seed in lab.SEEDS]);rng=np.random.default_rng(811);bs=ds[rng.integers(5,size=(10000,5))].mean(1);return dict(differences=ds.tolist(),mean=float(ds.mean()),bootstrap_95=np.quantile(bs,[.025,.975]).tolist())
 p1=paired('max2','stick','long128');p2=paired('max2','stick','weak128');p3=paired('max2','max1','weak128');hyp={'H1':bool(means['max2']['long128']>=.9 and p1['mean']>=.05 and means['max2']['test']>=.95),'H2':bool(p2['mean']>=.05),'H3':bool(p3['mean']>=.02)}
 result=dict(data=da,unique_primary_episodes=n,algebra=al,models=rows,means=means,hypotheses=hyp,paired={'H1':p1,'H2':p2,'H3':p3},checks=checks,max_logit_error=maxerr,max_nll_error=maxnll,prediction_disagreements=pred_diff,timings=timings,scope='independent numerical code and fresh synthetic generator, shared host and task; no institutional replication')
 lab.save(ROOT/'K5_audit.json',result);print(json.dumps(dict(means=means,hypotheses=hyp,paired=result['paired'],checks=checks,maxerr=maxerr,maxnll=maxnll,pred_diff=pred_diff),indent=2))
if __name__=='__main__':run()
