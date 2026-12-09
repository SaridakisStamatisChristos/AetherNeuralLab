"""Independent float64 forward oracle, attention kernels, structural masks and replay."""
import json,math,sys,time,hashlib
from pathlib import Path
import numpy as np,torch
from scipy.special import erf,expit,logsumexp
from threadpoolctl import threadpool_limits
import run
ROOT=Path(__file__).parent

def linear(x,s,p):return x@s[p+'.weight'].T+s[p+'.bias']
def norm(x,s,p):return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*s[p+'.weight']+s[p+'.bias']
def soft(a):return np.exp(a-logsumexp(a,axis=-1,keepdims=True))
def forward(s,c,x,pad=None):
 _,task,L,k,w,pos,mode,causal,seed,ep=c;B,L,_=x.shape
 if k=='mlp':return linear(np.tanh(linear(x.reshape(B,-1),s,'core.1')),s,'head')
 if k=='gru':
  h=np.zeros((B,w))
  for xt in x.transpose(1,0,2):
   a=xt@s['core.weight_ih_l0'].T+s['core.bias_ih_l0'];b=h@s['core.weight_hh_l0'].T+s['core.bias_hh_l0'];ar,az,an=np.split(a,3,1);br,bz,bn=np.split(b,3,1);z=expit(az+bz);h=(1-z)*np.tanh(an+expit(ar+br)*bn)+z*h
  return linear(h,s,'head')
 z=linear(x,s,'embed');p=np.arange(L);H=4 if w%4==0 else 1;d=w//H
 if pos=='sin':
  a=p[:,None]*np.exp(-np.log(10000)*np.arange(0,w,2)/w);pe=np.empty((L,w));pe[:,::2]=np.sin(a);pe[:,1::2]=np.cos(a);z+=pe
 elif pos=='learned':z+=s['table'][np.minimum(p,15)]
 q,k,v=linear(z,s,'block.qkv').reshape(B,L,3,H,d).transpose(2,0,3,1,4)
 # Dense oracle deliberately used also for bounded-window and feature-map kernels.
 if mode=='linear':
  q=np.where(q>0,q+1,np.exp(q));k=np.where(k>0,k+1,np.exp(k));a=q@k.transpose(0,1,3,2)
  if pad is not None:a*=pad[:,None,None,:]
  a=a/np.maximum(a.sum(-1,keepdims=True),1e-8)
 else:
  a=q@k.transpose(0,1,3,2)/np.sqrt(d);delta=p[:,None]-p[None,:];allowed=np.ones((B,1,L,L),bool)
  if causal:allowed&=delta>=0
  if mode=='local':allowed&=abs(delta)<=2
  if pad is not None:allowed&=pad[:,None,None,:]
  if pos=='relative':a+=s['block.rel'][:,np.clip(delta,-8,8)+8]
  valid=allowed.any(-1,keepdims=True);a=np.where(valid,np.where(allowed,a,-np.inf),0);a=soft(a)*valid
 y=(a@v).transpose(0,2,1,3).reshape(B,L,w);z=norm(z+linear(y,s,'block.proj'),s,'block.n1');y=linear(z,s,'block.ff.0');y=y*.5*(1+erf(y/np.sqrt(2)));z=norm(z+linear(y,s,'block.ff.2'),s,'block.n2')
 if task=='grammar':return linear(z,s,'head')
 if task=='retrieve':return linear(z[:,-1],s,'head')
 return linear(z.mean(1) if pad is None else (z*pad[:,:,None]).sum(1)/np.maximum(pad.sum(1,keepdims=True),1),s,'head')
def score(p,y,t):
 l=float(np.mean(logsumexp(p,axis=-1)-np.take_along_axis(p,y[...,None],-1)[...,0]));r={'loss':l,'accuracy':float(np.mean(p.argmax(-1)==y))}
 if t=='grammar':r.update(perplexity=math.exp(l),mode_accuracy=float(np.mean(p[:,-2].argmax(-1)==y[:,-2])))
 return r
def check(a,b):
 for k,v in a.items():assert abs(v-b[k]) < (.004 if 'accuracy' in k else 1e-4),(k,v,b[k])
 return abs(a['loss']-b['loss'])
def arithmetic():
 rng=np.random.default_rng(42);n=0;mx=0.
 for L in (1,2,7,16,65):
  for causal in (False,True):
   for masked in (False,True):
    q,k,v=(rng.normal(size=(2,4,L,4)) for i in range(3));mask=np.broadcast_to(np.tril(np.ones((L,L),bool)) if causal else np.ones((L,L),bool),(2,1,L,L)).copy()
    if masked:mask[0,:,:,::2]=False;mask[1,:,0,:]=False
    out=np.zeros_like(q)
    for b in range(2):
     for h in range(4):
      for i in range(L):
       ids=np.flatnonzero(mask[b,0,i]);a=np.array([np.dot(q[b,h,i],k[b,h,j])/2 for j in ids]);
       if len(ids):
        p=np.exp(a-a.max());out[b,h,i]=sum((p[j]*v[b,h,t] for j,t in enumerate(ids)))/p.sum()
    actual=run.attention(*[torch.tensor(a) for a in (q,k,v)],torch.tensor(mask)).numpy();delta=float(np.max(abs(actual-out)));assert delta<1e-12;mx=max(mx,delta);n+=1
 return n,mx
def structural():
 n=0
 for mode in ('exact','local','linear'):
  for L in (1,2,7,33):
   for causal in ((False,True) if mode!='linear' else (False,)):
    torch.manual_seed(7);b=run.Block(16,4,mode,'sin').eval();x=torch.randn(2,L,16);pad=torch.ones(2,L,dtype=torch.bool);pad[:,::2]=False;x2=x.clone();x2[~pad]=torch.randn_like(x2[~pad])*100
    with torch.no_grad():a=b(x,causal,pad);v=b(x2,causal,pad)
    assert torch.isfinite(a).all();assert torch.allclose(a[pad],v[pad],atol=2e-6,rtol=1e-5);n+=1
 return n
def main():
 rows=[];extra=0;maxdelta=0.;maskchecks=0;permutation_checks=0;sets=set();fut=[]
 for f in sorted(run.OUT.glob('*.json')):
  r=json.loads(f.read_text());c=r['config'];_,t,L,k,w,pos,mode,causal,seed,ep=c;wp=f.with_suffix('.pt');assert run.sha(wp)==r['weight_sha256'] and run.sha(run.__file__)==r['source_sha256'];assert len(r['history'])==ep and min(r['history'],key=lambda a:a['val']['loss'])['epoch']==r['selected_epoch'];d=run.data(t,L);assert run.digest(d)==r['data_sha256'];s={k:v.numpy().astype('float64') for k,v in torch.load(wp,weights_only=True).items()};assert sum(v.size for v in s.values())==r['params'];x,y=d[2];p=forward(s,c,x.numpy());maxdelta=max(maxdelta,check(score(p,y.numpy(),t),r))
  if t in ('order','retrieve'):
   for le in (32,64,96):
    xx,yy=run.generated(t,le,'test');maxdelta=max(maxdelta,check(score(forward(s,c,xx.numpy()),yy.numpy(),t),r['extra'][str(le)]));extra+=1
   # analytic task labels and exact no-position permutation invariance
   xx=x.numpy();yy=y.numpy();oracle=xx[:,:,1].argmax(1)<xx[:,:,2].argmax(1) if t=='order' else xx[np.arange(len(xx)),xx[:,:,1].argmax(1),0];assert np.array_equal(oracle,yy)
   if pos=='none':assert np.max(abs(p-forward(s,c,xx[:,::-1].copy())))<1e-10;permutation_checks+=1
  if t=='grammar':
   z=x.numpy().copy();z[:,L//2:]=np.roll(z[:,L//2:],1,axis=0);v=float(np.max(abs(p[:,:L//2]-forward(s,c,z)[:,:L//2])));assert abs(v-r['extra']['future_change_max'])<1e-4
   if causal:assert v==0
   else:assert v>1e-4
   fut.append({'causal':causal,'delta':v});maskchecks+=1
  if t=='digits':
   ext=np.array([[int(v,17) for v in q] for q in (ROOT/'external_optdigits_base17.txt').read_text().splitlines()]);xx=ext[:,:64].reshape(-1,8,8)/16;maxdelta=max(maxdelta,check(score(forward(s,c,xx),ext[:,64],t),r['extra']['external']));extra+=1
  if (t,L) not in sets:
   if t=='digits':
    split=json.loads((ROOT/'split.json').read_text());assert len(set(sum(split.values(),[])))==1797==sum(map(len,split.values()))
   else:
    # Exact overlap may exist on finite discrete task spaces; report rather than hide.
    a=[{v.numpy().tobytes() for v in x} for x,y in d];overlap=[len(a[i]&a[j]) for i,j in ((0,1),(0,2),(1,2))];print('overlap',t,overlap);assert not any(overlap),(t,overlap)
   sets.add((t,L))
  rows.append(r)
 assert len(rows)==36
 n,mx=arithmetic();pad=structural();result=dict(models=len(rows),epochs=sum(len(r['history']) for r in rows),max_loss_delta=maxdelta,extra_replays=extra,maskchecks=maskchecks,permutation_checks=permutation_checks,arithmetic_cases=n,arithmetic_max_delta=mx,padding_checks=pad,split_checks=len(sets),future_interventions=fut);run.savej(ROOT/'audit.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
