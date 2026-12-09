"""Independent NumPy forward, discrete retrieval and integer-energy audits."""
import collections,hashlib,json,math,statistics,time
import numpy as np
import torch
from scipy.special import expit,softmax,logsumexp
from memorylab import ROOT,Memory,Continual,SPLITS,sha,save,load,cload,K,V,W,SLOTS

def reference(kind,k,v,q,sd):
 s={a:np.asarray(b,dtype=np.float64) for a,b in sd.items()};k=k.astype(float);q=q.astype(float);one=np.eye(8)[v];x=np.concatenate((k,one),-1)
 def lin(x,p):return x@s[p+'.weight'].T+s.get(p+'.bias',0)
 if kind in ('rnn','gru','lstm'):
  h=np.zeros((len(k),24));c=h.copy()
  for i in range(k.shape[1]):
   a=x[:,i]@s['core.weight_ih_l0'].T+s['core.bias_ih_l0'];b=h@s['core.weight_hh_l0'].T+s['core.bias_hh_l0']
   if kind=='rnn':h=np.tanh(a+b)
   elif kind=='gru':
    ar,az,an=np.split(a,3,-1);br,bz,bn=np.split(b,3,-1);r=expit(ar+br);z=expit(az+bz);h=z*h+(1-z)*np.tanh(an+r*bn)
   else:
    i1,f,g,o=np.split(a+b,4,-1);c=expit(f)*c+expit(i1)*np.tanh(g);h=expit(o)*np.tanh(c)
  return lin(np.tanh(lin(np.concatenate((h,q),-1),'out.0')),'out.2')
 keys=lin(k,'key');vals=lin(one,'value');query=lin(q,'key')
 if kind in ('bank','ntm'):
  mk=np.zeros((len(k),8,24));mv=mk.copy()
  for t in range(k.shape[1]):
   a=softmax(-(np.arange(8)-(t%8+s['shift']))**2*min(np.exp(s['write_temp']),30))[None,:,None]
   if kind=='ntm':gk,gv=np.split(expit(lin(x[:,t],'gate')),2,-1);mk=(1-a*gk[:,None])*mk+a*keys[:,t,None];mv=(1-a*gv[:,None])*mv+a*vals[:,t,None]
   else:mk=(1-a)*mk+a*keys[:,t,None];mv=(1-a)*mv+a*vals[:,t,None]
  keys,vals=mk,mv
 z=np.einsum('blw,bw->bl',keys,query)/math.sqrt(24)*min(np.exp(s['temp']),30);return lin(np.einsum('bl,blw->bw',softmax(z,axis=1),vals),'out')
def evalz(z,y):return {'nll':float(np.mean(logsumexp(z,axis=-1)-z[np.arange(len(y)),y])),'accuracy':float((z.argmax(-1)==y).mean())}
def fresh():
 # Alternative generator: permuted complete key universe with independently drawn values.
 rng=np.random.default_rng(998771);keys=[];vals=[];q=[];y=[]
 for _ in range(256):
  idx=rng.permutation(4096)[:24];a=np.array([[1. if n&(1<<i) else -1. for i in range(12)] for n in idx],np.float32);b=rng.integers(8,size=24);j=int(rng.integers(24));keys.append(a);vals.append(b);q.append(a[j]);y.append(b[j])
 return tuple(np.stack(a) for a in (keys,vals,q,y))
def data_audit():
 card=json.loads((ROOT/'data_card.json').read_text());seen=set();n=0;rows=[];counts={};base={r['split']:r for r in json.loads((ROOT/'J1_baseline.json').read_text())}
 for r in card['partitions']:
  split=r['split'];p=ROOT/(split+'.npz' if split.startswith('continual_') else 'data_'+split+'.npz');assert sha(p)==r['sha256']
  with np.load(p,allow_pickle=False) as d:
   if split.startswith('continual_'):
    x=d['x'];assert np.array_equal(d['a'],(x[:,0]+.5*x[:,1]>0).astype(int)) and np.array_equal(d['b'],(x[:,2]-.5*x[:,3]>0).astype(int));seq=[a.tobytes() for a in x];counts[split]=len(x)
   else:
    k,v,q,c,y,pos=(d[a] for a in ('keys','values','query','clean_query','target','position'));seq=[a.tobytes()+b.tobytes()+z.tobytes() for a,b,z in zip(k,v,q)];pred=[];limited=[]
    for i,(a,b,query,clean,label,j) in enumerate(zip(k,v,q,c,y,pos)):
     match=[j0 for j0,key in enumerate(a) if np.array_equal(key,clean)];assert match and match[-1]==j and b[j]==label
     if split=='repeat':assert len(match)==2 and b[match[0]]!=b[match[-1]]
     else:assert len({x.tobytes() for x in a})==len(a)
     if split=='near':assert np.sum(a[-1]!=clean)==1
     if split!='noise':assert np.array_equal(query,clean)
     scores=[sum(float(x)*float(z) for x,z in zip(key,query)) for key in a];pred.append(b[max(range(len(a)),key=lambda t:(scores[t],t))]);limited.append(b[max(range(max(0,len(a)-8),len(a)),key=lambda t:(scores[t],t))]);n+=1
    if split in base:
     assert abs(np.mean(np.array(pred)==y)-base[split]['full_buffer'])<1e-7 and abs(np.mean(np.array(limited)==y)-base[split]['last8'])<1e-7
    counts[split]=len(k)
   assert len(set(seq))==len(seq) and not seen.intersection(seq);seen.update(seq)
 return {'episodic_oracle_cases':n,'exact_episode_disjoint':True,'partition_counts':counts},seen

def hop_audit():
 checks=0;energy=0;maxerr=0
 with np.load(ROOT/'J3_patterns.npz',allow_pickle=False) as f:
  for r in json.loads((ROOT/'J3_results.json').read_text()):
   pre=f"{r['seed']}_{r['mode']}_{r['load']}";tag=pre+'_'+str(r['noise']);p=f[pre+'_patterns'].astype(np.int64);order=f[pre+'_order'];ids=f[tag+'_ids'];cues=f[tag+'_cues'].astype(np.int64);w=p.T@p;np.fill_diagonal(w,0);outs=[]
   for cue,trace in zip(cues,r['energy']):
    x=cue.copy();tr=[-float(x@w@x)/128]
    for _ in range(8):
     old=x.copy()
     for i in order:
      h=sum(int(a)*int(b) for a,b in zip(w[i],x));x[i]=1 if h>0 else -1 if h<0 else x[i]
     tr.append(-float(x@w@x)/128)
     if np.array_equal(old,x):break
    assert len(tr)==len(trace);err=float(np.max(np.abs(np.array(tr)-trace)));assert err<1e-10;maxerr=max(maxerr,err);assert np.all(np.diff(tr)<=0);energy+=len(tr)-1;outs.append(x)
   assert np.array_equal(outs,f[tag+'_hopfield']);score=cues@p.T;nearest=p[np.argmax(score,axis=1)];modern=np.where(np.exp(.25*(score-score.max(1,keepdims=True)))@p>=0,1,-1);assert np.array_equal(nearest,f[tag+'_nearest']) and np.array_equal(modern,f[tag+'_modern'])
   for name,out in [('hopfield',np.array(outs)),('nearest',nearest),('softmax',modern)]:
    assert np.mean(np.all(out==p[ids],axis=1))==r['metrics'][name]['exact'];assert np.mean(out==p[ids])==r['metrics'][name]['bit_accuracy'];checks+=len(out)
 return {'retrieval_replays':checks,'energy_transitions':energy,'max_energy_error':maxerr}

def run():
 da,seen=data_audit();ha=hop_audit();fr=fresh();assert not seen.intersection(a.tobytes()+b.tobytes()+z.tobytes() for a,b,z in zip(*fr[:3]));np.savez_compressed(ROOT/'fresh_challenge.npz',keys=fr[0],values=fr[1],query=fr[2],target=fr[3]);rows=[];maxerr=0.;maxloss=0.;checks=0;pair=[];cost=[]
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  r=json.loads(p.read_text());cfg=r['config'];sd=torch.load(p.parent/'weights.pt',weights_only=True);assert r['weights_sha256']==sha(p.parent/'weights.pt') and r['source_sha256']==sha(ROOT/'memorylab.py');kind=cfg['kind'];hist=r['history'];assert len(hist)==cfg['epochs'];record={'id':p.parent.name,'metrics':{}};cl=cfg['stage']=='J4'
  for split,h in r['data_hashes'].items():assert h==sha(ROOT/(('continual_' if cl else 'data_')+split+'.npz'))
  if cl:
   assert len(set(r['buffer_indices']))==64 and all(0<=i<512 for i in r['buffer_indices']);assert r['best_epochs']['a']==min(hist[:20],key=lambda v:v['val']['a']['nll'])['epoch'];assert r['best_epochs']['b']==min(hist[20:],key=lambda v:v['val']['a']['nll']+v['val']['b']['nll'])['epoch']
   for phase in ('a','b'):
    m=Continual();m.load_state_dict(sd[phase]);s={k:v.numpy().astype(float) for k,v in sd[phase].items()};assert all(np.isfinite(v).all() for v in s.values());assert sum(v.size for v in s.values())==r['params']
    for split in ('val','test'):
     x,a,b=cload(split);z=np.tanh(x.numpy()@s['net.0.weight'].T+s['net.0.bias'])@s['net.2.weight'].T+s['net.2.bias'];with_torch=m(x).detach().numpy();err=float(np.max(abs(z-with_torch)));maxerr=max(maxerr,err);assert err<1e-4
     for task,y in [('a',a),('b',b)]:
      v=evalz(z,y.numpy());old=r['metrics'][phase][split][task];maxloss=max(maxloss,abs(v['nll']-old['nll']));assert abs(v['nll']-old['nll'])<2e-6 and abs(v['accuracy']-old['accuracy'])<1e-7;checks+=1
   rows.append(record);continue
  assert r['best_epoch']==min(hist,key=lambda v:v['val']['nll'])['epoch'];assert all(torch.isfinite(v).all() for v in sd.values()) and sum(v.numel() for v in sd.values())==r['params'];m=Memory(kind);m.load_state_dict(sd);m.eval()
  for split in (*SPLITS,'fresh24'):
   k,v,q,y=fr if split=='fresh24' else tuple(t.numpy() for t in load(split));z=reference(kind,k,v,q,sd)
   with torch.no_grad():t=m(torch.from_numpy(k),torch.from_numpy(v),torch.from_numpy(q)).numpy()
   err=float(np.max(abs(z-t)));maxerr=max(maxerr,err);assert err<2e-4;metric=evalz(z,y);assert np.array_equal(z.argmax(1),t.argmax(1))
   if split!='fresh24':old=r['metrics'][split];maxloss=max(maxloss,abs(metric['nll']-old['nll']));assert abs(metric['nll']-old['nll'])<2e-6 and metric['accuracy']==old['accuracy']
   record['metrics'][split]=metric;checks+=1
  if kind=='attention':
   k,v,q,y=(t.numpy() for t in load('repeat'));v2=v.copy();a=[]
   for i in range(len(k)):
    j=np.flatnonzero(np.all(k[i]==q[i],axis=1))[0];a.append(v[i,j]);v2[i,j],v2[i,-1]=v[i,-1],v[i,j]
   z=reference(kind,k,v,q,sd);z2=reference(kind,k,v2,q,sd);err=float(np.max(abs(z-z2)));assert err<1e-10;pred=z.argmax(1);score=float((np.sum(pred==y)+np.sum(pred==a))/(2*len(y)));assert score<=.5;pair.append(dict(id=record['id'],paired_accuracy=score,max_logit_difference=err))
  # timed inference, no claim of equal resource or model budget
  for L in (8,16,32,64):
   split='test' if L==8 else 'long'+str(L);k,v,q,_=load(split);k,v,q=k[:32],v[:32],q[:32];times=[]
   with torch.no_grad():
    for _ in range(3):m(k,v,q)
    for _ in range(9):start=time.perf_counter_ns();m(k,v,q);times.append((time.perf_counter_ns()-start)/1e6)
   cost.append(dict(id=record['id'],length=L,batch=32,median_ms=statistics.median(times),trials_ms=times,logical_memory_floats=24*2*L if kind=='attention' else 24*2*8 if kind in ('bank','ntm') else 48 if kind=='lstm' else 24))
  rows.append(record)
 x,a,b=cload('test');bound=float((1+(a==b).float().mean())/2);result={'dataset':da,'hopfield':ha,'neural_runs':len(rows),'numerical_metrics':checks,'max_logit_error':maxerr,'max_nll_error':maxloss,'paired_overwrite':pair,'continual_shared_head_upper_bound':bound,'runs':rows,'timings':cost,'independence':'NumPy/SciPy implementation, independent discrete integer oracle, fresh synthetic corpus generator, same host, no institutional replication'};save(ROOT/'J5_audit.json',result);print({k:v for k,v in result.items() if k not in ('runs','timings')})
if __name__=='__main__':run()
