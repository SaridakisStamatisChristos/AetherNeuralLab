"""M9/M10 post-freeze independent arithmetic, provenance and convergence audit."""
import collections,hashlib,itertools,json,pathlib,numpy as np,torch
from scipy.special import expit,logsumexp
import factorial as f
R=f.R
def reference(mode,weights,d):
 w={k:v.numpy().astype(np.float64) for k,v in weights.items()};k=d['k'];v=d['v'];q=d['q'];a=k@w['key.weight'].T;b=q@w['key.weight'].T;a/=np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12);b/=np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-12);z=min(100,np.exp(w['scale']))*((a*b[:,None]).sum(-1)-expit(w['cut']));g=expit(z)
 if mode=='stick':
  t=-np.logaddexp(0,z);tail=np.concatenate((np.cumsum(t[:,1:][:,::-1],axis=1)[:,::-1],np.zeros_like(t[:,:1])),axis=1);logw=-np.logaddexp(0,-z)+tail;att=np.exp(logw-logsumexp(logw,axis=1,keepdims=True))
 else:
  tail=np.concatenate((np.maximum.accumulate(g[:,1:][:,::-1],axis=1)[:,::-1],np.zeros_like(g[:,:1])),axis=1);att=g*(1-tail);att/=np.maximum(att.sum(1,keepdims=True),1e-12)
 u=w['val.weight'].T[v];return (att[:,:,None]*u).sum(1)@w['out.weight'].T+w['out.bias']
def run():
 se=json.loads((R/'seal.json').read_text());fr=json.loads((R/'freeze.json').read_text());assert f.sha(R/'seal.json')==fr['seal_sha256'];assert len(fr['complete_pairs'])==fr['planned_pairs']==100;assert f.sha(R/'factorial.py')==se['source_sha256'];ds={s:f.get(s) for s in se['datasets']};seen=set();data={};rows=json.loads((R/'results.json').read_text());checks=0;replays=[];conv=[];preds=np.load(R/'predictions.npz',allow_pickle=False);near=[]
 for s,d in ds.items():
  assert f.sha(f.P/(s+'.npz'))==se['datasets'][s]['sha256'];k,v,q,y=d['k'],d['v'],d['q'],d['y'];query=np.sign(q)
  if s=='noisy96':
   clean=f.original.memory(1000,96,270105,'repeat');assert all(np.array_equal(clean[k0],d[k0]) for k0 in ('k','v','y'));query=clean['q']
  matches=np.all(k==query[:,None,:],axis=-1);assert np.all(matches.sum(1)==2),(s,matches.sum(1).min());ix=matches.shape[1]-1-matches[:,::-1].argmax(1);assert np.array_equal(v[np.arange(len(y)),ix],y)
  ids=[hashlib.sha256(a.tobytes()+b.tobytes()+c.astype(np.int8).tobytes()).digest() for a,b,c in zip(k,v,query)];assert len(ids)==len(set(ids)) and not seen.intersection(ids);seen.update(ids);data[s]={'n':len(ids),'within_duplicates':0,'cross_duplicates':0,'labels_verified':len(ids)}
  if s not in ('train','val'):
   oracle=np.array([b[max(range(len(a)),key=lambda i:(float(a[i]@c),i))] for a,b,c in zip(k,v,q)]);assert np.array_equal(oracle,preds['oracle__'+s])
 # independently reconstruct schedule, example counts and frozen weight identity
 for pair in fr['complete_pairs']:
  n,w,s=pair['n'],pair['width'],pair['seed'];rng=np.random.default_rng(s+270200);seq=np.concatenate([rng.permutation(n) for _ in range((784*512+n-1)//n)])[:784*512];h=hashlib.sha256(seq.reshape(784,512).tobytes()).hexdigest()
  for m in f.MODES:
   name=f'{n}_{w}_{s}_{m}';p=f.O/name;r=json.loads((p/'result.json').read_text());assert f.sha(p/'result.json')==pair['records'][name] and r['schedule_sha256']==h;hist=r['history'];assert [x['updates'] for x in hist]==list(f.STEPS)
   for x in hist:
    u=x['updates'];assert x['examples']==512*u and x['unique_examples']==len(set(seq[:512*u].tolist())) and f.sha(p/f'{u}.pt')==x['weights_sha256'];assert 0<=x['val_accuracy']<=1
   conv.append(dict(n=n,width=w,seed=s,mode=m,thresholds={str(t):next((x['updates'] for x in hist if x['val_accuracy']>=t),None) for t in (.9,.95,.99)},training_seconds=hist[-1]['training_seconds'],params=r['params']))
 for r in rows:
  s=r['split'];d=ds[s];y=d['y'];m=r['mode'];name='oracle' if m=='oracle' else f"{r['n']}_{r['width']}_{r['seed']}_{m}__{r['updates']}";p=preds[name+'__'+s];assert np.mean(p==y)==r['accuracy'];checks+=len(y)
  if m=='oracle':continue
  # full primary and key early-regime checkpoints; plus matched high-width seed subset
  select=(r['n']==768 and r['width']==24 and r['updates']==784) or (r['n']==100000 and r['width']==24 and r['updates'] in (80,200) and s=='repeat96') or (r['n']==10000 and r['width']==96 and r['seed'] in (17,29,43) and r['updates'] in (8,80,200,784) and s=='repeat96')
  if not select:continue
  w=torch.load(f.O/f"{r['n']}_{r['width']}_{r['seed']}_{m}"/f"{r['updates']}.pt",weights_only=True);z=np.concatenate([reference(m,w,{k:v[i:i+128] for k,v in d.items()}) for i in range(0,len(y),128)]);pr=z.argmax(1);diff=pr!=p;gap=float(abs(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y])-r['nll']));assert gap<3e-4;dis=int(diff.sum());replays.append(dict(name=name,split=s,predictions=len(y),disagreements=dis,nll_delta=gap))
  if dis:
   a=np.sort(z[diff],axis=1);margin=float(np.max(a[:,-1]-a[:,-2]));near.append(dict(name=name,split=s,count=dis,max_reference_margin=margin));assert margin<3e-4
 f.save(R/'convergence.json',conv);f.save(R/'audit.json',dict(data=data,metric_checks=checks,checkpoint_hashes=1000,schedule_pairs=100,independent_replays=replays,near_ties=near,scope='Separate float64 NumPy/SciPy implementation; same host; no independent provider claim. Validation threshold observed only at five checkpoints; None right-censored.'));print('AUDIT',checks,len(replays),sum(x['predictions'] for x in replays),sum(x['disagreements'] for x in replays),flush=True)
if __name__=='__main__':run()
