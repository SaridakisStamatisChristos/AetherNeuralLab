"""M8–M10: deterministic paired fixed-update trajectories; train/eval separation."""
import argparse,hashlib,json,math,os,pathlib,time,itertools,platform
import numpy as np,torch
from torch.nn import functional as F
import original_scaling as original
R=pathlib.Path(__file__).resolve().parent
P=R/'datasets'; O=R/'trajectories'; P.mkdir(exist_ok=True); O.mkdir(exist_ok=True)
SEEDS=(17,29,43,71,97,113,127,151,173,197); SIZES=(768,10000,100000,2000,50000); WIDTHS=(24,96); STEPS=(8,80,200,400,784); MODES=('stick','max1')
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def get(n,training=False):
 if training and n not in ('train','val'):raise ValueError('test access forbidden')
 with np.load(P/(n+'.npz'),allow_pickle=False) as z:return dict(z)
def tensor(d):return tuple(torch.from_numpy(d[k]) for k in ('k','v','q','y'))
def config():
 # prioritize first three seeds over sizes, then additional seven, width24 before width96
 return [(n,w,s) for w in WIDTHS for seeds in (SEEDS[:3],SEEDS[3:]) for n in SIZES for s in seeds]
def data():
 assert not (R/'seal.json').exists(); assert sha(R/'original_scaling.py')=='3c9dbb605e2d7db98420b178f6a1f15ddd15820cf6f94af3d2960887637fd73e'
 rows=[('train',100000,12,270100,'train'),('val',5000,12,270101,'train'),('repeat96',2000,96,270102,'repeat'),('long128',1000,128,270103,'mixed'),('coherent264',1000,264,270104,'coherent'),('noisy96',1000,96,270105,'repeat'),('clean12',1000,12,270106,'mixed')]
 for name,n,L,seed,kind in rows:
  d=original.memory(n,L,seed,kind)
  if name=='noisy96':d['q']+=np.random.default_rng(seed+100).normal(0,.35,d['q'].shape).astype(np.float32)
  np.savez_compressed(P/(name+'.npz'),**d)
 save(R/'seal.json',{'source_sha256':sha(__file__),'original_sha256':sha(R/'original_scaling.py'),'datasets':{p.stem:{'sha256':sha(p),'n':len(get(p.stem)['y'])} for p in sorted(P.glob('*.npz'))},'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'threads':1,'cuda':torch.cuda.is_available()}})
def schedule(n,s):
 r=np.random.default_rng(s+270200);buf=np.concatenate([r.permutation(n) for _ in range(math.ceil(784*512/n))])[:784*512];return buf.reshape(784,512)
def infer(net,t):
 net.eval()
 with torch.no_grad():return torch.cat([net(*[a[i:i+128] for a in t[:-1]]) for i in range(0,len(t[-1]),128)])
def work(n,w,s):
 seal=json.loads((R/'seal.json').read_text());assert sha(__file__)==seal['source_sha256'];tr=tensor(get('train',True));va=tuple(a[:1024] for a in tensor(get('val',True)));ix=schedule(n,s);seen=set();counts={};
 for u,row in enumerate(ix,1):
  seen.update(row.tolist())
  if u in STEPS:counts[u]=len(seen)
 for m in MODES:
  p=O/f'{n}_{w}_{s}_{m}';p.mkdir(exist_ok=True);done=p/'result.json'
  if done.exists():continue
  torch.manual_seed(s);net=original.Mem(w,m);opt=torch.optim.Adam(net.parameters(),lr=.003);hist=[];t0=time.perf_counter(); train_seconds=0.
  for u,row in enumerate(ix,1):
   t=time.perf_counter();net.train();b=[a[row] for a in tr];l=F.cross_entropy(net(*b[:-1]),b[-1]);opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();train_seconds+=time.perf_counter()-t
   if u in STEPS:
    z=infer(net,va);wp=p/f'{u}.pt';torch.save(net.state_dict(),wp);hist.append(dict(updates=u,examples=u*512,unique_examples=counts[u],train_loss=float(l.detach()),val_nll=float(F.cross_entropy(z,va[-1])),val_accuracy=float((z.argmax(1)==va[-1]).float().mean()),training_seconds=train_seconds,elapsed_seconds=time.perf_counter()-t0,weights_sha256=sha(wp)));save(p/'progress.json',hist)
  save(done,dict(n=n,width=w,seed=s,mode=m,params=sum(x.numel() for x in net.parameters()),schedule_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),history=hist));print(p.name,'done',round(train_seconds,2),flush=True)
def train(worker,workers):
 assert not (R/'freeze.json').exists()
 for i,(n,w,s) in enumerate(config()):
  if i%workers==worker:work(n,w,s)
def freeze():
 seal=json.loads((R/'seal.json').read_text());assert sha(__file__)==seal['source_sha256'];assert all(sha(P/(k+'.npz'))==v['sha256'] for k,v in seal['datasets'].items());pairs=[]
 for n,w,s in config():
  paths=[O/f'{n}_{w}_{s}_{m}' for m in MODES]
  if all((p/'result.json').exists() for p in paths):
   for p in paths:
    a=json.loads((p/'result.json').read_text());assert [x['updates'] for x in a['history']]==list(STEPS);assert all(sha(p/f"{x['updates']}.pt")==x['weights_sha256'] for x in a['history'])
   a,b=[json.loads((p/'result.json').read_text()) for p in paths];assert a['schedule_sha256']==b['schedule_sha256'];pairs.append(dict(n=n,width=w,seed=s,records={p.name:sha(p/'result.json') for p in paths}))
 save(R/'freeze.json',dict(seal_sha256=sha(R/'seal.json'),planned_pairs=len(config()),complete_pairs=pairs));print('FROZEN',len(pairs),flush=True)
def evaluate():
 fr=json.loads((R/'freeze.json').read_text());assert fr['seal_sha256']==sha(R/'seal.json');rows=[];pred={};ds={s:get(s) for s in ('repeat96','long128','coherent264','noisy96','clean12')};ts={s:tensor(d) for s,d in ds.items()}
 for s,d in ds.items():
  score=np.einsum('bld,bd->bl',d['k'],d['q']);i=score.shape[1]-1-score[:,::-1].argmax(1);p=d['v'][np.arange(len(i)),i];pred['oracle__'+s]=p
  if s!='noisy96':assert np.array_equal(p,d['y'])
  rows.append(dict(mode='oracle',split=s,accuracy=float((p==d['y']).mean()),n=len(p)))
 for pair in fr['complete_pairs']:
  n,w,s=pair['n'],pair['width'],pair['seed']
  for m in MODES:
   p=O/f'{n}_{w}_{s}_{m}';assert sha(p/'result.json')==pair['records'][p.name];r=json.loads((p/'result.json').read_text());net=original.Mem(w,m)
   for h in r['history']:
    u=h['updates'];wp=p/f'{u}.pt';assert sha(wp)==h['weights_sha256'];net.load_state_dict(torch.load(wp,weights_only=True))
    for split in (ds if u==784 else ('repeat96',)):
     t=ts[split];z=infer(net,t);y=t[-1];pr=z.argmax(1).numpy();pred[f'{p.name}__{u}__{split}']=pr;rows.append(dict(n=n,width=w,seed=s,mode=m,updates=u,split=split,accuracy=float(np.mean(pr==y.numpy())),nll=float(F.cross_entropy(z,y))))
  print('evaluated',n,w,s,flush=True)
 np.savez_compressed(R/'predictions.npz',**pred);save(R/'results.json',rows)
def analyse():
 fr=json.loads((R/'freeze.json').read_text());rs=json.loads((R/'results.json').read_text());rng=np.random.default_rng(270999);z=np.load(R/'predictions.npz');y=get('repeat96')['y'];out=[]
 for w,n in itertools.product(WIDTHS,SIZES):
  seeds=[p['seed'] for p in fr['complete_pairs'] if p['width']==w and p['n']==n]
  if not seeds:continue
  for u in STEPS:
   a=np.stack([z[f'{n}_{w}_{s}_max1__{u}__repeat96']==y for s in seeds]);b=np.stack([z[f'{n}_{w}_{s}_stick__{u}__repeat96']==y for s in seeds]);d=a.astype(float)-b.astype(float);r=d.mean(1);boot=[]
   for _ in range(100):
    sc=rng.multinomial(len(seeds),np.full(len(seeds),1/len(seeds)),size=100);uc=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=100);boot.extend(np.einsum('bi,bi->b',sc@d/len(seeds),uc)/len(y))
   signs=np.array(list(itertools.product((-1,1),repeat=len(seeds))));pv=float(np.mean(np.abs(signs@r/len(seeds))>=abs(r.mean())-1e-14));out.append(dict(n=n,width=w,updates=u,seeds=seeds,smv=float(a.mean()),stick=float(b.mean()),difference=float(r.mean()),per_seed=r.tolist(),ci=np.quantile(boot,[.025,.975]).tolist(),p_sign=pv))
 save(R/'statistics.json',out);print([(r['n'],r['width'],r['updates'],len(r['seeds']),round(r['difference'],4)) for r in out],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','train','freeze','eval','analyse']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args();{'data':data,'train':lambda:train(a.worker,a.workers),'freeze':freeze,'eval':evaluate,'analyse':analyse}[a.stage]()
