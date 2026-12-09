"""N4 matched CPU operator comparison; clean-room equation implementations."""
from mechanism import *
import math,time,multiprocessing as mp
from torch.nn import functional as F
sys.path.insert(0,str(P));import original_scaling as orig
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
ARMS=('stick','max1','rawstick','threshold','recency','sieve');U=(200,784);D=R/'N4_data';O=R/'N4_runs';D.mkdir(exist_ok=True);O.mkdir(exist_ok=True)
def support(z):
 # entmax 1.5: sum(max(z/2-tau,0)^2)=1, analytic sorted support.
 x=z/2;x=x-x.max(-1,keepdim=True).values;xs=x.sort(descending=True,dim=-1).values;k=torch.arange(1,x.shape[-1]+1,device=x.device,dtype=x.dtype);mean=xs.cumsum(-1)/k;var=(xs.square().cumsum(-1)/k-mean.square()).clamp_min(0);tau=mean-torch.sqrt((1/k-var).clamp_min(0));valid=tau<=xs;size=valid.sum(-1,keepdim=True).clamp_min(1);t=tau.gather(-1,size-1);return x>t

def stick(z,mask=None,normalized=True):
 g=z.sigmoid();logc=F.logsigmoid(-z);logg=F.logsigmoid(z)
 if mask is not None:logc=torch.where(mask,logc,0.);logg=torch.where(mask,logg,-torch.inf)
 tail=torch.cat((logc[:,1:].flip(1).cumsum(1).flip(1),torch.zeros_like(logc[:,:1])),1);lw=logg+tail
 return lw.softmax(-1) if normalized else lw.exp()
class Net(orig.Mem):
 def forward(self,k,v,q):
  a=F.normalize(self.key(k.float()),dim=-1);b=F.normalize(self.key(q.float()),dim=-1);z=self.scale.exp().clamp(max=100)*((a*b[:,None]).sum(-1)-self.cut.sigmoid());g=z.sigmoid();m=self.mode
  if m=='stick':w=stick(z)
  elif m=='rawstick':w=stick(z,normalized=False)
  elif m=='threshold':
   mask=g>=.1;mask=mask|(~mask.any(1,keepdim=True)&(z==z.max(1,keepdim=True).values));w=stick(z,mask)
  elif m=='sieve':w=stick(z,support(z.detach()),False)
  elif m=='recency':w=(z+.1*torch.arange(z.shape[1],device=z.device)).softmax(-1)
  elif m=='hard':
   mask=z>=0;ix=torch.where(mask,torch.arange(z.shape[1],device=z.device),-1).max(1).values;ix=torch.where(ix>=0,ix,z.shape[1]-1-z.flip(1).argmax(1));w=F.one_hot(ix,z.shape[1]).to(z.dtype)
  else:
   tail=torch.cat((g[:,1:].flip(1).cummax(1).values.flip(1),torch.zeros_like(g[:,:1])),1);w=g*(1-tail);w=w/w.sum(-1,keepdim=True).clamp_min(1e-12)
  # Linear value map commutes with weighted sum; avoids repeated dense value projection.
  mass=(F.one_hot(v.long(),8).float()*w[:,:,None]).sum(1);return self.out(self.val(mass))
def data():
 assert not (R/'N4_seal.json').exists();spec=[('train',100000,12,280401,'train'),('val',5000,12,280402,'train'),('clean12',2000,12,280403,'mixed'),('repeat96',2000,96,280404,'repeat'),('long128',2000,128,280405,'mixed'),('coherent264',2000,264,280406,'coherent'),('noisy96',2000,96,280407,'repeat')]
 for name,n,L,seed,kind in spec:
  d=orig.memory(n,L,seed,kind)
  if name=='noisy96':d['q']+=np.random.default_rng(seed+100).normal(0,.35,d['q'].shape).astype(np.float32)
  np.savez_compressed(D/f'{name}.npz',**d)
 save('N4_seal.json',{'source_sha256':sha(__file__),'datasets':{f.stem:sha(f) for f in D.glob('*.npz')},'spec':spec})
def tensors(name,training=False):
 if training:assert name in ('train','val')
 with np.load(D/f'{name}.npz') as d:return tuple(torch.from_numpy(d[k]) for k in ('k','v','q','y'))
def infer(net,t):
 net.eval()
 with torch.no_grad():return torch.cat([net(*[a[i:i+128] for a in t[:-1]]) for i in range(0,len(t[-1]),128)])
def work(args):
 w,s,m=args;p=O/f'{w}_{s}_{m}';p.mkdir(exist_ok=True)
 if (p/'result.json').exists():return p.name
 tr=tensors('train',True);va=tuple(a[:1024] for a in tensors('val',True));r=np.random.default_rng(280410+s);ix=np.concatenate([r.permutation(100000) for _ in range(math.ceil(784*512/100000))])[:784*512].reshape(784,512);torch.manual_seed(s);net=Net(w,m);opt=torch.optim.Adam(net.parameters(),lr=.003);hist=[];t0=time.perf_counter()
 for u,row in enumerate(ix,1):
  b=[a[row] for a in tr];net.train();opt.zero_grad();loss=F.cross_entropy(net(*b[:-1]),b[-1]);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
  if u in U:
   z=infer(net,va);wp=p/f'{u}.pt';torch.save(net.state_dict(),wp);hist.append(dict(updates=u,val_accuracy=float((z.argmax(1)==va[-1]).float().mean()),val_nll=float(F.cross_entropy(z,va[-1])),weights_sha256=sha(wp),elapsed=time.perf_counter()-t0))
   (p/'progress.json').write_text(json.dumps(hist))
 (p/'result.json').write_text(json.dumps(dict(width=w,seed=s,mode=m,params=sum(x.numel() for x in net.parameters()),schedule_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),history=hist)));return p.name
def freeze():
 seal=json.loads((R/'N4_seal.json').read_text());assert seal['source_sha256']==sha(__file__);assert all(sha(D/f'{k}.npz')==v for k,v in seal['datasets'].items());rs={}
 for w,s in itertools.product(WIDTHS,SEEDS):
  ps=[O/f'{w}_{s}_{m}' for m in ARMS]
  if all((p/'result.json').exists() for p in ps):
   for p in ps:
    r=json.loads((p/'result.json').read_text());assert [h['updates'] for h in r['history']]==list(U);assert all(sha(p/f"{h['updates']}.pt")==h['weights_sha256'] for h in r['history']);rs[p.name]=sha(p/'result.json')
 save('N4_freeze.json',{'seal_sha256':sha(R/'N4_seal.json'),'runs':rs});print('N4 frozen',len(rs))
def evaluate():
 fr=json.loads((R/'N4_freeze.json').read_text());assert fr['seal_sha256']==sha(R/'N4_seal.json');ds={s:tensors(s) for s in ('clean12','repeat96','long128','coherent264','noisy96')};rows=[];arrays={};rank=[]
 for name,h in fr['runs'].items():
  p=O/name;assert sha(p/'result.json')==h;r=json.loads((p/'result.json').read_text());m=r['mode'];w=r['width'];s=r['seed'];rank.append(r)
  for h0 in r['history']:
   u=h0['updates'];wp=p/f'{u}.pt';assert sha(wp)==h0['weights_sha256'];st=torch.load(wp,weights_only=True)
   for mode in [m]+(['hard'] if m in MODES else []):
    net=Net(w,mode);net.load_state_dict(st)
    for split,t in ds.items():
     z=infer(net,t);pred=z.argmax(1).numpy();y=t[-1].numpy();tag=f'{name}_{u}_{mode}_{split}';arrays[tag]=pred.astype(np.uint8);rows.append(dict(width=w,seed=s,origin=m,mode=mode,updates=u,split=split,accuracy=float((pred==y).mean()),nll=float(F.cross_entropy(z,t[-1]))))
 for split,t in ds.items():
  k,v,q,y=[x.numpy() for x in t];a=np.einsum('bld,bd->bl',k,q);ix=a.shape[1]-1-a[:,::-1].argmax(1);pr=v[np.arange(len(y)),ix];arrays['oracle_'+split]=pr;assert split=='noisy96' or np.array_equal(pr,y);rows.append(dict(mode='oracle',split=split,accuracy=float((pr==y).mean())))
 save('N4_results.json',rows);np.savez_compressed(R/'N4_predictions.npz',**arrays)
 scores=[]
 for w in WIDTHS:
  for m in ARMS:
   a=[r['history'][0] for r in rank if r['width']==w and r['mode']==m]
   if a:scores.append(dict(width=w,mode=m,n=len(a),acc=float(np.mean([h['val_accuracy'] for h in a])),nll=float(np.mean([h['val_nll'] for h in a]))))
 save('N4_validation_rank.json',scores);print('N4 ranked',scores)
if __name__=='__main__':
 if sys.argv[1]=='train':
  assert not (R/'N4_freeze.json').exists();assert sha(__file__)==json.loads((R/'N4_seal.json').read_text())['source_sha256'];jobs=list(itertools.product(WIDTHS,SEEDS,ARMS));a=int(sys.argv[2]) if len(sys.argv)>2 else 0;b=int(sys.argv[3]) if len(sys.argv)>3 else len(jobs)
  with mp.get_context('fork').Pool(4) as pool:
   for i,x in enumerate(pool.imap_unordered(work,jobs[a:b])):print(i+1,x,flush=True)
 else:{'data':data,'freeze':freeze,'eval':evaluate}[sys.argv[1]]()
