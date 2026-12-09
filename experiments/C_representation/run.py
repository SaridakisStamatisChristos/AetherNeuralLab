import json,copy,hashlib,io,os,sys,time,zlib,platform
from pathlib import Path
import numpy as np,torch,sklearn,scipy
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.fft import dctn,idctn
from threadpoolctl import threadpool_limits
SEEDS=(17,29,43); DIMS=(2,4,8,16,32); EPOCHS=50

def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,b):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_bytes(b);os.replace(t,p)
def dump(p,r):save(p,json.dumps(r,allow_nan=False,indent=2).encode())
def data():
 x,y=load_digits(return_X_y=True);x=torch.tensor(x/16,dtype=torch.float32)
 dev,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=771);tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=771)
 assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
 return x,y,tr,va,te
class AE(nn.Module):
 def __init__(self,k,d):
  super().__init__();self.k=k
  self.enc=nn.Linear(64,d) if k=='linear' else nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,d*(2 if k=='vae' else 1)))
  self.dec=nn.Linear(d,64) if k=='linear' else nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,64),nn.Sigmoid())
 def encode(self,x):
  a=self.enc(x);return a.chunk(2,-1)[0] if self.k=='vae' else a
 def forward(self,x,sample=False,g=None):
  a=self.enc(x)
  if self.k=='vae':
   mu,lv=a.chunk(2,-1);lv=lv.clamp(-12,8);z=mu+torch.exp(lv/2)*torch.randn(mu.shape,generator=g) if sample else mu
   return self.dec(z),-.5*(1+lv-mu.square()-lv.exp()).sum(1).mean()
  return self.dec(a),torch.tensor(0.)
def corrupt(x,k,a,g):
 if k=='clean':return x.clone()
 if k=='noise':return (x+a*torch.randn(x.shape,generator=g)).clamp(0,1)
 x=x.reshape(-1,8,8);b=torch.zeros_like(x);s=int(a)
 if k=='shift':b[:,s:,:8-s]=x[:,:8-s,s:]
 elif k=='occlusion':
  b=x.clone()
  for i,(r,c) in enumerate(torch.randint(0,9-s,(len(x),2),generator=g).tolist()):b[i,r:r+s,c:c+s]=0
 else:raise ValueError(k)
 return b.reshape(-1,64)
CONDS=[('clean',0),('noise',.15),('noise',.3),('noise',.5),('shift',1),('shift',2),('occlusion',2),('occlusion',4)]
def conditions(x):return {f'{k}:{a}':corrupt(x,k,a,torch.Generator().manual_seed(971+i)) for i,(k,a) in enumerate(CONDS)}
def mse(a,b):return float(np.mean((np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))**2))
def pack(q,b):return np.packbits(((q.reshape(-1,1)>>np.arange(b))&1).astype(np.uint8).reshape(-1),bitorder='little').tobytes()
def unpack(raw,n,d,b):return (np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder='little')[:n*d*b].reshape(-1,b)*(1<<np.arange(b))).sum(1).reshape(n,d)
def entropy(q,b):
 c=np.bincount(q.ravel(),minlength=1<<b);p=c[c>0]/q.size;return float(-np.sum(p*np.log2(p)))
def metrics(enc,dec,x,y,tr,te,ext,params,out,key):
 t=time.perf_counter();zt=enc(x[tr]);z=enc(x[te]);rec=np.clip(dec(z),0,1);elapsed=time.perf_counter()-t
 probe=LogisticRegression(C=1,max_iter=1500).fit(zt,y[tr]);r=dict(mse=mse(rec,x[te]),probe_accuracy=float(probe.score(z,y[te])),encode_decode_seconds=elapsed,params=params,latent_variance=np.var(z,axis=0).tolist(),robust={},quant={})
 for k,w in conditions(x[te]).items():r['robust'][k]=mse(np.clip(dec(enc(w)),0,1),x[te])
 if ext is not None:r['external_mse']=mse(np.clip(dec(enc(ext)),0,1),ext)
 lo=zt.min(0).astype('<f4');hi=zt.max(0).astype('<f4');scale=np.maximum(hi-lo,1e-8);raw_input=pack(np.rint(x[te].numpy()*16).astype(np.uint8),5)
 for b in (2,4,8,16):
  n=(1<<b)-1;q=np.rint(np.clip((z-lo)/scale,0,1)*n).astype(np.uint16);raw=pack(q,b);qq=unpack(raw,*q.shape,b);assert np.array_equal(q,qq);dq=(lo+qq/n*scale).astype(np.float32)
  h=np.array([len(z),z.shape[1],b],dtype='<u4').tobytes()+lo.tobytes()+hi.tobytes();packed=h+raw;compressed=h+zlib.compress(raw);assert zlib.decompress(compressed[len(h):])==raw
  save(out/f'{key}_q{b}.bin',packed);save(out/f'{key}_q{b}.zlib',compressed)
  r['quant'][str(b)]=dict(mse=mse(np.clip(dec(dq),0,1),x[te]),probe_accuracy=float(probe.score(dq,y[te])),entropy_bits=entropy(q,b),coordinate_entropy_bits=float(np.mean([entropy(c,b) for c in q.T])),saturated_fraction=float(np.mean((z<lo)|(z>hi))),packed_bytes=len(packed),zlib_bytes=len(compressed),raw5_bytes=len(raw_input),raw5_zlib_bytes=len(zlib.compress(raw_input)),ratio_payload=len(raw_input)/len(compressed),ratio_with_raw_model=len(raw_input)/(len(compressed)+4*params))
 return r
def train(k,d,s,beta,x,y,tr,va,te,ext,out):
 key=f'{k}_{d}_{s}_{beta:g}';jp=out/f'{key}.json';wp=out/f'{key}.pt'
 if jp.exists() and wp.exists():
  r=json.loads(jp.read_text());assert sha(wp.read_bytes())==r['weight_sha256'];return r
 torch.manual_seed(s);m=AE(k,d);opt=torch.optim.Adam(m.parameters(),lr=.003);g=torch.Generator().manual_seed(s+1000);cg=torch.Generator().manual_seed(s+2000);hist=[];best=float('inf');start=time.perf_counter()
 vi=corrupt(x[va],'noise',.3,torch.Generator().manual_seed(211)) if k=='denoise' else x[va]
 for ep in range(1,EPOCHS+1):
  m.train();losses=[];kls=[]
  for ix in torch.randperm(len(tr),generator=g).split(64):
   w=x[tr[ix]];inp=corrupt(w,'noise',.3,cg) if k=='denoise' else w;pred,kl=m(inp,True,cg);loss=(pred-w).square().mean()+beta*kl
   opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach())*len(w));kls.append(float(kl.detach())*len(w))
  m.eval()
  with torch.no_grad():
   pred,kl=m(vi);vm=float((pred-x[va]).square().mean());vk=float(kl);v=vm+beta*vk
  hist.append(dict(epoch=ep,train_objective=sum(losses)/len(tr),train_kl=sum(kls)/len(tr),val_mse=vm,val_kl=vk,val_objective=v))
  if v<best:best=v;state=copy.deepcopy(m.state_dict());selected=ep
 seconds=time.perf_counter()-start;m.load_state_dict(state);m.eval();buf=io.BytesIO();torch.save(state,buf);save(wp,buf.getvalue())
 @torch.no_grad()
 def enc(w):return m.encode(torch.as_tensor(w,dtype=torch.float32)).numpy()
 @torch.no_grad()
 def dec(z):return m.dec(torch.as_tensor(z,dtype=torch.float32)).numpy()
 r=metrics(enc,dec,x,y,tr,te,ext,sum(p.numel() for p in m.parameters()),out,key);r.update(kind=k,dim=d,seed=s,beta=beta,epochs=EPOCHS,selected_epoch=selected,train_seconds=seconds,history=hist,weight_sha256=sha(wp.read_bytes()),serialized_model_bytes=wp.stat().st_size)
 if k=='vae':
  with torch.no_grad():
   mu,lv=m.enc(x[te]).chunk(2,-1);lv=lv.clamp(-12,8);per=.5*(mu.square()+lv.exp()-1-lv).mean(0);samples=dec(torch.randn((256,d),generator=torch.Generator().manual_seed(502)));z=enc(x[te[:2]]);inter=dec(np.linspace(z[0],z[1],11));near=np.min(((samples[:,None,:]-x[tr].numpy()[None,:,:])**2).mean(-1),axis=1);ids=np.random.default_rng(42).integers(0,256,(256,2))
   r['generative']=dict(test_kl=float(per.sum()),kl_per_coordinate=per.tolist(),active_mu_variance_gt_0_01=int((mu.var(0,unbiased=False)>.01).sum()),sample_pixel_variance=float(samples.var(0).mean()),sample_pair_mse=mse(samples[ids[:,0]],samples[ids[:,1]]),nearest_train_mse_mean=float(near.mean()),interpolation_step_mse=[mse(a,b) for a,b in zip(inter[:-1],inter[1:])]);np.savez_compressed(out/f'{key}_samples.npz',samples=samples,interpolation=inter)
 dump(jp,r);print(key,round(r['mse'],6),flush=True);return r
def baseline(k,d,x,y,tr,te,ext,out):
 key=f'{k}_{d}';jp=out/f'{key}.json'
 if jp.exists():return json.loads(jp.read_text())
 start=time.perf_counter()
 if k=='pca':
  p=PCA(n_components=d,svd_solver='full').fit(x[tr].numpy());mean=p.mean_;basis=p.components_;enc=lambda w:(np.asarray(w)-mean)@basis.T;dec=lambda z:z@basis+mean;params=mean.size+basis.size;np.savez(out/f'{key}.npz',mean=mean,basis=basis)
 else:
  idx=np.array(sorted(range(64),key=lambda j:(j//8+j%8,j))[:d]);params=0
  def enc(w):return dctn(np.asarray(w).reshape(-1,8,8),axes=(-2,-1),norm='ortho').reshape(-1,64)[:,idx]
  def dec(z):
   a=np.zeros((len(z),64),np.float32);a[:,idx]=z;return idctn(a.reshape(-1,8,8),axes=(-2,-1),norm='ortho').reshape(-1,64)
 elapsed=time.perf_counter()-start;r=metrics(enc,dec,x,y,tr,te,ext,params,out,key);r.update(kind=k,dim=d,fit_seconds=elapsed);dump(jp,r);print(key,round(r['mse'],6),flush=True);return r
def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);stage=sys.argv[2];torch.set_num_threads(1);torch.use_deterministic_algorithms(True);x,y,tr,va,te=data();ext=None
 if len(sys.argv)>3:
  raw=Path(sys.argv[3]).read_bytes();assert sha(raw)=='e59e0cd93764b6a5688659264de557f58a933e2bf7bd9e4b3db5a8809d29bdc7';ar=np.array([[int(v,17) for v in s] for s in raw.decode().splitlines()]);assert ar.shape==(100,65);assert not set(map(tuple,ar[:,:64]))&set(map(tuple,(x.numpy()*16).astype(int)));ext=torch.tensor(ar[:,:64]/16,dtype=torch.float32)
 protocol=dict(seeds=SEEDS,dims=DIMS,epochs=EPOCHS,split={k:v.tolist() for k,v in [('train',tr),('validation',va),('test',te)]},dataset_sha256=sha(x.numpy().tobytes()+y.tobytes()),source_sha256=sha(Path(__file__).read_bytes()),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,external=bool(ext is not None),selection='lowest validation objective only')
 if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==json.loads(json.dumps(protocol))
 else:dump(out/'protocol.json',protocol)
 with threadpool_limits(limits=1):
  if stage in ('C1','C2'):
   for d in ((2,4,8) if stage=='C1' else (16,32)):
    for k in ('pca','dct'):baseline(k,d,x,y,tr,te,ext,out)
    for k in ('linear','nonlinear'):
     for s in SEEDS:train(k,d,s,0,x,y,tr,va,te,ext,out)
  elif stage=='C3':
   for d in (8,16):
    for s in SEEDS:train('denoise',d,s,0,x,y,tr,va,te,ext,out)
  elif stage=='C4':
   for b in (.001,.01,.1):
    for s in SEEDS:train('vae',8,s,b,x,y,tr,va,te,ext,out)
  else:raise ValueError(stage)
if __name__=='__main__':main()
