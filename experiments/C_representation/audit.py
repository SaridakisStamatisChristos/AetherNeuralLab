"""Independent numerical oracle (NumPy forward; scalar bit decoder); same host/data, not independent institution."""
import json,hashlib,sys,zlib,struct,zipfile
from pathlib import Path
import numpy as np,torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from scipy.fft import dctn,idctn
from threadpoolctl import threadpool_limits

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def err(a,b):return float(np.square(a.astype('float64')-b.astype('float64')).mean())
def linear(a,w,b):return a@w.T+b
def sigmoid(a):return 1/(1+np.exp(-np.clip(a,-700,700)))
def fn(s,k,side,a):
 if k=='linear':return linear(a,s[side+'.weight'],s[side+'.bias'])
 h=np.maximum(linear(a,s[side+'.0.weight'],s[side+'.0.bias']),0);v=linear(h,s[side+'.2.weight'],s[side+'.2.bias'])
 return sigmoid(v) if side=='dec' else v

def bits(raw,n,d,b):
 # deliberately distinct scalar bit-index implementation
 vals=np.empty(n*d,dtype=np.int64)
 for i in range(n*d):
  vals[i]=sum(((raw[(i*b+j)//8]>>((i*b+j)%8))&1)<<j for j in range(b))
 return vals.reshape(n,d)
def audit(root,external,hist):
 torch.set_num_threads(1);p=json.loads((root/'protocol.json').read_text());X,y=load_digits(return_X_y=True);X=(X/16).astype('float32');assert hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()==p['dataset_sha256'];assert sha(root.parent/'run.py')==p['source_sha256'];tr,va,te=(np.array(p['split'][s]) for s in ('train','validation','test'));assert len(set(tr)|set(va)|set(te))==len(X)==len(tr)+len(va)+len(te);assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
 assert sha(hist)=='bba78bfd79d6f47a2d58256f000a2525f4338f73e88c716c5ebd01f48c9fecd9';assert zipfile.ZipFile(hist).testzip() is None
 raw=external.read_bytes();assert hashlib.sha256(raw).hexdigest()=='e59e0cd93764b6a5688659264de557f58a933e2bf7bd9e4b3db5a8809d29bdc7';ext=np.array([[int(v,17) for v in s[:64]] for s in raw.decode().splitlines()])/16;assert not set(map(tuple,ext))&set(map(tuple,X));assert len(set(map(tuple,ext)))==100
 rows=[];max_delta=0.;max_kl=0.;streams=0;epochs=0;weights=0;probes=0;baseline_checks=0;robust_checks=0
 for f in sorted(root.glob('*.json')):
  if f.name=='protocol.json':continue
  r=json.loads(f.read_text());k=r['kind'];d=r['dim'];key=f.stem
  if k=='pca':
   a=np.load(root/f'{key}.npz');mean=a['mean'].astype('float64');basis=a['basis'].astype('float64');_,_,v=np.linalg.svd(X[tr].astype('float64')-X[tr].mean(0,dtype='float64'),full_matrices=False);assert np.max(np.abs(basis.T@basis-v[:d].T@v[:d]))<2e-4;enc=lambda w:(w-mean)@basis.T;dec=lambda z:z@basis+mean;baseline_checks+=1
  elif k=='dct':
   # independent analytic DCT matrix
   j=np.arange(8);T=np.cos(np.pi*(j[None,:]+.5)*j[:,None]/8)*.5;T[0]/=np.sqrt(2);M=np.kron(T,T);ids=sorted(range(64),key=lambda j:(j//8+j%8,j))[:d];basis=M[ids];enc=lambda w:w@basis.T;dec=lambda z:z@basis;baseline_checks+=1
  else:
   wp=root/f'{key}.pt';assert sha(wp)==r['weight_sha256'];s={k:v.numpy().astype('float64') for k,v in torch.load(wp,map_location='cpu',weights_only=True).items()};assert sum(v.size for v in s.values())==r['params'];weights+=1;h=r['history'];assert len(h)==r['epochs']==50;assert [q['epoch'] for q in h]==list(range(1,51));assert min(h,key=lambda q:q['val_objective'])['epoch']==r['selected_epoch'];epochs+=len(h)
   enc=lambda w:fn(s,k,'enc',w)[:,:d];dec=lambda z:fn(s,k,'dec',z)
   if k=='vae':
    a=fn(s,k,'enc',X[te]);mu=a[:,:d];lv=np.clip(a[:,d:],-12,8);kl=.5*(mu**2+np.exp(lv)-1-lv).sum(1).mean();delta=abs(kl-r['generative']['test_kl']);assert delta<1e-5;max_kl=max(max_kl,delta);assert int((mu.var(0)>.01).sum())==r['generative']['active_mu_variance_gt_0_01'];samples=np.load(root/f'{key}_samples.npz');assert samples['samples'].shape==(256,64) and samples['interpolation'].shape==(11,64);assert abs(float(samples['samples'].var(0).mean())-r['generative']['sample_pixel_variance'])<1e-7
  z=enc(X[te]);zt=enc(X[tr]);delta=abs(err(np.clip(dec(z),0,1),X[te])-r['mse']);assert delta<1e-6,(key,delta);max_delta=max(max_delta,delta);assert abs(err(np.clip(dec(enc(ext)),0,1),ext)-r['external_mse'])<1e-6
  for i,(name,amount) in enumerate([('clean',0),('noise',.15),('noise',.3),('noise',.5),('shift',1),('shift',2),('occlusion',2),('occlusion',4)]):
   w=X[te].copy();g=torch.Generator().manual_seed(971+i)
   if name=='noise':w=np.clip(w+amount*torch.randn(w.shape,generator=g).numpy(),0,1)
   elif name=='shift':
    src=w.reshape(-1,8,8);dst=np.zeros_like(src)
    for i0 in range(8):
     for j0 in range(8):
      if i0+amount<8 and j0-amount>=0:dst[:,i0+amount,j0-amount]=src[:,i0,j0]
    w=dst.reshape(-1,64)
   elif name=='occlusion':
    for ix,(row,col) in enumerate(torch.randint(0,9-amount,(len(w),2),generator=g).tolist()):
     for i0 in range(row,row+amount):
      for j0 in range(col,col+amount):w[ix,i0*8+j0]=0
   delta=abs(err(np.clip(dec(enc(w)),0,1),X[te])-r['robust'][f'{name}:{amount}']);assert delta<1e-6,(key,name,amount,delta);max_delta=max(max_delta,delta);robust_checks+=1
  # Refit probe on independent forward values; numerical tolerance of one example.
  probe=LogisticRegression(C=1,max_iter=1500).fit(zt,y[tr]);acc=probe.score(z,y[te]);assert abs(acc-r['probe_accuracy'])<=1/len(te)+1e-12,(key,acc,r['probe_accuracy']);probes+=1
  for b in (2,4,8,16):
   a=(root/f'{key}_q{b}.bin').read_bytes();c=(root/f'{key}_q{b}.zlib').read_bytes();n,dim,bitsize=struct.unpack('<III',a[:12]);assert (n,dim,bitsize)==(len(te),d,b);size=12+8*d;lo=np.frombuffer(a[12:12+4*d],dtype='<f4').astype('float64');hi=np.frombuffer(a[12+4*d:size],dtype='<f4').astype('float64');assert c[:size]==a[:size];assert zlib.decompress(c[size:])==a[size:];assert len(a)==size+(n*d*b+7)//8;assert len(c)==r['quant'][str(b)]['zlib_bytes'];assert len(a)==r['quant'][str(b)]['packed_bytes'];assert np.max(np.abs(lo-zt.min(0)))<2e-5 and np.max(np.abs(hi-zt.max(0)))<2e-5
   q=bits(a[size:],n,d,b);dq=lo+q/((1<<b)-1)*np.maximum(hi-lo,1e-8);delta=abs(err(np.clip(dec(dq),0,1),X[te])-r['quant'][str(b)]['mse']);assert delta<1e-6,(key,b,delta);max_delta=max(max_delta,delta);streams+=1
  rows.append(dict(key=key,mse=r['mse'],probe_delta=float(abs(acc-r['probe_accuracy']))))
 assert (weights,epochs,baseline_checks,streams)==(45,2250,10,220),(weights,epochs,baseline_checks,streams)
 return dict(weights_replayed=weights,epochs_verified=epochs,baselines_independently_recomputed=baseline_checks,bitstreams_decoded=streams,probes_refit=probes,robustness_checks=robust_checks,max_mse_delta=max_delta,max_kl_delta=max_kl,external_same_acquisition_rows=len(ext),independence='Independent numerical implementation, same runtime and source dataset; no independent provider attestation.',rows=rows)
if __name__=='__main__':
 with threadpool_limits(limits=1):
  result=audit(*map(Path,sys.argv[1:4]));Path(sys.argv[4]).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
