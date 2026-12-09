"""Frozen C/D/E external evaluation; no neural training. Arguments: extracted A-E root, MNIST artifact ZIP, output directory."""
import sys,json,hashlib,zipfile,gzip,struct,importlib.util,zlib,platform
from pathlib import Path
import numpy as np,torch,scipy,sklearn
from scipy.fft import dctn,idctn
from scipy.special import logsumexp
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def mod(name,path,run=None):
 if run is not None:sys.modules['run']=run
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main(root,artifact,out):
 out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1);torch.use_deterministic_algorithms(True);counts={}
 for suffix in ('ABC','ABCD','ABCDE'):
  m=load(root/f'manifest_{suffix}.json');assert all(sha((root/k).read_bytes())==v for k,v in m.items());counts[suffix]=len(m)
 raw=artifact.read_bytes();assert sha(raw)=='1cced177584b58591ccc78e47400438a01719e622068e51975018ae4ea8a32db'
 with zipfile.ZipFile(artifact) as z:
  assert z.testzip() is None;files={n:z.read(n) for n in ('t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz')};assert all(sha(b) in z.read('SHA256SUMS').decode() for b in files.values());assert [hashlib.md5(b).hexdigest() for b in files.values()]==['9fb629c4189551a2d022fa330f9573f3','ec29112dd5afa0611ce80d1b7f02629c']
 ib,lb=map(gzip.decompress,files.values());assert struct.unpack('>IIII',ib[:16])==(2051,10000,28,28);assert struct.unpack('>II',lb[:8])==(2049,10000)
 pixels=np.frombuffer(ib[16:],np.uint8).reshape(10000,28,28);y=np.frombuffer(lb[8:],np.uint8).astype(np.int64);assert np.bincount(y,minlength=10).tolist()==[980,1135,1032,1010,982,892,958,1028,974,1009]
 w=np.maximum(0,np.minimum(7*(np.arange(8)[:,None]+1),2*(np.arange(28)[None,:]+1))-np.maximum(7*np.arange(8)[:,None],2*np.arange(28)[None,:]));sums=w@pixels.astype(np.int32)@w.T;assert np.array_equal(sums,np.repeat(np.repeat(pixels,2,axis=1),2,axis=2).reshape(-1,8,7,8,7).sum((2,4)))
 X=(sums.reshape(-1,64)/(49*255)).astype(np.float32);orig,labels=load_digits(return_X_y=True);orig=(orig/16).astype(np.float32);tr=np.array(load(root/'C/runs/protocol.json')['split']['train']);assert list(tr)==load(root/'D/split.json')['train']==load(root/'E/split.json')['train']
 src={r.tobytes() for r in np.rint(orig*16).astype(np.uint8)};matches=np.array([r.tobytes() in src for r in np.rint(X*16).astype(np.uint8)]);exact=len(set(map(tuple,X))&set(map(tuple,orig)));X=X[~matches];y=y[~matches];assert len(X)>9500
 save(out/'provenance.json',{'workflow_run':48275037624,'artifact_id':16268524321,'artifact_sha256':sha(raw),'file_sha256':{k:sha(v) for k,v in files.items()},'source':'https://storage.googleapis.com/cvdf-datasets/mnist/','original_rows':10000,'exact_float_unique_overlap':exact,'quantized_overlap_rows_removed':int(matches.sum()),'evaluated_rows':len(X),'class_counts':np.bincount(y,minlength=10).tolist(),'transform':'exact area average 28x28 to 8x8, divide by 255, float32; no tuning','preprocessed_sha256':sha(X.tobytes()+y.tobytes()),'manifest_counts':counts,'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'scope':'independent MNIST acquisition; implementation-level replay, not independent institution; C digit tasks and D1/E1, synthetic tasks retain historical qualification'})
 np.savez_compressed(out/'evaluation_inputs.npz',x=X,y=y,original_indices=np.flatnonzero(~matches));xt=torch.tensor(X);rows=[];maxrec=0.;maxlogit=0.;predictions={}
 c=mod('c_run',root/'C/run.py');ca=mod('c_audit',root/'C/audit.py');conds=c.conditions(xt)
 def mse(a,b):return float(np.square(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)).mean())
 for f in sorted((root/'C/runs').glob('*.json')):
  if f.stem=='protocol':continue
  r=load(f);k=r['kind'];d=r['dim'];key=f.stem
  if k=='pca':
   a=np.load(f.with_suffix('.npz'));mean,basis=a['mean'],a['basis'];enc=lambda x:(np.asarray(x)-mean)@basis.T;dec=lambda z:z@basis+mean;ne=lambda x:(np.asarray(x,dtype=np.float64)-mean)@basis.astype(np.float64).T;nd=lambda z:z@basis.astype(np.float64)+mean
  elif k=='dct':
   ids=sorted(range(64),key=lambda j:(j//8+j%8,j))[:d];j=np.arange(8);T=np.cos(np.pi*(j[None,:]+.5)*j[:,None]/8)*.5;T[0]/=np.sqrt(2);basis=np.kron(T,T)[ids];ne=lambda x:np.asarray(x)@basis.T;nd=lambda z:z@basis;enc=lambda x:dctn(np.asarray(x).reshape(-1,8,8),axes=(-2,-1),norm='ortho').reshape(-1,64)[:,ids]
   def dec(z):
    a=np.zeros((len(z),64),np.float32);a[:,ids]=z;return idctn(a.reshape(-1,8,8),axes=(-2,-1),norm='ortho').reshape(-1,64)
  else:
   wp=f.with_suffix('.pt');assert sha(wp.read_bytes())==r['weight_sha256'];state=torch.load(wp,map_location='cpu',weights_only=True);s={n:v.numpy().astype(np.float64) for n,v in state.items()};m=c.AE(k,d);m.load_state_dict(state);m.eval();enc=lambda x:m.encode(torch.as_tensor(x,dtype=torch.float32)).detach().numpy();dec=lambda z:m.dec(torch.as_tensor(z,dtype=torch.float32)).detach().numpy();ne=lambda x:ca.fn(s,k,'enc',np.asarray(x,dtype=np.float64))[:,:d];nd=lambda z:ca.fn(s,k,'dec',z)
  z=enc(X);nz=ne(X);probe=LogisticRegression(C=1,max_iter=1500).fit(enc(orig[tr]),labels[tr]);pr=probe.predict(z);assert np.mean(pr!=probe.predict(nz))<.001;predictions[key]=pr;robust={}
  for name,w0 in conds.items():
   a=np.clip(dec(enc(w0)),0,1);b=np.clip(nd(ne(w0)),0,1);delta=abs(mse(a,X)-mse(b,X));assert delta<1e-6;maxrec=max(maxrec,delta);robust[name]=mse(a,X)
  quant={}
  for b in (2,4,8,16):
   h=(f.parent/f'{key}_q{b}.bin').read_bytes()[:12+8*d];lo=np.frombuffer(h[12:12+4*d],dtype='<f4');hi=np.frombuffer(h[12+4*d:],dtype='<f4');scale=np.maximum(hi-lo,1e-8);levels=(1<<b)-1;codes=np.rint(np.clip((z-lo)/scale,0,1)*levels).astype(np.uint16);packed=c.pack(codes,b);assert np.array_equal(c.unpack(packed,*codes.shape,b),codes);dq=(lo+codes.astype(np.float64)/levels*scale).astype(np.float32);v=mse(np.clip(dec(dq),0,1),X);delta=abs(v-mse(np.clip(nd(dq),0,1),X));assert delta<1e-6;maxrec=max(maxrec,delta);quant[str(b)]={'mse':v,'entropy_bits':c.entropy(codes,b),'packed_bytes':12+8*d+len(packed),'zlib_bytes':12+8*d+len(zlib.compress(packed)),'saturated_fraction':float(np.mean((z<lo)|(z>hi))),'probe_accuracy':float(probe.score(dq,y))}
  rows.append({'key':key,'campaign':'C','kind':k,'dim':d,'beta':r.get('beta',0),'seed':r.get('seed'),'historical_mse':r['mse'],'historical_probe_accuracy':r['probe_accuracy'],'mse':robust['clean:0'],'probe_accuracy':float(np.mean(pr==y)),'robust':robust,'quant':quant});save(out/'results.json',rows)
 print('C',len(rows),'max MSE delta',maxrec,flush=True)
 for stage in ('D','E'):
  run=mod(stage+'_run',root/stage/'run.py');audit=mod(stage+'_audit',root/stage/'audit.py',run);n=0
  for f in sorted((root/stage/'runs').glob(stage+'1*.json')):
   r=load(f);wp=f.with_suffix('.pt');assert sha(wp.read_bytes())==r['weight_sha256'];state=torch.load(wp,map_location='cpu',weights_only=True);s={k:v.numpy().astype(np.float64) for k,v in state.items()}
   if stage=='D':k=r['kind'];m=run.Net(k,8,r['hidden'],10);oracle=lambda x:audit.forward(s,k,x)
   else:cfg=r['config'];k=cfg[3];m=run.make(cfg);oracle=lambda x:audit.forward(s,cfg,x)
   m.load_state_dict(state);m.eval();a=[];b=[]
   with torch.no_grad():
    for batch in xt.reshape(-1,8,8).split(256):a.append(m(batch).numpy());b.append(oracle(batch.numpy()))
   a=np.concatenate(a);b=np.concatenate(b);delta=float(np.max(np.abs(a-b)));assert delta<2e-4;maxlogit=max(maxlogit,delta);pr=a.argmax(-1);assert np.mean(pr!=b.argmax(-1))<.001;predictions[f.stem]=pr;loss=float(np.mean(logsumexp(a.astype(np.float64),axis=1)-a[np.arange(len(y)),y]));conf=np.zeros((10,10),int);np.add.at(conf,(y,pr),1)
   rows.append({'key':f.stem,'campaign':stage,'kind':k,'seed':r['seed'] if stage=='D' else cfg[8],'accuracy':float(np.mean(pr==y)),'historical_accuracy':r['accuracy'],'loss':loss,'confusion':conf.tolist(),'max_logit_delta':delta});n+=1;save(out/'results.json',rows)
  print(stage,n,'max logit delta',maxlogit,flush=True)
 lg=LogisticRegression(C=1,max_iter=1500).fit(orig[tr],labels[tr]);pred=lg.predict(X);rows.append({'key':'logistic','campaign':'baseline','kind':'logistic','accuracy':float(np.mean(pred==y))});predictions['logistic']=pred
 assert sum(r['campaign']=='C' for r in rows)==55 and sum(r['campaign']=='D' for r in rows)==12 and sum(r['campaign']=='E' for r in rows)==9
 save(out/'results.json',rows);np.savez_compressed(out/'predictions.npz',**predictions);save(out/'audit.json',{'frozen_neural_models':66,'classical_C':10,'logistic_baseline':1,'C_robustness_replays':55*len(conds),'C_quantized_replays':55*4,'max_mse_delta':maxrec,'max_logit_delta':maxlogit,'no_neural_training':True});print('DONE',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main(*map(Path,sys.argv[1:4]))
