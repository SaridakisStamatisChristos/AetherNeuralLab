import io,json,hashlib,zipfile,sys,platform,importlib.util,tempfile
from pathlib import Path
import numpy as np,torch,sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
H=['e9cd78819e9bf4367b7ff8a83f861d9aa500795dc1a80c2052e34d0947ff36be','875bbe330e719ac970e1abc8d290f965800d784b351490a262147de24862b5a3','dbab89ddfa222e5da147efc29e1817a1b0f1a20e6019d3e97b9d349015e72422','884664bb85571f43342d0fa7dc3414e54fbf61a01abb310031c36c0ea7ffff9b']
D1=[(a,b) for a in range(-1,2) for b in range(-1,2) if a or b];D2=[(a,b) for a in range(-2,3) for b in range(-2,3) if max(abs(a),abs(b))==2]
def shift(x,a,b):
 z=torch.zeros_like(x)
 for r in range(8):
  for c in range(8):
   if 0<=r+a<8 and 0<=c+b<8:z[...,r+a,c+b]=x[...,r,c]
 return z
def views(x):return {'clean':[x],'shift1':[shift(x,*d) for d in D1],'shift2':[shift(x,*d) for d in D2],'circular1':[torch.roll(x,d,(-2,-1)) for d in D1]}
def evaluate(m,vs,y,tta=False):
 def f(x):return torch.cat([m(b) for b in x.split(128)])
 zz=[torch.stack([f(w)]+[f(shift(w,*d)) for d in D1]).mean(0) if tta else f(w) for w in vs]
 return [int((z.argmax(1)==y).sum()) for z in zz],float(np.mean([float(torch.nn.functional.cross_entropy(z,y)) for z in zz]))
def main(root,ext,out):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);data={};zs={};mods={};prefix={};sources={}
  for n,h in enumerate(H,1):
   p=(list(root.glob(f'AetherNeuralLab_B{n}.zip'))+list(root.glob(f'*/AetherNeuralLab_B{n}.zip')))[0];assert hashlib.sha256(p.read_bytes()).hexdigest()==h
   z=zipfile.ZipFile(p);assert z.testzip() is None;zs[n]=z;prefix[n]=next(k.rsplit('/',1)[0] for k in z.namelist() if k.endswith('/results.json'));data[n]=json.loads(z.read(prefix[n]+'/results.json'));src=z.read(prefix[n]+'/run.py');sources[n]={'sha256':hashlib.sha256(src).hexdigest(),'git_blob':hashlib.sha1(f'blob {len(src)}\0'.encode()+src).hexdigest()}
   if n<4:
    f=tmp/f'b{n}.py';f.write_bytes(src);spec=importlib.util.spec_from_file_location(f'b{n}',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);mods[n]=m
  assert data[2]['b1_sha256']==H[0] and data[4]['input_sha256']==H[2]
  X,y=load_digits(return_X_y=True);x=torch.tensor(X.reshape(-1,1,8,8)/16,dtype=torch.float32);t=torch.tensor(y,dtype=torch.long)
  dev,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=771);tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=771)
  for n in (1,2,3):assert all(data[n]['split'][k]==a.tolist() for k,a in [('train',tr),('validation',va),('test',te)])
  assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
  raw=ext.read_bytes();h=2166136261
  for b in raw:h=((h^b)*16777619)&0xffffffff
  assert h==0xa4221f20
  ar=np.array([[int(v,17) for v in s] for s in raw.decode().splitlines()]);assert ar.shape==(100,65) and ar[:,-1].max()<10
  known={tuple(row.astype(int)) for row in X};assert not any(tuple(row) in known for row in ar[:,:64]);assert len({tuple(row) for row in ar[:,:64]})==100
  ex=torch.tensor(ar[:,:64].reshape(-1,1,8,8)/16,dtype=torch.float32);ey=torch.tensor(ar[:,-1],dtype=torch.long);v=views(x[te]);ev=views(ex);rows=[];b4=[];delta=0.;svm=SVC(C=10,gamma='scale').fit(X[tr].astype(np.float32)/16,y[tr]);svmext={k:[int((svm.predict(w.reshape(-1,64).numpy())==ey.numpy()).sum()) for w in vs] for k,vs in ev.items()}
  for k,w in [('clean',v['clean'][0])]+[(f'{a},{b}',w) for (a,b),w in zip(D1,v['shift1'])]:assert int((svm.predict(w.reshape(-1,64).numpy())==y[te]).sum())==data[1]['svm_scores'][k]
  for n in (1,2,3):
   for r in data[n]['runs']:
    s=r['seed']
    if n==1:arch=r['arch'];aug=r['augmentation'];key=f'{arch}_{int(aug)}_{s}';m=mods[n].model(arch)
    elif n==2:arch=r['arch'];key=f'{arch}_{int(r["aug"])}_{s}';m=mods[n].model(arch)
    else:arch=r['pad'];key=f'{arch}_{r["dilation"]}_{s}';m=mods[n].Net(arch,r['dilation'])
    m.load_state_dict(torch.load(io.BytesIO(zs[n].read(prefix[n]+'/'+key+'.pt')),weights_only=True,map_location='cpu'));m.eval();assert sum(p.numel() for p in m.parameters())==r['params'];hist={};cyclic=None
    for k,ws in v.items():
     if n==1 and k not in ('clean','shift1'):continue
     counts,loss=evaluate(m,ws,t[te]);hist[k]=counts
     if n==1:
      old=[r['test']['clean']] if k=='clean' else [r['test'][f'{a},{b}'] for a,b in D1];assert counts==[q['correct'] for q in old];old_loss=float(np.mean([q['loss'] for q in old]))
     else:assert counts==r['test'][k]['correct'];old_loss=r['test'][k]['loss']
     delta=max(delta,abs(loss-old_loss));assert abs(loss-old_loss)<1e-5
    if arch=='circular':
     base=m(x[te[:16]]);cyclic=max(float((m(torch.roll(x[te[:16]],(a,b),(-2,-1)))-base).abs().max()) for a in range(8) for b in range(8));assert cyclic<1e-4
    if n==1:
     for name,tta in [(arch,False)]+([('cnn_tta9',True)] if arch=='cnn' and aug else []):
      old=next(q for q in data[2]['baseline'] if q['arch']==name and q['aug']==aug and q['seed']==s)
      for k,ws in v.items():assert evaluate(m,ws,t[te],tta)[0]==old['test'][k]['correct']
      if tta:rows.append(dict(campaign=2,key=f'cnn_tta9_{s}',external={k:evaluate(m,ws,ey,True)[0] for k,ws in ev.items()},derived=True))
    if n==3:
     old=next(q for q in data[4]['runs'] if (q['pad'],q['dilation'],q['seed'])==(arch,r['dilation'],s))
     def features(w):
      p=[[],[],[]]
      for b in w.split(128):
       for i,l in enumerate(m.features):
        b=l(b)
        if i%3==2:p[i//3].append(torch.cat([b.mean((-2,-1)),b.amax((-2,-1))],1))
      return [torch.cat(a) for a in p]
     a,b,c=(features(x[idx]) for idx in (tr,va,te));sf=[features(w) for w in v['shift2']];pd=ad=0.
     for l in range(3):
      cent=torch.stack([a[l][t[tr]==k].mean(0) for k in range(10)])
      def probe(f):return float((torch.cdist(f,cent).argmin(1)==t[te]).float().mean())
      pd=max(pd,abs(probe(c[l])-old['layers'][l]['centroid_clean']),abs(float(np.mean([probe(f[l]) for f in sf]))-old['layers'][l]['centroid_shift2']))
     def mask(f,ids):
      z=f.clone();z[:,list(ids)+[i+40 for i in ids]]=0;return z
     def acc(f):return float((m.head(f).argmax(1)==t[te]).float().mean())
     def ce(f):return float(torch.nn.functional.cross_entropy(m.head(f),t[va]))
     base=ce(b[-1]);cd=float(np.max(np.abs(np.array([ce(mask(b[-1],[i]))-base for i in range(40)])-old['validation_channel_loss_delta'])))
     for arm in old['ablation'].values():
      for ids,e in zip(arm['channels'],arm['scores']):ad=max(ad,abs(acc(mask(c[-1],ids))-e[0]),abs(float(np.mean([acc(mask(f[-1],ids)) for f in sf]))-e[1]))
     assert max(pd,ad,cd)<1e-5;b4.append(dict(key=key,probe_delta=pd,ablation_delta=ad,channel_delta=cd))
    rows.append(dict(campaign=n,key=key,historical=hist,external={k:evaluate(m,ws,ey)[0] for k,ws in ev.items()},cyclic_delta=cyclic));print(n,key,rows[-1]['external']['clean'],flush=True)
  groups={}
  for r in rows:groups.setdefault(f'B{r["campaign"]}/{r["key"].rsplit("_",1)[0]}',[]).append(r)
  summary={k:{cond:float(np.mean([sum(r['external'][cond])/(len(ey)*len(r['external'][cond])) for r in rr])) for cond in ev} for k,rr in groups.items()};summary['SVM']={k:sum(c)/(len(ey)*len(c)) for k,c in svmext.items()}
  out.write_text(json.dumps(dict(environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,threads=1),archive_hashes=H,sources=sources,models_replayed=36,tta_replayed=3,svm_refit=1,max_loss_delta=delta,b4_checks=b4,external=dict(source='https://raw.githubusercontent.com/leolanggeng/assgn3_bagging_svm/main/optdigits.tra',provider='UCI Optical Recognition of Handwritten Digits DOI 10.24432/C50P49',sample_rule='floor((i+0.5)*3823/100), i=0..99, zero-based',sample_sha256=hashlib.sha256(raw).hexdigest(),sample_count=100,labels=np.bincount(ar[:,-1],minlength=10).tolist(),exact_overlap=0,summary=summary,svm_counts=svmext,limitation='Same acquisition dataset, separate original writer split; mirror not compared byte-for-byte to UCI original; systematic sample only; not MNIST or independent acquisition.'),runs=rows),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 with torch.inference_mode(),threadpool_limits(limits=1):main(*map(Path,sys.argv[1:]))
