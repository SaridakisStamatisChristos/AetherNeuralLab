import json, hashlib, platform, time
from pathlib import Path
import numpy as np
import sklearn, torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch import nn
OUT=Path(__file__).parent
SEEDS=[17,29,43]; BUDGETS=[.1,.3,1.]; EPOCHS=40
KINDS=['clean','noise_0.10','noise_0.25','shift','occlusion']
NAMES=['svm','mlp_clean','mlp_noise_aug']
def corrupt(x,kind,rng):
    z=x.reshape(-1,8,8).copy()
    if kind.startswith('noise'): z=np.clip(z+rng.normal(0,float(kind.split('_')[1]),z.shape),0,1)
    elif kind=='shift':
        for i,(dy,dx) in enumerate(rng.integers(-1,2,(len(z),2))):
            if dy==dx==0: dx=1
            a=z[i].copy(); z[i]=0; z[i,max(0,dy):min(8,8+dy),max(0,dx):min(8,8+dx)]=a[max(0,-dy):min(8,8-dy),max(0,-dx):min(8,8-dx)]
    elif kind=='occlusion':
        for i,(a,b) in enumerate(rng.integers(0,7,(len(z),2))): z[i,a:a+2,b:b+2]=0
    elif kind!='clean': raise ValueError(kind)
    return z.reshape(-1,64).astype(np.float32)
def model(): return nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    X,y=load_digits(return_X_y=True); X=(X/16).astype(np.float32); idx=np.arange(len(y))
    dev,te=train_test_split(idx,test_size=.2,stratify=y,random_state=771)
    tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=771)
    assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
    test={k:corrupt(X[te],k,np.random.default_rng(900+i)) for i,k in enumerate(KINDS)}
    xv=torch.from_numpy(X[va]); yv=torch.tensor(y[va]); loss=nn.CrossEntropyLoss()
    rows=[]; subsets={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed); pc=[rng.permutation(tr[y[tr]==c]) for c in range(10)]
        previous=set()
        for frac in BUDGETS:
            sub=np.sort(np.concatenate([a[:max(1,round(len(a)*frac))] for a in pc])); subsets[f'{seed}/{frac}']=sub.tolist()
            assert previous<=set(sub) and not set(sub)&(set(va)|set(te)); previous=set(sub)
            for name in NAMES:
                start=time.perf_counter(); history=[]; replay=None; best_epoch=None
                if name=='svm':
                    m=SVC(C=10,gamma='scale').fit(X[sub],y[sub]); scores={k:int(np.sum(m.predict(v)==y[te])) for k,v in test.items()}; val_correct=int(np.sum(m.predict(X[va])==y[va])); val_loss=None
                else:
                    torch.manual_seed(seed); m=model(); opt=torch.optim.Adam(m.parameters(),lr=.001); g=torch.Generator().manual_seed(seed+1000); ag=torch.Generator().manual_seed(seed+2000); xt=torch.from_numpy(X[sub]); yt=torch.tensor(y[sub]); best_loss=float('inf')
                    for ep in range(1,EPOCHS+1):
                        m.train()
                        for b in torch.randperm(len(sub),generator=g).split(64):
                            xb=xt[b].clone()
                            if name=='mlp_noise_aug':
                                mask=torch.rand(len(xb),generator=ag)<.5; xb[mask]=(xb[mask]+torch.randn(xb[mask].shape,generator=ag)*.15).clamp(0,1)
                            opt.zero_grad(); loss(m(xb),yt[b]).backward(); opt.step()
                        m.eval()
                        with torch.no_grad(): z=m(xv); vl=loss(z,yv).item(); vc=int((z.argmax(1)==yv).sum())
                        history.append([ep,vl,vc])
                        if vl<best_loss: best_loss=vl; best_epoch=ep; best={k:v.detach().clone() for k,v in m.state_dict().items()}
                    p=OUT/f'{name}_{seed}_{frac}.pt'; torch.save(best,p); m.load_state_dict(best); m.eval()
                    with torch.no_grad(): scores={k:int((m(torch.from_numpy(v)).argmax(1).numpy()==y[te]).sum()) for k,v in test.items()}; val_correct=int((m(xv).argmax(1)==yv).sum()); val_loss=loss(m(xv),yv).item()
                    m2=model(); m2.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')); m2.eval()
                    with torch.no_grad(): replay=all(torch.equal(m2(torch.from_numpy(v)).argmax(1),m(torch.from_numpy(v)).argmax(1)) for v in test.values()) and loss(m2(xv),yv).item()==val_loss
                    assert replay
                row=dict(seed=seed,budget=frac,model=name,n_train=len(sub),test_correct=scores,val_correct=val_correct,val_loss=val_loss,best_epoch=best_epoch,seconds=time.perf_counter()-start,checkpoint_replay=replay,history=history)
                rows.append(row); (OUT/'partial.json').write_text(json.dumps(rows,indent=2)); print(seed,frac,name,scores,flush=True)
    summary=[]
    for frac in BUDGETS:
        for name in NAMES:
            rr=[r for r in rows if r['budget']==frac and r['model']==name]; means={k:float(np.mean([r['test_correct'][k]/len(te) for r in rr])) for k in KINDS}; sd={k:float(np.std([r['test_correct'][k]/len(te) for r in rr],ddof=1)) for k in KINDS}
            summary.append(dict(budget=frac,model=name,n_train=[r['n_train'] for r in rr],mean=means,sd=sd,mean_corrupt=float(np.mean([means[k] for k in KINDS if k!='clean']))))
    report=dict(protocol='A3 partition reused; nested stratified train subsets; fixed corruption draws; exploratory test comparisons, not external validation. Noise augmentation on 50% of minibatch examples, sigma 0.15, clipped. Fixed 40 epochs; minimum clean validation loss selects MLP checkpoint. SVM C=10 gamma=scale. No tuning on corruption results.',environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,device='CPU',threads=1),seeds=SEEDS,budgets=BUDGETS,epochs=EPOCHS,split={k:v.tolist() for k,v in [('train',tr),('validation',va),('test',te)]},subset_indices=subsets,test_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in test.items()},summary=summary,runs=rows)
    (OUT/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
