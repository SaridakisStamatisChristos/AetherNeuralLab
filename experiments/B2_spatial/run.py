import io,json,sys,time,platform,hashlib,zipfile
from pathlib import Path
import numpy as np, torch, sklearn
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
OUT=Path(__file__).parent
SEEDS=[17,29,43]; EPOCHS=40
D1=[(a,b) for a in range(-1,2) for b in range(-1,2) if (a,b)!=(0,0)]
D2=[(a,b) for a in range(-2,3) for b in range(-2,3) if max(abs(a),abs(b))==2]
def shift(x,a,b):
    z=torch.zeros_like(x); z[...,max(0,a):min(8,8+a),max(0,b):min(8,8+b)]=x[...,max(0,-a):min(8,8-a),max(0,-b):min(8,8-b)]; return z
def model(pad):
    return nn.Sequential(nn.Conv2d(1,8,3,padding=1,padding_mode=pad),nn.ReLU(),nn.Conv2d(8,16,3,padding=1,padding_mode=pad),nn.ReLU(),nn.Conv2d(16,24,3,padding=1,padding_mode=pad),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(24,10))
def b1(arch):
    if arch=='mlp': return nn.Sequential(nn.Flatten(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(128,88),nn.ReLU(),nn.Linear(88,10))
def main(archive,mode):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    X,y=load_digits(return_X_y=True); x=torch.tensor(X.reshape(-1,1,8,8)/16,dtype=torch.float32); t=torch.tensor(y,dtype=torch.long)
    dev,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=771); tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=771)
    assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
    loss=nn.CrossEntropyLoss(); versions=torch.stack([x[tr]]+[shift(x[tr],a,b) for a,b in D1]); yt=t[tr]
    test={'clean':[x[te]],'shift1':[shift(x[te],a,b) for a,b in D1],'shift2':[shift(x[te],a,b) for a,b in D2],'circular1':[torch.roll(x[te],(a,b),(-2,-1)) for a,b in D1]}
    def logits(m,v,tta=False):
        def f(w): return torch.cat([m(b) for b in w.split(128)])
        return torch.stack([f(v)]+[f(shift(v,a,b)) for a,b in D1]).mean(0) if tta else f(v)
    @torch.no_grad()
    def scores(m,tta=False):
        m.eval(); out={}; preds=[]
        for k,vs in test.items():
            c=[]; l=[]
            for v in vs:
                z=logits(m,v,tta); p=z.argmax(1); preds.append(p); c.append(int((p==t[te]).sum())); l.append(float(loss(z,t[te])))
            out[k]={'correct':c,'count':len(te)*len(vs),'accuracy':sum(c)/(len(te)*len(vs)),'loss':float(np.mean(l))}
        return out,torch.cat(preds)
    @torch.no_grad()
    def invariance(m):
        m.eval(); v=x[te[:16]]; z=m(v); return max(float((m(torch.roll(v,(a,b),(-2,-1)))-z).abs().max()) for a in range(8) for b in range(8))
    rows=[]
    if mode=='baseline':
        with zipfile.ZipFile(archive) as z:
            historical=json.loads(z.read('B1_cnn_factorial/results.json'))
            for arch in ['mlp','cnn']:
                for aug in [False,True]:
                    for seed in SEEDS:
                        m=b1(arch); m.load_state_dict(torch.load(io.BytesIO(z.read(f'B1_cnn_factorial/{arch}_{int(aug)}_{seed}.pt')),weights_only=True,map_location='cpu')); s,_=scores(m)
                        old=next(r for r in historical['runs'] if r['arch']==arch and r['augmentation']==aug and r['seed']==seed)
                        assert s['clean']['correct'][0]==old['test']['clean']['correct']; assert s['shift1']['correct']==[old['test'][f'{a},{b}']['correct'] for a,b in D1]
                        rows.append(dict(arch=arch,aug=aug,seed=seed,params=sum(p.numel() for p in m.parameters()),test=s))
                        if arch=='cnn' and aug:
                            s,_=scores(m,True); rows.append(dict(arch='cnn_tta9',aug=aug,seed=seed,params=sum(p.numel() for p in m.parameters()),test=s))
        (OUT/'baseline.json').write_text(json.dumps(rows,indent=2)); print('B1 replays complete'); return
    if mode=='summary':
        base=json.loads((OUT/'baseline.json').read_text()); rows=[r for pad in ['zeros','circular'] for aug in [0,1] for r in json.loads((OUT/f'{pad}_{aug}.json').read_text())]; summary=[]
        for arch,aug in dict.fromkeys((r['arch'],r['aug']) for r in base+rows):
            rr=[r for r in base+rows if (r['arch'],r['aug'])==(arch,aug)]; summary.append(dict(arch=arch,aug=aug,params=rr[0]['params'],means={k:float(np.mean([r['test'][k]['accuracy'] for r in rr])) for k in test},sd={k:float(np.std([r['test'][k]['accuracy'] for r in rr],ddof=1)) for k in test}))
        report=dict(environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,device='CPU',threads=1),protocol='Legacy A3 split; fixed B1 training settings; identical new architectures except padding; validation clean loss; B1 checkpoints replayed; shift2 held out from augmentation, not external images; TTA averages nine zero-shift logits',b1_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),seeds=SEEDS,epochs=EPOCHS,split={k:v.tolist() for k,v in [('train',tr),('validation',va),('test',te)]},baseline=base,runs=rows,summary=summary)
        (OUT/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps(summary,indent=2)); return
    pad,a=mode.split('_'); aug=bool(int(a))
    for seed in SEEDS:
        torch.manual_seed(seed); m=model(pad); opt=torch.optim.Adam(m.parameters(),lr=.001); g=torch.Generator().manual_seed(seed+1000); ag=torch.Generator().manual_seed(seed+2000); hist=[]; best_loss=float('inf'); start=time.perf_counter()
        for ep in range(1,EPOCHS+1):
            m.train()
            for batch in torch.randperm(len(tr),generator=g).split(64):
                if aug:
                    choice=torch.randint(1,9,(len(batch),),generator=ag); choice[torch.rand(len(batch),generator=ag)>=.5]=0; xb=versions[choice,batch]
                else: xb=versions[0,batch]
                opt.zero_grad(); loss(m(xb),yt[batch]).backward(); opt.step()
            m.eval()
            with torch.no_grad(): v=logits(m,x[va]); vl=float(loss(v,t[va])); vc=int((v.argmax(1)==t[va]).sum())
            hist.append([ep,vl,vc])
            if vl<best_loss: best_loss=vl; best_epoch=ep; best={k:v.detach().clone() for k,v in m.state_dict().items()}
        seconds=time.perf_counter()-start; path=OUT/f'{pad}_{int(aug)}_{seed}.pt'; torch.save(best,path); m.load_state_dict(best); s,p=scores(m); m2=model(pad); m2.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')); s2,p2=scores(m2); assert s==s2 and torch.equal(p,p2)
        delta=invariance(m); assert pad!='circular' or delta<1e-4
        row=dict(arch=pad,aug=aug,seed=seed,params=sum(p.numel() for p in m.parameters()),best_epoch=best_epoch,seconds=seconds,history=hist,test=s,checkpoint_replay=True,max_circular_logit_delta=delta); rows.append(row); (OUT/f'{mode}.json').write_text(json.dumps(rows,indent=2)); print(pad,aug,seed,[round(v['accuracy']*100,2) for v in s.values()],delta,flush=True)
if __name__=='__main__': main(sys.argv[1],sys.argv[2])
