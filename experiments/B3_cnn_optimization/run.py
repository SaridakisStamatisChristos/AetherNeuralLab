import json,time,platform,sys
from pathlib import Path
import numpy as np, torch, sklearn
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
OUT=Path(__file__).parent
SEEDS=[17,29,43]; EPOCHS=60
D1=[(a,b) for a in range(-1,2) for b in range(-1,2) if (a,b)!=(0,0)]
D2=[(a,b) for a in range(-2,3) for b in range(-2,3) if max(abs(a),abs(b))==2]
ARMS=[('zeros',1),('zeros',2),('circular',1),('circular',2)]
def shift(x,a,b):
    z=torch.zeros_like(x); z[...,max(0,a):min(8,8+a),max(0,b):min(8,8+b)]=x[...,max(0,-a):min(8,8-a),max(0,-b):min(8,8-b)]; return z
class Net(nn.Module):
    def __init__(self,pad,dilation):
        super().__init__(); layers=[]
        for a,b,d in [(1,16,1),(16,32,dilation),(32,40,1)]:
            layers.extend([nn.Conv2d(a,b,3,padding=d,dilation=d,padding_mode=pad,bias=False),nn.BatchNorm2d(b),nn.ReLU()])
        self.features=nn.Sequential(*layers); self.head=nn.Linear(80,10)
    def forward(self,x):
        z=self.features(x); return self.head(torch.cat([z.mean((-2,-1)),z.amax((-2,-1))],1))
def main(mode):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    X,y=load_digits(return_X_y=True); x=torch.tensor(X.reshape(-1,1,8,8)/16,dtype=torch.float32); t=torch.tensor(y,dtype=torch.long)
    dev,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=771); tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=771)
    assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
    versions=torch.stack([x[tr]]+[shift(x[tr],a,b) for a,b in D1]); yt=t[tr]; loss=nn.CrossEntropyLoss()
    vshift=torch.stack([shift(x[va],a,b) for a,b in D1])[torch.arange(len(va))%8,torch.arange(len(va))]
    test={'clean':[x[te]],'shift1':[shift(x[te],a,b) for a,b in D1],'shift2':[shift(x[te],a,b) for a,b in D2],'circular1':[torch.roll(x[te],(a,b),(-2,-1)) for a,b in D1]}
    @torch.no_grad()
    def logits(m,v):
        m.eval(); return torch.cat([m(b) for b in v.split(128)])
    @torch.no_grad()
    def scores(m):
        out={}; preds=[]
        for k,vs in test.items():
            c=[]; l=[]
            for v in vs:
                z=logits(m,v); p=z.argmax(1); preds.append(p); c.append(int((p==t[te]).sum())); l.append(float(loss(z,t[te])))
            out[k]=dict(correct=c,count=len(te)*len(vs),accuracy=sum(c)/(len(te)*len(vs)),loss=float(np.mean(l)))
        return out,torch.cat(preds)
    if mode=='summary':
        rows=[json.loads((OUT/f'{pad}_{d}_{s}.json').read_text()) for pad,d in ARMS for s in SEEDS]; summary=[]
        for pad,d in ARMS:
            rr=[r for r in rows if r['pad']==pad and r['dilation']==d]
            summary.append(dict(pad=pad,dilation=d,params=rr[0]['params'],validation_loss=float(np.mean([r['best_val'] for r in rr])),means={k:float(np.mean([r['test'][k]['accuracy'] for r in rr])) for k in test},sd={k:float(np.std([r['test'][k]['accuracy'] for r in rr],ddof=1)) for k in test},mean_seconds=float(np.mean([r['seconds'] for r in rr])),median_inference_ms=float(np.median([r['inference_ms'] for r in rr])),max_cyclic_delta=max(r['max_cyclic_delta'] for r in rr)))
        report=dict(environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,device='CPU',threads=1),protocol='Legacy A3 split; fixed 2x2 padding/dilation factorial; 50% radius-one augmentation; mean clean and fixed shifted validation loss selects epochs; same architecture and optimizer steps; test radius-two not trained; no external dataset',seeds=SEEDS,epochs=EPOCHS,split={k:v.tolist() for k,v in [('train',tr),('validation',va),('test',te)]},summary=summary,runs=rows)
        (OUT/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps(summary,indent=2)); return
    pad,d,s=mode.split('_'); d=int(d); s=int(s); assert (pad,d) in ARMS and s in SEEDS
    torch.manual_seed(s); m=Net(pad,d); opt=torch.optim.Adam(m.parameters(),lr=.001); g=torch.Generator().manual_seed(s+1000); ag=torch.Generator().manual_seed(s+2000); hist=[]; best_val=float('inf'); start=time.perf_counter()
    for ep in range(1,EPOCHS+1):
        m.train()
        for batch in torch.randperm(len(tr),generator=g).split(64):
            choice=torch.randint(1,9,(len(batch),),generator=ag); choice[torch.rand(len(batch),generator=ag)>=.5]=0; xb=versions[choice,batch]
            opt.zero_grad(); loss(m(xb),yt[batch]).backward(); opt.step()
        with torch.no_grad():
            vc=logits(m,x[va]); vs=logits(m,vshift); lc=float(loss(vc,t[va])); ls=float(loss(vs,t[va])); vl=(lc+ls)/2
            hist.append([ep,lc,ls,int((vc.argmax(1)==t[va]).sum()),int((vs.argmax(1)==t[va]).sum())])
        if vl<best_val: best_val=vl; best_epoch=ep; best={k:v.detach().clone() for k,v in m.state_dict().items()}
    seconds=time.perf_counter()-start; path=OUT/f'{mode}.pt'; torch.save(best,path); m.load_state_dict(best); result,p=scores(m); m2=Net(pad,d); m2.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')); result2,p2=scores(m2); assert result==result2 and torch.equal(p,p2)
    v=x[te[:16]]; z=logits(m,v); delta=max(float((logits(m,torch.roll(v,(a,b),(-2,-1)))-z).abs().max()) for a in range(8) for b in range(8)); assert pad!='circular' or delta<1e-4
    for _ in range(3): logits(m,x[te])
    timing=[]
    for _ in range(9): start=time.perf_counter(); logits(m,x[te]); timing.append((time.perf_counter()-start)*1000)
    row=dict(pad=pad,dilation=d,seed=s,params=sum(p.numel() for p in m.parameters()),best_epoch=best_epoch,best_val=best_val,seconds=seconds,history=hist,test=result,checkpoint_replay=True,max_cyclic_delta=delta,inference_ms=float(np.median(timing)))
    (OUT/f'{mode}.json').write_text(json.dumps(row,indent=2)); print(mode,[round(v['accuracy']*100,2) for v in result.values()],round(seconds,2),delta,flush=True)
if __name__=='__main__': main(sys.argv[1])
