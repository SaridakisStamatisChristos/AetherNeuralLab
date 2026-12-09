import json, time, hashlib, platform
from pathlib import Path
import numpy as np
import torch, sklearn
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
OUT=Path(__file__).parent
SEEDS=[17,29,43]
DIRS=[(a,b) for a in (-1,0,1) for b in (-1,0,1) if (a,b)!=(0,0)]
EPOCHS=40

def shift(x,a,b):
    z=torch.zeros_like(x)
    z[...,max(0,a):min(8,8+a),max(0,b):min(8,8+b)]=x[...,max(0,-a):min(8,8-a),max(0,-b):min(8,8-b)]
    return z

def model(arch):
    if arch=='mlp': return nn.Sequential(nn.Flatten(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    if arch=='cnn': return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(128,88),nn.ReLU(),nn.Linear(88,10))
    raise ValueError(arch)

def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    X,y=load_digits(return_X_y=True); x=torch.tensor(X.reshape(-1,1,8,8)/16,dtype=torch.float32); t=torch.tensor(y,dtype=torch.long)
    dev,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=771)
    tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=771)
    assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
    basis=torch.eye(64).reshape(64,1,8,8)
    for a,b in DIRS:
        oracle=torch.zeros_like(basis)
        for i in range(64):
            r,c=divmod(i,8); r+=a; c+=b
            if 0<=r<8 and 0<=c<8: oracle[i,0,r,c]=1
        assert torch.equal(shift(basis,a,b),oracle)
    test={'clean':x[te],**{f'{a},{b}':shift(x[te],a,b) for a,b in DIRS}}
    versions=torch.stack([x[tr]]+[shift(x[tr],a,b) for a,b in DIRS]); yt=t[tr]; loss=nn.CrossEntropyLoss()
    def evaluate(m,inputs,labels):
        m.eval()
        with torch.no_grad():
            z=m(inputs); p=z.argmax(1); return dict(correct=int((p==labels).sum()),count=len(labels),loss=loss(z,labels).item()),p
    rows=[]
    for arch in ['mlp','cnn']:
        for aug in [False,True]:
            for seed in SEEDS:
                torch.manual_seed(seed); m=model(arch); opt=torch.optim.Adam(m.parameters(),lr=.001)
                g=torch.Generator().manual_seed(seed+1000); ag=torch.Generator().manual_seed(seed+2000)
                hist=[]; best_loss=float('inf'); start=time.perf_counter()
                for ep in range(1,EPOCHS+1):
                    m.train()
                    for batch in torch.randperm(len(tr),generator=g).split(64):
                        if aug:
                            choice=torch.randint(1,9,(len(batch),),generator=ag); choice[torch.rand(len(batch),generator=ag)>=.5]=0; xb=versions[choice,batch]
                        else: xb=versions[0,batch]
                        opt.zero_grad(); loss(m(xb),yt[batch]).backward(); opt.step()
                    val,_=evaluate(m,x[va],t[va]); hist.append(dict(epoch=ep,**val))
                    if val['loss']<best_loss: best_loss=val['loss']; best_epoch=ep; best={k:v.detach().clone() for k,v in m.state_dict().items()}
                seconds=time.perf_counter()-start; path=OUT/f'{arch}_{int(aug)}_{seed}.pt'; torch.save(best,path); m.load_state_dict(best)
                replay=model(arch); replay.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
                val,_=evaluate(replay,x[va],t[va]); assert val['loss']==best_loss and val['correct']==hist[best_epoch-1]['correct']
                scores={}
                for k,v in test.items():
                    scores[k],p=evaluate(m,v,t[te]); s2,p2=evaluate(replay,v,t[te]); assert s2==scores[k] and torch.equal(p,p2)
                rows.append(dict(arch=arch,augmentation=aug,seed=seed,params=sum(p.numel() for p in m.parameters()),best_epoch=best_epoch,seconds=seconds,validation=val,test=scores,history=hist,checkpoint_replay=True))
                (OUT/'partial.json').write_text(json.dumps(rows,indent=2)); print(arch,aug,seed,scores['clean']['correct'],sum(v['correct'] for k,v in scores.items() if k!='clean'),flush=True)
    svm=SVC(C=10,gamma='scale').fit(x[tr].reshape(-1,64).numpy(),y[tr]); svm_scores={k:int((svm.predict(v.reshape(-1,64).numpy())==y[te]).sum()) for k,v in test.items()}
    summary=[]
    for arch in ['mlp','cnn']:
        for aug in [False,True]:
            rr=[r for r in rows if r['arch']==arch and r['augmentation']==aug]
            clean=[r['test']['clean']['correct']/len(te) for r in rr]; shifted=[sum(v['correct'] for k,v in r['test'].items() if k!='clean')/(8*len(te)) for r in rr]
            summary.append(dict(arch=arch,augmentation=aug,params=rr[0]['params'],clean=clean,shifted=shifted,mean_clean=float(np.mean(clean)),mean_shifted=float(np.mean(shifted)),mean_clean_loss=float(np.mean([r['test']['clean']['loss'] for r in rr])),mean_shift_loss=float(np.mean([v['loss'] for r in rr for k,v in r['test'].items() if k!='clean'])),mean_seconds=float(np.mean([r['seconds'] for r in rr]))))
    report=dict(protocol='Exploratory A3 split; 2x2 factorial; all eight nonzero one-pixel directions with zero padding; fixed hyperparameters; best clean validation loss; matched optimizer steps; augmentation 50% probability with uniform shift direction; reused test',environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,device='CPU',threads=1),seeds=SEEDS,epochs=EPOCHS,split={k:v.tolist() for k,v in [('train',tr),('validation',va),('test',te)]},test_sha256={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in test.items()},shift_oracle_checks=512,svm_scores=svm_scores,summary=summary,runs=rows)
    (OUT/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps(summary,indent=2)); print('svm',svm_scores)
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
