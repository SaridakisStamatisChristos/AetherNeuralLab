import json, platform, time, hashlib
from pathlib import Path
import numpy as np
import sklearn, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
OUT=Path(__file__).parent
SEEDS=[17,29,43]
CONFIGS={
'reference':([128,64],'relu',0.,'adam',.001,0.),
'narrow':([32,16],'relu',0.,'adam',.001,0.),
'wide':([256,128],'relu',0.,'adam',.001,0.),
'gelu':([128,64],'gelu',0.,'adam',.001,0.),
'dropout':([128,64],'relu',.2,'adam',.001,0.),
'adamw':([128,64],'relu',0.,'adamw',.001,.01),
'sgd':([128,64],'relu',0.,'sgd',.05,0.),
'fast_adam':([128,64],'relu',0.,'adam',.003,0.)}
def model_for(name):
    widths,act,drop,*_=CONFIGS[name]; layers=[]
    for a,b in zip([64]+widths,widths):
        layers.extend([nn.Linear(a,b),nn.ReLU() if act=='relu' else nn.GELU()])
        if drop: layers.append(nn.Dropout(drop))
    return nn.Sequential(*layers,nn.Linear(widths[-1],10))
def run():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    X,y=load_digits(return_X_y=True)
    x,t=torch.tensor(X/16,dtype=torch.float32),torch.tensor(y,dtype=torch.long)
    dev,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=771)
    tr,va=train_test_split(dev,test_size=.25,stratify=y[dev],random_state=771)
    assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
    loss=nn.CrossEntropyLoss()
    def evaluate(m,idx):
        m.eval()
        with torch.no_grad():
            z=m(x[idx]); return dict(loss=loss(z,t[idx]).item(),correct=int((z.argmax(1)==t[idx]).sum()),count=len(idx))
    rows=[]
    for name in CONFIGS:
        for seed in SEEDS:
            torch.manual_seed(seed); m=model_for(name)
            *_,opt,lr,wd=CONFIGS[name]
            optimizer=torch.optim.SGD(m.parameters(),lr=lr,momentum=.9) if opt=='sgd' else (torch.optim.AdamW if opt=='adamw' else torch.optim.Adam)(m.parameters(),lr=lr,weight_decay=wd)
            gen=torch.Generator().manual_seed(seed+1000); history=[]; best_loss=float('inf'); start=time.perf_counter()
            for epoch in range(1,41):
                m.train()
                for batch in torch.randperm(len(tr),generator=gen).split(64):
                    idx=tr[batch.numpy()]; optimizer.zero_grad(); loss(m(x[idx]),t[idx]).backward(); optimizer.step()
                val=evaluate(m,va); history.append(dict(epoch=epoch,**val))
                if val['loss']<best_loss:
                    best_loss=val['loss']; best_epoch=epoch; best={k:v.detach().clone() for k,v in m.state_dict().items()}
            elapsed=time.perf_counter()-start; p=OUT/f'{name}_{seed}.pt'; torch.save(best,p)
            replay=model_for(name); replay.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')); val=evaluate(replay,va)
            assert all(val[k]==history[best_epoch-1][k] for k in val)
            row=dict(name=name,seed=seed,params=sum(p.numel() for p in m.parameters()),best_epoch=best_epoch,seconds=elapsed,validation=val,history=history)
            rows.append(row); (OUT/f'{name}_{seed}.json').write_text(json.dumps(row,indent=2)); print(name,seed,val,flush=True)
    summary={name:dict(mean_val_loss=float(np.mean([r['validation']['loss'] for r in rows if r['name']==name])),mean_val_accuracy=float(np.mean([r['validation']['correct']/len(va) for r in rows if r['name']==name])),params=next(r['params'] for r in rows if r['name']==name),mean_seconds=float(np.mean([r['seconds'] for r in rows if r['name']==name]))) for name in CONFIGS}
    winner=min(summary,key=lambda n:summary[n]['mean_val_loss']); selection=dict(winner=winner,criterion='minimum mean validation cross entropy',summary=summary)
    (OUT/'selection.json').write_text(json.dumps(selection,indent=2)); test={}
    for name in dict.fromkeys([winner,'reference']):
        test[name]=[]
        for seed in SEEDS:
            m=model_for(name); m.load_state_dict(torch.load(OUT/f'{name}_{seed}.pt',weights_only=True,map_location='cpu')); test[name].append(dict(seed=seed,**evaluate(m,te)))
    report=dict(protocol='Fixed 60/20/20 stratified partition; three initialization/batch seeds per configuration; 40 epochs; test evaluated only for selected config and reference. Dataset reused from A1/A2; no external independent confirmation.',environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,threads=1,device='CPU'),split={k:dict(count=len(v),sha256=hashlib.sha256(np.asarray(v,dtype='<i8').tobytes()).hexdigest()) for k,v in [('train',tr),('validation',va),('test',te)]},configs=CONFIGS,seeds=SEEDS,selection=selection,test=test,runs=rows,checkpoint_validation_replays=len(rows))
    (OUT/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps(dict(selection=selection,test=test),indent=2))
if __name__=='__main__': run()
