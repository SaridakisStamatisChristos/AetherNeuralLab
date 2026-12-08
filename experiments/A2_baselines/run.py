import json,time,platform
from pathlib import Path
import numpy as np
import sklearn,torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
OUT=Path(__file__).parent
SEEDS=[101,202,303,404,505]
ARCH={'MLP-32':[32],'MLP-128-64':[128,64],'MLP-64x3':[64,64,64]}
def run():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    X,y=load_digits(return_X_y=True); X=(X/16).astype(np.float32)
    x,t=torch.from_numpy(X),torch.from_numpy(y.astype(np.int64)); rows=[]
    for seed in SEEDS:
        tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
        tr,va=train_test_split(tr,test_size=.2,stratify=y[tr],random_state=seed)
        assert len(set(tr)&set(te))==len(set(va)&set(te))==len(set(tr)&set(va))==0
        for name,clf in [('Logistic',LogisticRegression(C=1,max_iter=2000)),('RBF-SVM',SVC(C=10,gamma='scale')),('KNN-3',KNeighborsClassifier(n_neighbors=3))]:
            start=time.perf_counter(); clf.fit(X[tr],y[tr]); elapsed=time.perf_counter()-start
            rows.append(dict(seed=seed,model=name,test=float(clf.score(X[te],y[te])),validation=float(clf.score(X[va],y[va])),seconds=elapsed))
        for name,widths in ARCH.items():
            torch.manual_seed(seed); layers=[]
            for a,b in zip([64]+widths,widths+[10]):
                layers.append(nn.Linear(a,b))
                if b!=10: layers.append(nn.ReLU())
            model=nn.Sequential(*layers); opt=torch.optim.Adam(model.parameters(),lr=.001); loss=nn.CrossEntropyLoss()
            loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x[tr],t[tr]),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
            best_loss=float('inf'); history=[]; start=time.perf_counter()
            for epoch in range(1,51):
                model.train()
                for xb,yb in loader:
                    opt.zero_grad(); l=loss(model(xb),yb); l.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    v=model(x[va]); vl=loss(v,t[va]).item(); vacc=(v.argmax(1)==t[va]).float().mean().item()
                history.append([epoch,vl,vacc])
                if vl<best_loss:
                    best_loss=vl; best_epoch=epoch; best={k:v.detach().clone() for k,v in model.state_dict().items()}
            elapsed=time.perf_counter()-start; model.load_state_dict(best)
            with torch.no_grad():
                pred=model(x[te]).argmax(1).numpy(); val=model(x[va]).argmax(1).numpy()
            torch.save(best,OUT/f'{name}_{seed}.pt')
            rows.append(dict(seed=seed,model=name,test=float(np.mean(pred==y[te])),validation=float(np.mean(val==y[va])),seconds=elapsed,parameters=sum(p.numel() for p in model.parameters()),best_epoch=best_epoch,history=history))
        (OUT/f'run_{seed}.json').write_text(json.dumps([r for r in rows if r['seed']==seed],indent=2)); print('completed seed',seed,flush=True)
    summary={}
    for name in dict.fromkeys(r['model'] for r in rows):
        subset=[r for r in rows if r['model']==name]; acc=[r['test'] for r in subset]
        summary[name]=dict(mean=float(np.mean(acc)),sd=float(np.std(acc,ddof=1)),min=min(acc),max=max(acc),mean_seconds=float(np.mean([r['seconds'] for r in subset])),parameters=subset[0].get('parameters'),scores=acc)
    report=dict(protocol='Five repeated stratified 64/16/20 splits; fixed configurations; validation-loss checkpointing for MLP; overlapping samples across splits and A1; descriptive statistics only',environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,device='CPU',threads=1),seeds=SEEDS,summary=summary,runs=rows)
    (OUT/'results.json').write_text(json.dumps(report,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1): run()
