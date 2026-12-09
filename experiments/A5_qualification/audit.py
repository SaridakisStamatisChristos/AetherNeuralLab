"""Audit unmodified historical ZIPs. Run with archive directory as argument."""
import sys, json, hashlib, zipfile, tempfile, pathlib, subprocess, platform
import numpy as np, torch, sklearn
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
P=pathlib.Path
ROOT=P(sys.argv[1]) if len(sys.argv)>1 else P(__file__).parent.parent
NAMES=['nn_lab.zip','AetherNeuralLab_A2.zip','AetherNeuralLab_A3.zip','AetherNeuralLab_A4.zip']
HASHES=['2fdb8b61939466fa7e503e3a23d0b5adb34d77b5aac5bcc80f16b11235d6b031','3aa67478165ae6e8947b0baf2eec3386242a30bf66a421392943662f05d76fed','3c11ca60b4701b5484aee5a7e5b9ae1431d668ad843ab584bf3c435197d460eb','5ea4cee91bc2516016d98e76bd8b4be67cd566bf1cf89f2c27b301d09b9ef14e']
X,y=load_digits(return_X_y=True); X=(X/16).astype(np.float32); x=torch.from_numpy(X); t=torch.tensor(y); torch.set_num_threads(1)
loss=nn.CrossEntropyLoss()
def split(seed,frac):
    a,b=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
    a,c=train_test_split(a,test_size=frac,stratify=y[a],random_state=seed)
    assert len(set(a)|set(b)|set(c))==len(a)+len(b)+len(c)==len(y)
    return a,c,b
def model(widths,act='relu',drop=0):
    layers=[]
    for a,b in zip([64]+list(widths),list(widths)):
        layers.extend([nn.Linear(a,b),nn.ReLU() if act=='relu' else nn.GELU()])
        if drop: layers.append(nn.Dropout(drop))
    return nn.Sequential(*layers,nn.Linear(widths[-1],10))
def load(p,widths,act='relu',drop=0):
    m=model(widths,act,drop); m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')); m.eval(); return m
@torch.no_grad()
def eval(m,idx):
    z=m(x[idx]); pred=z.argmax(1).numpy(); return int((pred==y[idx]).sum()),float(loss(z,t[idx])),pred
# Separate corruption implementation using coordinate mapping instead of slice assignments.
def corrupt(data,kind,seed):
    rng=np.random.default_rng(seed); a=data.reshape(-1,8,8).copy()
    if kind.startswith('noise'): a=np.clip(a+rng.normal(0,float(kind.split('_')[1]),a.shape),0,1)
    if kind=='shift':
        shifts=rng.integers(-1,2,(len(a),2)); out=np.zeros_like(a)
        for k,(dy,dx) in enumerate(shifts):
            if dy==dx==0: dx=1
            for i in range(8):
                for j in range(8):
                    if 0<=i+dy<8 and 0<=j+dx<8: out[k,i+dy,j+dx]=a[k,i,j]
        a=out
    if kind=='occlusion':
        for k,(i,j) in enumerate(rng.integers(0,7,(len(a),2))): a[k,i:i+2,j:j+2]=0
    return a.reshape(-1,64).astype(np.float32)
def main():
    report={'environment':{'python':platform.python_version(),'torch':torch.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__},'archives':{},'checks':{},'source_git_blobs':{}}
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        root=P(tmp)
        for n,h in zip(NAMES,HASHES):
            p=ROOT/n; digest=hashlib.sha256(p.read_bytes()).hexdigest(); assert digest==h
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None
                for name in z.namelist(): assert not P(name).is_absolute() and '..' not in P(name).parts
                z.extractall(root)
            report['archives'][n]=digest
        def read(d): return json.loads((root/d/'results.json').read_text())
        for d,f in [('nn_lab','train.py'),('A2_baselines','run.py'),('A3_ablations','run.py'),('A4_robustness','run.py')]:
            b=(root/d/f).read_bytes(); report['source_git_blobs'][d]=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
        d=root/'nn_lab'; r=read('nn_lab'); tr,va,te=split(42,.2); m=load(d/'weights.pt',[128,64]); c,l,p=eval(m,te); assert c==r['correct'] and np.array_equal(confusion_matrix(y[te],p,labels=range(10)),r['confusion_matrix']); assert abs(l-r['test_loss'])<1e-6
        assert min(r['history'],key=lambda a:a['val_loss'])['epoch']==r['best_epoch']; report['checks']['A1']={'neural_replays':1,'correct':c,'confusion_matrix_match':True}
        d=root/'A2_baselines'; r=read('A2_baselines'); counts={}; neural=classical=0
        for row in r['runs']:
            tr,va,te=split(row['seed'],.2); name=row['model']
            if name.startswith('MLP'):
                m=load(d/f"{name}_{row['seed']}.pt",{'MLP-32':[32],'MLP-128-64':[128,64],'MLP-64x3':[64,64,64]}[name]); c,_,_=eval(m,te); v,_,_=eval(m,va); assert min(row['history'],key=lambda h:h[1])[0]==row['best_epoch']; neural+=1
            else:
                m={'Logistic':LogisticRegression(C=1,max_iter=2000),'RBF-SVM':SVC(C=10,gamma='scale'),'KNN-3':KNeighborsClassifier(n_neighbors=3)}[name].fit(X[tr],y[tr]); c=int((m.predict(X[te])==y[te]).sum()); v=int((m.predict(X[va])==y[va]).sum()); classical+=1
            assert abs(c/len(te)-row['test'])<1e-7 and abs(v/len(va)-row['validation'])<1e-7; counts.setdefault(name,[]).append(c)
        report['checks']['A2']={'neural_replays':neural,'classical_refits':classical,'correct_counts':counts}
        d=root/'A3_ablations'; r=read('A3_ablations'); tr,va,te=split(771,.25); neural=0; losses={}
        for row in r['runs']:
            name=row['name']; widths,act,drop,*_=r['configs'][name]; m=load(d/f"{name}_{row['seed']}.pt",widths,act,drop); c,l,_=eval(m,va); assert c==row['validation']['correct'] and abs(l-row['validation']['loss'])<1e-6; assert min(row['history'],key=lambda h:h['loss'])['epoch']==row['best_epoch']; neural+=1; losses.setdefault(name,[]).append(l)
            if name in r['test']:
                e=next(e for e in r['test'][name] if e['seed']==row['seed']); c,l,_=eval(m,te); assert c==e['correct'] and abs(l-e['loss'])<1e-6
        assert min(losses,key=lambda n:np.mean(losses[n]))==r['selection']['winner']; report['checks']['A3']={'neural_replays':neural,'winner':r['selection']['winner'],'test':r['test']}
        d=root/'A4_robustness'; r=read('A4_robustness'); assert all(np.array_equal(a,r['split'][n]) for a,n in zip([tr,va,te],['train','validation','test'])); kinds=['clean','noise_0.10','noise_0.25','shift','occlusion']; tests={k:corrupt(X[te],k,900+i) for i,k in enumerate(kinds)}; assert all(hashlib.sha256(v.tobytes()).hexdigest()==r['test_sha256'][k] for k,v in tests.items()); neural=classical=0
        for seed in r['seeds']:
            prev=set()
            for budget in r['budgets']:
                sub=set(r['subset_indices'][f'{seed}/{budget}']); assert prev<=sub<=set(tr); prev=sub
        for row in r['runs']:
            name=row['model']; sub=r['subset_indices'][f"{row['seed']}/{row['budget']}"]; assert len(sub)==row['n_train']
            if name=='svm':
                m=SVC(C=10,gamma='scale').fit(X[sub],y[sub]); scores={k:int((m.predict(v)==y[te]).sum()) for k,v in tests.items()}; classical+=1
            else:
                m=load(d/f"{name}_{row['seed']}_{row['budget']}.pt",[128,64]);
                with torch.no_grad(): scores={k:int((m(torch.from_numpy(v)).argmax(1).numpy()==y[te]).sum()) for k,v in tests.items()}
                c,l,_=eval(m,va); assert c==row['val_correct'] and abs(l-row['val_loss'])<1e-6; assert min(row['history'],key=lambda h:h[1])[0]==row['best_epoch']; neural+=1
            assert scores==row['test_correct']
        report['checks']['A4']={'neural_replays':neural,'classical_refits':classical,'corruption_hashes_match':len(kinds),'nested_subsets':9}
        # Re-execute A1 source in a fresh directory, never overwrite historical artifacts.
        original=read('nn_lab'); subprocess.run([sys.executable,str(root/'nn_lab/train.py')],check=True,capture_output=True,text=True); new=read('nn_lab'); assert new['correct']==original['correct'] and new['best_epoch']==original['best_epoch']; max_delta=max(abs(a[k]-b[k]) for a,b in zip(new['history'],original['history']) for k in ('train_loss','val_loss','train_accuracy','val_accuracy')); report['checks']['fresh_A1']={'correct':new['correct'],'best_epoch':new['best_epoch'],'max_history_delta':max_delta,'identical_confusion_matrix':new['confusion_matrix']==original['confusion_matrix']}; assert max_delta<1e-6
    report['limitations']=['Same dataset across A1–A4; no external dataset qualification.','Shared test images and seeds are not independent population replicates.','Classical fits re-executed; neural checkpoint replay is not retraining except fresh A1.','No Windows, GPU, CI, or memory profiling qualification.']
    print(json.dumps(report,indent=2)); (P(__file__).parent/'audit_results.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__': main()
