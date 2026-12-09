"""Correct the original baseline loop's partition-variable reuse; independently replay predictions."""
import argparse,pathlib,json,math
import numpy as np
from scipy.special import softmax,expit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from graphlab import ROOT,save,sha,SPLITS

def load(root,split):
 with np.load(root/f'data_{split}.npz',allow_pickle=False) as f:return tuple(f[k] for k in ('a','root','graph','node'))
def feat(a,r,task):
 d=a.sum(-1)
 if task=='graph':return np.stack([d.mean(1),d.std(1),d.min(1),d.max(1),(d==1).mean(1),np.trace(a.astype(float)@a@a,axis1=1,axis2=2)/6],1)
 return np.stack([d,np.eye(a.shape[1])[r],a[np.arange(len(a)),r],np.broadcast_to(d[np.arange(len(a)),r,None],d.shape)],-1).reshape(-1,4)
def matrix(data,task):
 a,r,g,d=data;return feat(a,r,task),g if task=='graph' else d.ravel()
def run(root):
 out=[];folder=root/'baseline_weights';folder.mkdir(exist_ok=True)
 for task in ('graph','node'):
  x_train,y_train=matrix(load(root,'train'),task)
  for name,est in [('logistic',LogisticRegression(max_iter=1000)),('random_forest',RandomForestClassifier(n_estimators=50,max_depth=8,random_state=17,n_jobs=1))]:
   est.fit(x_train,y_train);weights={'classes':est.classes_}
   if name=='logistic':weights.update(coef=est.coef_,intercept=est.intercept_)
   else:
    for i,tree in enumerate(est.estimators_):
     t=tree.tree_
     for k in ('children_left','children_right','feature','threshold','value'):weights[f'{i}_{k}']=getattr(t,k)
   file=folder/f'{task}_{name}.npz';np.savez_compressed(file,**weights)
   def replay(x):
    if name=='logistic':
     z=x@weights['coef'].T+weights['intercept'];p=expit(z[:,0]);return np.stack([1-p,p],1) if z.shape[1]==1 else softmax(z,axis=1)
    x=x.astype(np.float32);p=np.zeros((len(x),len(est.classes_)))
    for i in range(len(est.estimators_)):
     t={k:weights[f'{i}_{k}'] for k in ('children_left','children_right','feature','threshold','value')};j=np.zeros(len(x),dtype=int)
     while True:
      active=np.flatnonzero(t['children_left'][j]!=-1)
      if not len(active):break
      q=j[active];j[active]=np.where(x[active,t['feature'][q]]<=t['threshold'][q],t['children_left'][q],t['children_right'][q])
     v=t['value'][j,0,:];p+=v/v.sum(1,keepdims=True)
    return p/len(est.estimators_)
   row={'task':task,'kind':name,'train_sha256':sha((root/'data_train.npz').read_bytes()),'train_rows':len(y_train),'weights_sha256':sha(file.read_bytes()),'metrics':{}}
   for split in SPLITS:
    x,y=matrix(load(root,split),task);p=est.predict_proba(x);q=replay(x);err=float(np.max(np.abs(p-q)));assert err<1e-10,(task,name,split,err);pred=est.classes_[q.argmax(1)];assert np.array_equal(pred,est.predict(x));row['metrics'][split]={'accuracy':float((pred==y).mean()),'count':len(y),'max_probability_error':err}
   out.append(row)
 save(root/'baselines_corrected.json',out)
 print(root.name,[(r['task'],r['kind'],r['metrics']['test']['accuracy']) for r in out])
if __name__=='__main__':
 run(ROOT);run(ROOT/'strict')
