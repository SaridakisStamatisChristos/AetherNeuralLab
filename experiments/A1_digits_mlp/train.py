import json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

OUT=Path(__file__).parent
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
X,y=load_digits(return_X_y=True)
X=(X/16).astype(np.float32)
idx=np.arange(len(y))
tr,te=train_test_split(idx,test_size=.20,stratify=y,random_state=SEED)
tr,va=train_test_split(tr,test_size=.20,stratify=y[tr],random_state=SEED)
x=torch.tensor(X); t=torch.tensor(y,dtype=torch.long)
model=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
opt=torch.optim.Adam(model.parameters(),lr=.001)
lossfn=nn.CrossEntropyLoss()
gen=torch.Generator().manual_seed(SEED)
loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x[tr],t[tr]),batch_size=64,shuffle=True,generator=gen)
def evaluate(indices):
    model.eval()
    with torch.no_grad():
        logits=model(x[indices]); return lossfn(logits,t[indices]).item(), (logits.argmax(1)==t[indices]).float().mean().item(), logits.argmax(1).numpy()
history=[]; best_loss=float('inf'); best=None; best_epoch=0
for epoch in range(1,51):
    model.train()
    for xb,yb in loader:
        opt.zero_grad(); loss=lossfn(model(xb),yb); loss.backward(); opt.step()
    tl,ta,_=evaluate(tr); vl,vaa,_=evaluate(va)
    history.append(dict(epoch=epoch,train_loss=tl,train_accuracy=ta,val_loss=vl,val_accuracy=vaa))
    if vl<best_loss:
        best_loss=vl; best={k:v.detach().clone() for k,v in model.state_dict().items()}; best_epoch=epoch
model.load_state_dict(best)
test_loss,test_accuracy,pred=evaluate(te)
val_loss,val_acc,_=evaluate(va)
errors=[dict(index=int(i),actual=int(y[i]),predicted=int(p)) for i,p in zip(te,pred) if y[i]!=p]
report=dict(seed=SEED,train=len(tr),validation=len(va),test=len(te),parameters=sum(p.numel() for p in model.parameters()),best_epoch=best_epoch,val_accuracy=val_acc,test_accuracy=test_accuracy,test_loss=test_loss,correct=int((pred==y[te]).sum()),confusion_matrix=confusion_matrix(y[te],pred,labels=list(range(10))).tolist(),errors=errors,history=history,torch_version=torch.__version__,cuda_available=torch.cuda.is_available())
torch.save(model.state_dict(),OUT/'weights.pt')
(OUT/'results.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('history','confusion_matrix')},indent=2))
print('history checkpoints', [history[i-1] for i in [1,5,10,20,30,40,50]])
