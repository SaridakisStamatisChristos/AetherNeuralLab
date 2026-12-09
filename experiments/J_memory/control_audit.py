"""Read-only qualification of post-audit task-conditioned control checkpoints."""
import json,pathlib,torch
from memorylab import ROOT,sha,save

def run():
 n=0;mx=0;rows=[]
 for p in sorted((ROOT/'control_runs').glob('*/result.json')):
  r=json.loads(p.read_text());w=torch.load(p.parent/'weights.pt',weights_only=True);assert r['weights_sha256']==sha(p.parent/'weights.pt');assert r['source_sha256']==sha(ROOT/'controls.py');assert all(sha(ROOT/('continual_'+s+'.npz'))==v for s,v in r['data_hashes'].items());h=r['history'];assert len(h)==40;assert r['best_epochs']['a']==min(h[:20],key=lambda v:v['val']['a']['nll'])['epoch'];assert r['best_epochs']['b']==min(h[20:],key=lambda v:v['val']['a']['nll']+v['val']['b']['nll'])['epoch'];assert all(torch.isfinite(t).all() for s in ('a','b') for t in w[s].values());assert all(sum(t.numel() for t in w[s].values())==r['params'] for s in ('a','b'));assert len(set(r['buffer_indices']))==64 and all(0<=i<512 for i in r['buffer_indices']);n+=1;mx=max(mx,r['max_nll_error']);rows.append({'id':p.parent.name,'weights_sha256':r['weights_sha256'],'verified':True})
 assert n==6;save(ROOT/'control_integrity.json',{'control_checkpoints':n,'max_nll_error':mx,'checks':['source/data/weight hashes','finite tensors','parameter counts','phase validation winners','train-only replay buffer indices'],'records':rows});print('Control audit',n,mx)
if __name__=='__main__':run()
