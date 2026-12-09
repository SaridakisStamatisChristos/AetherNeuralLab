"""Selected full seed replay, separately stored; no additional independent-seed claims."""
import importlib.util,json,shutil,pathlib,torch
from rl import ROOT,save,sha

def run():
 dst=ROOT/'reproduction';dst.mkdir(exist_ok=True);shutil.copyfile(ROOT/'rl.py',dst/'rl.py');spec=importlib.util.spec_from_file_location('reproduction_rl',dst/'rl.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);out=[]
 for rid in ('H1_q_17','H2_dqn_17','H3_ppo_17','H4_transfer_17'):
  old=ROOT/'runs'/rid;r=json.loads((old/'result.json').read_text());q=m.train(r['config']);new=dst/'runs'/rid
  a=torch.load(old/'weights.pt',weights_only=True);b=torch.load(new/'weights.pt',weights_only=True);a=a['state'] if 'state' in a else a;b=b['state'] if 'state' in b else b
  assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a);assert r['history']==q['history'] and r['metrics']==q['metrics'] and r['best_epoch']==q['best_epoch'];out.append({'id':rid,'tensor_exact':True,'history_exact':True,'metrics_exact':True,'weight_bytes_exact':sha(old/'weights.pt')==sha(new/'weights.pt'),'steps':q['steps'],'epochs':len(q['history']),'weights_sha256':sha(new/'weights.pt')})
 save(ROOT/'H5_reproduction.json',out);print(out)
if __name__=='__main__':run()
