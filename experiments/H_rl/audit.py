"""Independent numerical policy replay, forward occupancy oracle, and fresh rollout audit."""
import collections, json, math, pathlib, sys, tempfile, shutil, importlib.util, platform
import numpy as np
import torch
from scipy.special import softmax
from rl import ROOT, Env, ENVS, H, N, A, GAMMA, sha, save

def reference_model(name):
 # Independently enumerate row/column coordinates and actual-direction events.
 goal=(0,4) if name=='shift' else (4,4); pit=(2,2); walls={(1,2),(2,3)} if name=='shift' else {(1,2),(3,2)}
 slip=.35 if name=='noisy' else .1;cost=0. if name=='sparse' else -.08 if name=='costly' else -.02
 end=walls|{goal,pit}; coords=[(i,j) for i in range(5) for j in range(5)]; ids={v:i for i,v in enumerate(coords)}
 dest=np.empty((25,4),int); rewards=np.empty((25,4)); terminal=np.empty((25,4),bool); success=np.empty((25,4),bool)
 for i,(r,c) in enumerate(coords):
  for a,t in enumerate(((r-1,c),(r,c+1),(r+1,c),(r,c-1))):
   if (r,c) in end: dest[i,a]=i; rewards[i,a]=0; terminal[i,a]=True; success[i,a]=False; continue
   if t not in ids or t in walls:t=(r,c)
   dest[i,a]=ids[t];terminal[i,a]=t in {goal,pit};success[i,a]=t==goal
   rewards[i,a]=1. if t==goal else (0. if name=='sparse' else -1.) if t==pit else cost
 p=np.eye(4)*(1-slip)+np.ones((4,4))*slip/4
 P=np.zeros((25,4,25));R=np.zeros((25,4));S=np.zeros((25,4));T=np.zeros((25,4))
 for i in range(25):
  for a in range(4):
   for b in range(4):
    z=p[a,b];R[i,a]+=z*rewards[i,b];S[i,a]+=z*success[i,b];T[i,a]+=z*terminal[i,b]
    if not terminal[i,b]:P[i,a,dest[i,b]]+=z
 assert np.max(abs(P.sum(-1)+T-1))<1e-14
 return dict(dest=dest,rewards=rewards,terminal=terminal,success=success,p=p,P=P,R=R,S=S,T=T,valid=[i for i,c in enumerate(coords) if c not in end])

def forward(ref,pi,starts):
 d=np.zeros(25);d[starts]=1/len(starts);ret=succ=terminated=0.
 assert pi.shape==(20,25,4) and np.all(pi>=0) and np.max(abs(pi.sum(-1)-1))<1e-6
 for t in range(20):
  a=d[:,None]*pi[t];ret+=.97**t*np.sum(a*ref['R']);succ+=np.sum(a*ref['S']);terminated+=np.sum(a*ref['T']);d=np.einsum('sa,saj->j',a,ref['P'])
 assert abs(terminated+d.sum()-1)<1e-6
 return {'return':float(ret),'success':float(succ),'terminated':float(terminated),'timeout':float(d.sum())}

def optimal(ref):
 # Independent Bellman recursion with full transition tensor.
 v=np.zeros(25);pi=np.empty((20,25,4));q=np.empty((20,25,4))
 for t in range(19,-1,-1):
  q[t]=ref['R']+.97*np.einsum('saj,j->sa',ref['P'],v);v=q[t].max(-1);pi[t]=np.eye(4)[q[t].argmax(-1)]
 return q,pi

def reconstruct(row,weights):
 kind=row['config']['kind'];is_tab='q' in weights
 if is_tab:
  q=weights['q'].numpy();assert q.shape==(20,25,4);return np.eye(4)[q.argmax(-1)],None,0
 s={k:v.numpy().astype(np.float64) for k,v in weights['state'].items()};x=np.concatenate([np.tile(np.eye(25),(20,1)),np.repeat(np.arange(20)/20,25)[:,None]],axis=-1)
 def lin(x,k):return x@s[k+'.weight'].T+s[k+'.bias']
 z=lin(np.tanh(lin(np.tanh(lin(x,'core.0')),'core.2')),'head')
 if kind=='dueling':
  h=np.tanh(lin(np.tanh(lin(x,'core.0')),'core.2'));z=z-z.mean(-1,keepdims=True)+lin(h,'value')
 from rl import Net,inp
 m=Net(kind);m.load_state_dict(weights['state']);m.eval()
 with torch.no_grad():y=m(inp(np.tile(np.arange(25),20),np.repeat(np.arange(20),25)))[0].numpy()
 err=float(np.max(abs(z-y)));assert err<2e-5 and np.array_equal(z.argmax(-1),y.argmax(-1)),(row['config'],err)
 z=z.reshape(20,25,4);return np.eye(4)[z.argmax(-1)],softmax(z,axis=-1) if kind in ('reinforce','ac','ppo') else None,err

def rollout(ref,pi,starts,seed,n=4096):
 # Direct independently coded stochastic rollout; evaluate fresh action/direction uniforms.
 rng=np.random.default_rng(seed);s=rng.choice(starts,n);alive=np.ones(n,bool);g=np.zeros(n);hit=np.zeros(n,bool)
 for t in range(20):
  i=np.flatnonzero(alive)
  if not len(i):break
  x=s[i];u=rng.random(len(i));a=np.minimum(3,(u[:,None]>=np.cumsum(pi[t,x],axis=-1)).sum(-1));u=rng.random(len(i));b=np.minimum(3,(u[:,None]>=np.cumsum(ref['p'][a],axis=-1)).sum(-1));g[i]+=.97**t*ref['rewards'][x,b];hit[i]|=ref['success'][x,b];alive[i]&=~ref['terminal'][x,b];s[i]=ref['dest'][x,b]
 return {'return':float(g.mean()),'success':float(hit.mean()),'timeout':float(alive.mean()),'n':n}

def run():
 refs={name:reference_model(name) for name in ENVS};env_audit={};records=[];max_error=0.;max_oracle=0.;rollouts=0;limit=math.sqrt(math.log(2*630/.001)/(2*4096));checks=0
 for name,r in refs.items():
  e=Env(name);assert np.array_equal(e.dest,r['dest']) and np.array_equal(e.r,r['rewards']) and np.array_equal(e.done,r['terminal']) and np.array_equal(e.p,r['p']);assert set(e.train).isdisjoint(e.val) and set(e.train).isdisjoint(e.test) and set(e.val).isdisjoint(e.test)
  q,pi=optimal(r);a,b,v,s=e.dp();err=float(np.max(abs(q-a)));assert err<1e-12;max_oracle=max(max_oracle,err);exact=forward(r,pi,e.test);assert abs(exact['return']-e.score(b,e.test)['return'])<1e-12
  # Exhaustive primitive movement plus seeded empirical action-slip test for every state/action.
  rng=np.random.default_rng(20261209);e.slip=0.;states=np.repeat(np.arange(25),4);actions=np.tile(np.arange(4),25);d,re,done=e.step(states,actions,rng);assert np.array_equal(d,r['dest'].ravel()) and np.array_equal(re,r['rewards'].ravel()) and np.array_equal(done,r['terminal'].ravel());e.slip=.35 if name=='noisy' else .1
  # Transition outcomes may merge due to walls; aggregate exact destination/reward/terminal events.
  mx=0.
  for i,a0 in zip(states,actions):
   d,re,done=e.step(np.full(8192,i),np.full(8192,a0),rng);expected=collections.defaultdict(float)
   for j in range(4):expected[(int(r['dest'][i,j]),float(r['rewards'][i,j]),bool(r['terminal'][i,j]))]+=r['p'][a0,j]
   obs=collections.Counter(zip(d,re,done));assert set(obs)<=set(expected)
   for k,v0 in expected.items():mx=max(mx,abs(obs[k]/8192-v0))
  assert mx<.04
  # Last-step target has no continuation for any state/action; verify terminal starting states have zero return.
  assert np.max(abs(q[-1]-r['R']))<1e-14;assert np.max(abs(q[:,list(set(range(25))-set(r['valid'])),:]))==0
  env_audit[name]={'primitive_cases':100,'stochastic_cases':100,'samples_per_case':8192,'max_frequency_error':mx,'bellman_error':err,'optimal':exact,'uniform':forward(r,np.full((20,25,4),.25),e.test),'train':e.train.tolist(),'val':e.val.tolist(),'test':e.test.tolist()}
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  row=json.loads(p.read_text());w=p.parent/'weights.pt';assert row['source_sha256']==sha(ROOT/'rl.py') and row['weights_sha256']==sha(w);weights=torch.load(w,weights_only=True);tensors=list(weights['state'].values()) if 'state' in weights else [weights['q']];assert all(torch.isfinite(t).all() for t in tensors);assert row['params']==(sum(t.numel() for t in tensors) if 'state' in weights else 0)
  h=row['history'];assert len(h)==row['config']['epochs'];assert row['best_epoch']==max(h,key=lambda a:a['val']['return'])['epoch'];assert h[-1]['steps']==row['steps'] and h[-1]['updates']==row['updates'];assert all(b['steps']>a['steps'] and b['updates']>a['updates'] and b['episodes']>a['episodes'] for a,b in zip(h,h[1:]));assert [x['epoch'] for x in h]==list(range(1,41))
  if row['config']['mode']=='transfer':assert row['transfer_sha256']==sha(ROOT/'runs'/f'H2_dqn_{row["config"]["seed"]}'/'weights.pt')
  pi,stoch,err=reconstruct(row,weights);max_error=max(max_error,err);train_env=Env(row['config']['env']);v=forward(refs[train_env.name],pi,train_env.val);assert abs(v['return']-h[row['best_epoch']-1]['val']['return'])<1e-10
  rr={'id':row['config']['id'],'max_neural_logit_error':err,'metrics':{}}
  for j,name in enumerate(ENVS):
   e=Env(name);ref=refs[name];metrics={};policies={'greedy':pi};
   if stoch is not None:policies['stochastic']=stoch
   for k,policy in policies.items():
    exact=forward(ref,policy,e.test);saved=row['metrics'][name][k];delta=max(abs(exact[z]-saved[z]) for z in ('return','success'));assert delta<2e-7,(row['config'],name,k,delta);checks+=1;max_oracle=max(max_oracle,delta)
    assert exact['return']<=env_audit[name]['optimal']['return']+1e-7
    mc=rollout(ref,policy,e.test,9981+len(records)*100+j*2+(k=='stochastic'));rollouts+=1;assert abs(mc['success']-exact['success'])<=limit and abs(mc['return']-exact['return'])<=4*limit and abs(mc['timeout']-exact['timeout'])<=limit,(row['config'],name,k,exact,mc)
    metrics[k]={'exact':exact,'record_error':delta,'monte_carlo':mc}
   for k in ('optimal','uniform'):
    delta=max(abs(row['metrics'][name][k][z]-env_audit[name][k][z]) for z in ('return','success'));assert delta<1e-10,(name,k,delta)
   rr['metrics'][name]=metrics
  records.append(rr)
 result={'environments':env_audit,'records':records,'checkpoints':len(records),'policy_checks':checks,'rollout_batches':rollouts,'rollout_episodes':rollouts*4096,'max_logit_error':max_error,'max_exact_error':max_oracle,'hoeffding_probability_tolerance':limit,'limitations':'separate NumPy/SciPy implementation and fresh RNG; same conceptual MDP and host, not independent institution. Selection by exact validation-start greedy return; starts disjoint but reachable states overlap.'};save(ROOT/'H5_audit.json',result);print({k:v for k,v in result.items() if k not in ('environments','records')})
if __name__=='__main__':run()
