import argparse,copy,time
from pathlib import Path
import numpy as np,pandas as pd,torch
import base,legacy,quantum,feeder69
from phase10 import basis
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def dataset(n,count,seed):
 e,z,s=base.network(33) if n==33 else feeder69.network();Y=base.ybus(n,e,z);rng=np.random.default_rng(seed);out=[]
 for i in range(count):
  load=s*rng.uniform(.65,1.4);load[17 if n==33 else 60]-=rng.uniform(0,1.2);x=np.r_[np.zeros(n-1),np.ones(n-1)];b=-np.r_[load[1:].real,load[1:].imag]-base.pq(Y,x);J=base.jac(Y,x);q,A,r,c,W=legacy.block(J,b)
  # Full residual is affine in reduced correction; retain exact reconstruction.
  H=np.zeros((len(b),16));H[q]=np.eye(16);H[c]=-W[:,:-1];offset=np.zeros_like(b);offset[c]=W[:,-1];M=J@H/np.linalg.norm(b);d=(b-J@offset)/np.linalg.norm(b)
  out.append((legacy.features(Y,x,b,q,A,r),M,d,A,r))
 return out

def loss(model,items):
 f=tuple(torch.stack(v) for v in zip(*(i[0] for i in items)));M=torch.tensor(np.stack([i[1] for i in items]),dtype=torch.float32);d=torch.tensor(np.stack([i[2] for i in items]),dtype=torch.float32);v=legacy.circuit(model(*f));w=(M@v.unsqueeze(-1)).squeeze(-1);alpha=(w*d).sum(-1)/w.square().sum(-1).clamp_min(1e-20);return (w*alpha[:,None]-d).square().sum(-1).mean()

def main():
 p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=60);p.add_argument('--val',type=int,default=20);p.add_argument('--tests',type=int,default=30);p.add_argument('--epochs',type=int,default=30);p.add_argument('--budget',type=int,default=20);a=p.parse_args();torch.manual_seed(1414);torch.set_num_threads(1);out=Path('results');out.mkdir(exist_ok=True)
 tr={n:dataset(n,a.train,1400+n) for n in (33,69)};va={n:dataset(n,a.val,1500+n) for n in tr};te={n:dataset(n,a.tests,1600+n) for n in tr};old=legacy.GNN();old.load_state_dict(torch.load(out/'residual_gnn.pt',weights_only=True));model=copy.deepcopy(old);opt=torch.optim.Adam(model.parameters(),lr=.0005);best=float('inf');hist=[]
 for ep in range(a.epochs+1):
  if ep:
   for ids in torch.randperm(a.train).split(16):
    l=sum(loss(model,[tr[n][i] for i in ids]) for n in tr)/2;opt.zero_grad();l.backward();opt.step()
  with torch.no_grad():v=[float(loss(model,va[n])) for n in tr]
  hist.append(dict(epoch=ep,val33=v[0],val69=v[1],mean=np.mean(v)))
  if np.mean(v)<best:best=np.mean(v);torch.save(model.state_dict(),out/'multi_gnn.pt')
 model.load_state_dict(torch.load(out/'multi_gnn.pt',weights_only=True));pd.DataFrame(hist).to_csv(out/'training.csv',index=False);rows=[]
 for n,items in te.items():
  for i,(f,M,d,A,r) in enumerate(items):
   for name,net in [('Classical',None),('Old_GNN',old),('Multi_GNN',model)]:
    t=time.perf_counter();extra=None;ne=0
    if net is not None:
     with torch.no_grad():theta=net(*f).numpy().astype(float)
     extra,ne=quantum.direction(A,r,theta,a.budget)
    u,rank=basis(A,r,8-int(extra is not None),extra);res=np.linalg.norm(M@u-d);rows.append(dict(buses=n,scenario=i,method=name,residual=res,accepted=res<=.05,rank=rank,evaluations=ne,seconds=time.perf_counter()-t))
 df=pd.DataFrame(rows);df.to_csv(out/'matched.csv',index=False);agg=df.groupby(['buses','method']).agg(mean=('residual','mean'),acceptance=('accepted','mean'),seconds=('seconds','mean'));agg.to_csv(out/'aggregate.csv');print(agg);print('best epoch',min(hist,key=lambda x:x['mean']));print('initial',hist[0]);
 from scipy.stats import wilcoxon
 stats=[]
 for n,g in df.groupby('buses'):
  w=g.pivot(index='scenario',columns='method',values='residual')
  for c in ['Classical','Old_GNN']:
   d=w[c]-w.Multi_GNN;stats.append(dict(buses=n,control=c,mean_difference=d.mean(),wins=int((d>0).sum()),p=wilcoxon(d).pvalue))
 st=pd.DataFrame(stats);idx=np.argsort(st.p);adj=np.empty(len(st));adj[idx]=np.minimum(1,np.maximum.accumulate(st.p.to_numpy()[idx]*np.arange(len(st),0,-1)));st['holm_p']=adj;st.to_csv(out/'statistics.csv',index=False);print(st)
 h=pd.DataFrame(hist);plt.plot(h.epoch,h.val33,label='33 bus');plt.plot(h.epoch,h.val69,label='69 bus');plt.xlabel('Epoch');plt.ylabel('Full residual squared');plt.legend();plt.tight_layout();plt.savefig(out/'training.png',dpi=300)
if __name__=='__main__':main()
