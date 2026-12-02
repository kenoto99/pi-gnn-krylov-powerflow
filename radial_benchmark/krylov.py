import argparse,copy,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.optimize import minimize
from scipy.stats import wilcoxon
import legacy,quantum
from previous import dataset
from phase10 import basis
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def prepare(item):
 f,M,d,A,r=item
 scale=np.maximum(np.linalg.norm(A,axis=1),1e-12); B=A/scale[:,None]; v=r/scale;v/=np.linalg.norm(v);Q=[]
 for j in range(7):
  Q.append(v.copy());w=B@v
  for _ in range(2):
   for q in Q:w-=q*(q@w)
  if np.linalg.norm(w)<1e-12:break
  v=w/np.linalg.norm(w)
 V=np.column_stack(Q);U,s,_=np.linalg.svd(M@V,full_matrices=False);U=U[:,s>s[0]*1e-12];P=M-U@(U.T@M);e=d-U@(U.T@d)
 return f,M,d,A,r,V,P,e

def pack(items):
 return tuple(torch.stack(x) for x in zip(*(i[0] for i in items))),*[torch.tensor(np.stack([i[k] for i in items]),dtype=torch.float64) for k in (5,6,7)]
def objective(v,V,P,e,reg=0.):
 v=v.double();v=v/v.norm(dim=-1,keepdim=True).clamp_min(1e-15);w=(P@v.unsqueeze(-1)).squeeze(-1);alpha=(w*e).sum(-1)/w.square().sum(-1).clamp_min(1e-24);return (e-alpha.unsqueeze(-1)*w).square().sum(-1)+reg*(V.transpose(-1,-2)@v.unsqueeze(-1)).square().sum((-2,-1))
def loss(net,items,q,reg=0.):
 f,V,P,e=pack(items);v=net(*f);v=legacy.circuit(v) if q else v;return objective(v,V,P,e,reg).mean()
def refine(theta,V,P,e,budget):
 V,P,e=[torch.tensor(x,dtype=torch.float64) for x in (V,P,e)];best=[float('inf'),theta.copy()];calls=0
 class Stop(Exception):pass
 def fun(t):
  nonlocal calls
  if calls>=budget:raise Stop()
  calls+=1;p=torch.tensor(t,requires_grad=True);l=objective(legacy.circuit(p),V,P,e);l.backward();val=float(l.detach())
  if val<best[0]:best[:]=[val,t.copy()]
  return val,p.grad.numpy()
 try:minimize(fun,theta,jac=True,method='L-BFGS-B',options={'maxiter':budget,'maxfun':budget})
 except Stop:pass
 return legacy.circuit(torch.tensor(best[1])).numpy(),calls

def main():
 p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=60);p.add_argument('--val',type=int,default=20);p.add_argument('--tests',type=int,default=30);p.add_argument('--epochs',type=int,default=30);p.add_argument('--budget',type=int,default=20);a=p.parse_args();torch.manual_seed(1729);torch.set_num_threads(1);out=Path('results');out.mkdir(exist_ok=True)
 sets=[{n:[prepare(i) for i in dataset(n,k,seed+n)] for n in (33,69)} for k,seed in [(a.train,2700),(a.val,2800),(a.tests,2900)]];tr,va,te=sets
 old=legacy.GNN();old.load_state_dict(torch.load(out/'multi_gnn.pt',weights_only=True));models={'Quantum':copy.deepcopy(old),'Neural':copy.deepcopy(old)};hist=[]
 for name,net in models.items():
  q=name=='Quantum';opt=torch.optim.Adam(net.parameters(),lr=.0005);best=float('inf')
  for ep in range(a.epochs+1):
   if ep:
    for ids in torch.randperm(a.train).split(16):
     l=sum(loss(net,[tr[n][i] for i in ids],q,.001) for n in tr)/2;opt.zero_grad();l.backward();opt.step()
   with torch.no_grad():v=[float(loss(net,va[n],q)) for n in tr]
   hist.append(dict(model=name,epoch=ep,val33=v[0],val69=v[1],mean=np.mean(v)))
   if np.mean(v)<best:best=np.mean(v);torch.save(net.state_dict(),out/(name+'.pt'))
  net.load_state_dict(torch.load(out/(name+'.pt'),weights_only=True))
 pd.DataFrame(hist).to_csv(out/'training.csv',index=False);rows=[]
 for n,items in te.items():
  for i,(f,M,d,A,r,V,P,e) in enumerate(items):
   for name in ['Classical','Old_VQLS','Neural','Quantum','Quantum_refined']:
    t=time.perf_counter();extra=None;ne=0
    if name!='Classical':
     net=old if name=='Old_VQLS' else models['Neural' if name=='Neural' else 'Quantum']
     with torch.no_grad():theta=net(*f).numpy().astype(float)
     if name=='Old_VQLS':extra,ne=quantum.direction(A,r,theta,a.budget)
     elif name=='Quantum_refined':extra,ne=refine(theta,V,P,e,a.budget)
     elif name=='Quantum':extra=legacy.circuit(torch.tensor(theta)).numpy()
     else:extra=theta
    u,rank=basis(A,r,8-int(extra is not None),extra);res=np.linalg.norm(M@u-d);rows.append(dict(buses=n,scenario=i,method=name,residual=res,accepted=res<=.05,rank=rank,evaluations=ne,seconds=time.perf_counter()-t))
 df=pd.DataFrame(rows);df.to_csv(out/'matched.csv',index=False);agg=df.groupby(['buses','method']).agg(mean=('residual','mean'),acceptance=('accepted','mean'),seconds=('seconds','mean'),rank=('rank','mean'));agg.to_csv(out/'aggregate.csv');print(agg)
 stats=[]
 for n,g in df.groupby('buses'):
  w=g.pivot(index='scenario',columns='method',values='residual')
  for c in ['Classical','Old_VQLS','Neural','Quantum']:
   d=w[c]-w.Quantum_refined;stats.append(dict(buses=n,control=c,mean_difference=d.mean(),wins=int((d>0).sum()),p=wilcoxon(d).pvalue))
 st=pd.DataFrame(stats);idx=np.argsort(st.p);adj=np.empty(len(st));adj[idx]=np.minimum(1,np.maximum.accumulate(st.p.to_numpy()[idx]*np.arange(len(st),0,-1)));st['holm_p']=adj;st.to_csv(out/'statistics.csv',index=False);print(st)
 h=pd.DataFrame(hist)
 for name,g in h.groupby('model'):
  for n in (33,69):plt.plot(g.epoch,g['val'+str(n)],label=f'{name} {n}')
 plt.xlabel('Epoch');plt.ylabel('Validation subspace residual squared');plt.legend();plt.tight_layout();plt.savefig(out/'training.png',dpi=300);plt.close()
 for n,g in df.groupby('buses'):
  g.boxplot(column='residual',by='method',rot=20);plt.suptitle('');plt.title(f'{n}-bus');plt.ylabel('Full relative residual');plt.tight_layout();plt.savefig(out/f'residual_{n}.png',dpi=300);plt.close()
if __name__=='__main__':main()
