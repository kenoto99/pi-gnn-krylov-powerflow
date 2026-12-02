import numpy as np,pandas as pd,torch
import gated,contingency as ct,run as c,experiment,legacy
if __name__=='__main__':
 torch.set_num_threads(1);net=experiment.Typed(legacy.GNN());net.load_state_dict(torch.load('typed.pt',weights_only=True));net.eval();ct.original=c.Y.toarray();rows=[]
 for branch in pd.read_csv('ranked.csv').query('severity>0').branch:
  c.Y,_=ct.outage(branch-1);g=abs(c.Y.toarray());np.fill_diagonal(g,0);experiment.g=g/g.sum(1,keepdims=True);ref,_=gated.solve(1.,'SparsePlain',0,net,0)
  for rep in range(3):
   for method in np.random.default_rng(rep+int(branch)).permutation(['SparsePlain','Integrated','Ablation','BudgetHybrid','BudgetControl']):
    v,d=gated.solve(1.,method,0,net,rep);rows.append(dict(branch=branch,repeat=rep,method=method,mae=np.mean(abs(abs(v)-abs(ref))),**d))
  pd.DataFrame(rows).to_csv('integrated.csv',index=False)
 df=pd.DataFrame(rows);a=df.groupby('method').agg(n=('converged','size'),ok=('converged','sum'),ms=('seconds',lambda x:x.median()*1000),iterations=('iterations','sum'),calls=('calls','sum'),used=('used','sum'),fallback=('fallbacks','sum'),mae=('mae','max'));a.to_csv('integrated_summary.csv');print(a.to_string())
