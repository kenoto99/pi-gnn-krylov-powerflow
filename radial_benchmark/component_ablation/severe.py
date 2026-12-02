import numpy as np,pandas as pd,torch
import contingency as ct,run as c,gated,experiment,legacy
from scipy.stats import spearmanr
if __name__=='__main__':
 torch.set_num_threads(1);net=experiment.Typed(legacy.GNN());net.load_state_dict(torch.load('typed.pt',weights_only=True));net.eval();ct.original=c.Y.toarray();rows=[]
 ranked=pd.read_csv('ranked.csv');ranked=ranked[ranked.severity>0]
 for row in ranked.itertuples():
  c.Y,_=ct.outage(row.branch-1);g=abs(c.Y.toarray());np.fill_diagonal(g,0);experiment.g=g/g.sum(1,keepdims=True)
  v0,d0=gated.solve(1.,'Sparse',.05,net,0)
  for method,gate in [('Sparse',.05),('Classical',.001),('Gated',.001),('Classical',0),('Gated',0)]:
   v,d=(v0,d0) if method=='Sparse' else gated.solve(1.,method,gate,net,0)
   rows.append(dict(branch=row.branch,severity=row.severity,method=method,gate=gate,mae=np.mean(abs(abs(v)-abs(v0))),min_v=min(abs(v)),**d))
  pd.DataFrame(rows).to_csv('severe.csv',index=False)
 df=pd.DataFrame(rows);a=df.groupby(['method','gate']).agg(n=('converged','size'),ok=('converged','sum'),ms=('seconds',lambda x:1000*x.median()),calls=('calls','sum'),used=('used','sum'),iterations=('iterations','sum'),fallbacks=('fallbacks','sum'),mae=('mae','max'));a.to_csv('summary.csv');print(a);s=df[df.method=='Sparse'];print(s[['branch','severity','max_condition','min_sigma']]);print(spearmanr(s.severity,s.max_condition))
