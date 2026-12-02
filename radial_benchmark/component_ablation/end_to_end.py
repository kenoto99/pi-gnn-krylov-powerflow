import numpy as np,pandas as pd,torch
import gated,contingency as ct,run as c
if __name__=='__main__':
 torch.set_num_threads(1);ct.original=c.Y.toarray();rows=[]
 for branch in pd.read_csv('ranked.csv').query('severity>0').branch:
  c.Y,_=ct.outage(branch-1);ref,_=gated.solve(1.,'SparsePlain',.001,None,0)
  for rep in range(3):
   for method in np.random.default_rng(rep+int(branch)).permutation(['SparsePlain','ILU']):
    v,d=gated.solve(1.,method,.001,None,rep);rows.append(dict(branch=branch,repeat=rep,method=method,mae=np.mean(abs(abs(v)-abs(ref))),**d))
 df=pd.DataFrame(rows);df.to_csv('end_to_end.csv',index=False);print(df.groupby('method').agg(n=('converged','size'),ok=('converged','sum'),ms=('seconds',lambda x:x.median()*1000),iterations=('iterations','sum'),fallback=('fallbacks','sum'),mae=('mae','max')))
