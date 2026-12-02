import numpy as np,pandas as pd,time,torch
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import gmres,spilu,spsolve,LinearOperator
import gated,contingency as ct,run as c

def main():
 torch.set_num_threads(1);ct.original=c.Y.toarray();rows=[];systems=[];original=gated.spsolve
 def capture(J,r):
  systems.append((J.copy(),r.copy()));return original(J,r)
 gated.spsolve=capture
 for branch in pd.read_csv('ranked.csv').query('severity>0').branch:
  c.Y,_=ct.outage(branch-1);systems.clear();v,info=gated.solve(1.,'Sparse',.05,None,0)
  assert info['converged']
  for k,(J,r) in enumerate(systems):
   A=J.toarray();R=1/np.maximum(np.linalg.norm(A,axis=1),1e-15);C=1/np.maximum(np.linalg.norm(A,axis=0),1e-15);T=1/np.maximum(np.linalg.norm(R[:,None]*A,axis=0),1e-15);ref=original(J,r)
   for name,dr,dc in [('Raw',np.ones(len(r)),np.ones(len(r))),('Row',R,np.ones(len(r))),('Column',np.ones(len(r)),C),('Two-sided',R,T),('ILU',np.ones(len(r)),np.ones(len(r)))]:
    B=dr[:,None]*A*dc;cond=np.linalg.cond(B);count=[];t=time.perf_counter();S=csc_matrix(B);M=None
    if name=='ILU':
     ilu=spilu(S,drop_tol=1e-4,fill_factor=10);M=LinearOperator(S.shape,matvec=ilu.solve)
    z,flag=gmres(S,dr*r,M=M,rtol=1e-8,atol=0,restart=60,maxiter=3,callback=lambda x:count.append(x),callback_type='pr_norm');elapsed=time.perf_counter()-t;x=dc*z
    rows.append(dict(branch=branch,iteration=k,method=name,condition=cond,iterations=len(count),flag=flag,residual=np.linalg.norm(J@x-r)/np.linalg.norm(r),error=np.linalg.norm(x-ref)/np.linalg.norm(ref),ms=elapsed*1000))
 df=pd.DataFrame(rows);df.to_csv('conditioning.csv',index=False);a=df.groupby('method').agg(n=('flag','size'),ok=('flag',lambda x:(x==0).sum()),condition=('condition','median'),iterations=('iterations','median'),residual=('residual','max'),ms=('ms','median'));a.to_csv('conditioning_summary.csv');print(a)
if __name__=='__main__':main()
