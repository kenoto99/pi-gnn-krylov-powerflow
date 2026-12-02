import strong_baselines as sb
import numpy as np,pandas as pd,time,torch
from pathlib import Path
from scipy.sparse import csc_matrix,diags,hstack,vstack
from scipy.sparse.linalg import spsolve

def jac_sparse(Y,x):
 v=sb.base.state(x); I=Y@v; D=diags(v); N=diags(v/abs(v)); S=csc_matrix(Y)
 a=1j*D@(diags(I)-S@D).conjugate(); b=D@(S@N).conjugate()+diags(I.conj())@N
 a=a[1:,1:];b=b[1:,1:]
 return vstack([hstack([a.real,b.real]),hstack([a.imag,b.imag])],format='csc')

def solve(Y,s,warm=None):
 x=np.r_[np.zeros(len(s)-1),np.ones(len(s)-1)] if warm is None else warm.copy(); target=-np.r_[s[1:].real,s[1:].imag]; start=time.perf_counter(); k=0
 for _ in range(30):
  r=target-sb.base.pq(Y,x);err=max(abs(r))
  if err<1e-8:break
  dx=spsolve(jac_sparse(Y,x),r);step=1.
  while step>1/128 and max(abs(target-sb.base.pq(Y,x+step*dx)))>=err:step/=2
  if step<=1/128:break
  x+=step*dx;k+=1
 return sb.base.state(x),k,time.perf_counter()-start

def main():
 torch.set_num_threads(1);rows=[]; checks=[]
 for n in [33,69]:
  edges,z,s0=sb.base.network(33) if n==33 else sb.feeder69.network();Y=sb.base.ybus(n,edges,z);bus=17 if n==33 else 60
  rng=np.random.default_rng(n)
  for i in range(5):
   x=np.r_[rng.uniform(-.1,.1,n-1),rng.uniform(.85,1.1,n-1)];j=sb.base.jac(Y,x);a=jac_sparse(Y,x).toarray();checks.append(dict(buses=n,trial=i,relative_error=np.linalg.norm(a-j)/np.linalg.norm(j)))
  for case in ['S1','S2','S3','S4','S5','S6']:
   prev=None
   for h,lf,pv,bat,ev,*_ in sb.profile(case):
    s=s0*lf;s[bus]-=pv+bat+ev
    ref,l,t=sb.solve(Y,s,'NR',{},10,.7)
    for method in ['FD_NR','Analytic_sparse','Warm_analytic_sparse']:
     if method=='FD_NR':v,k,sec=ref,len(l),t
     else:v,k,sec=solve(Y,s,prev if method.startswith('Warm') else None)
     err=max(abs((v*np.conj(Y@v)+s)[1:]));
     if method.startswith('Warm'):prev=np.r_[np.angle(v[1:]),abs(v[1:])] if err<1e-6 else None
     rows.append(dict(buses=n,scenario=case,hour=h,method=method,iterations=k,seconds=sec,mismatch=err,converged=err<1e-6,voltage_mae=np.mean(abs(abs(v)-abs(ref)))))
 out=Path('../data');df=pd.DataFrame(rows);df.to_csv(out/'analytic_hourly.csv',index=False);pd.DataFrame(checks).to_csv(out/'jacobian_check.csv',index=False);agg=df.groupby(['buses','method']).agg(hours=('hour','count'),converged=('converged','sum'),iterations=('iterations','sum'),seconds=('seconds','mean'),max_mae=('voltage_mae','max'),max_mismatch=('mismatch','max'));agg.to_csv(out/'analytic_aggregate.csv');print(agg.to_string());print('max jac error',max(x['relative_error'] for x in checks))
if __name__=='__main__':main()
