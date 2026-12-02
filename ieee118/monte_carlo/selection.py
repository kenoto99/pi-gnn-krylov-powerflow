import argparse,time
import numpy as np,pandas as pd,torch
from scipy.optimize import minimize
from pathlib import Path
import legacy,krylov
from previous import dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def space(A,r,m):
 s=np.maximum(np.linalg.norm(A,axis=1),1e-12); B=A/s[:,None];v=r/s;v/=np.linalg.norm(v);Q=[]
 for j in range(m):
  Q.append(v.copy());w=B@v
  for _ in range(2):
   for q in Q:w-=q*(q@w)
  if np.linalg.norm(w)<1e-12:break
  v=w/np.linalg.norm(w)
 return np.column_stack(Q)
def residual(M,d,V,z=None):
 Z=V if z is None else np.column_stack([V,z/max(np.linalg.norm(z),1e-30)])
 U,s,_=np.linalg.svd(Z,full_matrices=False);U=U[:,s>s[0]*1e-12];u=U@np.linalg.lstsq(M@U,d,rcond=None)[0];return np.linalg.norm(M@u-d)
def project(M,d,V):
 U,s,_=np.linalg.svd(M@V,full_matrices=False);U=U[:,s>s[0]*1e-12];return M-U@(U.T@M),d-U@(U.T@d)
def classical(z,P,e,budget):
 best=[np.inf,z.copy()];calls=0
 class Stop(Exception):pass
 def fun(v):
  nonlocal calls
  if calls>=budget:raise Stop()
  calls+=1;w=P@v;alpha=(w@e)/max(w@w,1e-24);err=alpha*w-e;l=err@err
  if l<best[0]:best[:]=[l,v.copy()]
  return l,2*alpha*(P.T@err)
 try:minimize(fun,z,jac=True,method='L-BFGS-B',options={'maxiter':budget,'maxfun':budget})
 except Stop:pass
 return best[1],calls

def main():
 p=argparse.ArgumentParser();p.add_argument('--tests',type=int,default=10);p.add_argument('--budget',type=int,default=20);p.add_argument('--seed',type=int,default=4300);p.add_argument('--gate',type=float,default=.05);a=p.parse_args();assert a.tests>0 and a.budget>0;torch.set_num_threads(1);out=Path('results');models={}
 for name in ['Neural','Quantum']:
  net=legacy.GNN();net.load_state_dict(torch.load(out/(name+'.pt'),weights_only=True));net.eval();models[name]=net
 rows=[]
 for n in (33,69):
  for i,(f,M,d,A,r) in enumerate(dataset(n,a.tests,a.seed+n)):
   def record(name,res,t,dim,ce=0,qe=0,selected=''):
    rows.append(dict(buses=n,scenario=i,method=name,residual=res,accepted=res<=.05,dimension=dim,seconds=t,classical_evals=ce,quantum_evals=qe,selected=selected))
   t=time.perf_counter();V=space(A,r,7);P,e=project(M,d,V);prep=time.perf_counter()-t
   t=time.perf_counter();rc=residual(M,d,space(A,r,8));record('Classical',rc,time.perf_counter()-t,8)
   t=time.perf_counter()
   with torch.no_grad():z=models['Neural'](*f).numpy().astype(float)
   rn=residual(M,d,V,z);nt=time.perf_counter()-t;record('Neural',rn,nt+prep,8)
   t=time.perf_counter();zc,ce=classical(z,P,e,a.budget);ro=residual(M,d,V,zc);ct=time.perf_counter()-t;record('Classical_optimized',ro,nt+ct+prep,8,ce)
   t=time.perf_counter()
   with torch.no_grad():theta=models['Quantum'](*f).numpy().astype(float)
   zq,qe=krylov.refine(theta,V,P,e,a.budget);rq=residual(M,d,V,zq);qt=time.perf_counter()-t;record('Quantum_refined',rq,qt+prep,8,0,qe)
   # Gate uses observed classical residual only; quantum is evaluated conditionally.
   call=ro>a.gate; useq=call and rq+.01<ro;ra=rq if useq else ro;za=zq if useq else zc;at=prep+nt+ct+(qt if call else 0);record('Adaptive',ra,at,8,ce,qe if call else 0,'Quantum' if useq else 'Classical')
   t=time.perf_counter();re=ra;dim=8
   for m in range(9,17):
    if re<=.05:break
    re=residual(M,d,space(A,r,m-1),za);dim=m
   record('Adaptive_expansion',re,at+time.perf_counter()-t,dim,ce,qe if call else 0,'Quantum' if useq else 'Classical')
   t=time.perf_counter()
   for m in range(8,17):
    re=residual(M,d,space(A,r,m))
    if re<=.05:break
   record('Classical_expansion',re,time.perf_counter()-t,m)
 df=pd.DataFrame(rows);df.to_csv(out/'matched.csv',index=False);agg=df.groupby(['buses','method']).agg(residual=('residual','mean'),acceptance=('accepted','mean'),dimension=('dimension','mean'),seconds=('seconds','mean'),quantum_calls=('quantum_evals',lambda x:(x>0).mean()),classical_evals=('classical_evals','mean'),quantum_evals=('quantum_evals','mean'));agg.to_csv(out/'aggregate.csv');print(agg.to_string())
 for n,g in df.groupby('buses'):
  g.boxplot(column='residual',by='method',rot=30);plt.yscale('log');plt.suptitle('');plt.title(f'{n}-bus');plt.ylabel('Full relative residual');plt.tight_layout();plt.savefig(out/f'residual_{n}.png',dpi=300);plt.close()
if __name__=='__main__':main()
