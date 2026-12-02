import argparse,time
from pathlib import Path
import numpy as np,pandas as pd,torch
import base,legacy,feeder69,krylov,selection
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def profile(case):
 load=np.array([.65,.60,.57,.55,.56,.62,.73,.85,.92,.95,.96,.98,1,.98,.95,.96,1.02,1.12,1.2,1.18,1.10,.95,.82,.72]);pv=np.maximum(0,np.sin(np.pi*(np.arange(24)-6)/12))*(1.2 if case in ('S2','S3','S4') else 3 if case=='S5' else 0);load*=1.5 if case=='S6' else 1
 soc=1.;ev=1.5;rows=[]
 for h in range(24):
  p=0.;v=0.
  if case in ('S3','S4'):
   if 10<=h<=14:p=-min(.3,(1.8-soc)/.95)
   if 17<=h<=21:p=min(.3,(soc-.2)*.95)
   soc+=(-p*.95 if p<0 else -p/.95)
  if case=='S4' and 18<=h<=21:v=min(.2,(ev-.5)*.95);ev-=v/.95
  rows.append((h,load[h],pv[h],p,v,soc/2,ev/2))
 return rows

def solve(Y,s,method,models,budget,gate):
 n=len(s);x=np.r_[np.zeros(n-1),np.ones(n-1)];target=-np.r_[s[1:].real,s[1:].imag];logs=[];start=time.perf_counter()
 for k in range(30):
  b=target-base.pq(Y,x);err=max(abs(b))
  if err<1e-8:break
  J=base.jac(Y,x);dim=0;qe=ce=fb=0;chosen='NR';res=0.
  if method=='NR':dx=np.linalg.solve(J,b)
  else:
   q,A,r,c,W=legacy.block(J,b);H=np.zeros((len(b),16));H[q]=np.eye(16);H[c]=-W[:,:-1];off=np.zeros_like(b);off[c]=W[:,-1];M=J@H/np.linalg.norm(b);d=(b-J@off)/np.linalg.norm(b);extra=None;chosen='Classical'
   if method in ('Adaptive','Neural_only'):
    V=selection.space(A,r,7);P,e=selection.project(M,d,V);f=legacy.features(Y,x,b,q,A,r)
    with torch.no_grad():z=models['Neural'](*f).numpy().astype(float)
    extra,ce=selection.classical(z,P,e,budget);rc=selection.residual(M,d,V,extra)
    if method=='Adaptive' and rc>gate:
     with torch.no_grad():theta=models['Quantum'](*f).numpy().astype(float)
     zq,qe=krylov.refine(theta,V,P,e,budget);rq=selection.residual(M,d,V,zq)
     if rq+.01<rc:extra=zq;chosen='Quantum'
   for dim in range(8,17):
    V=selection.space(A,r,dim-int(extra is not None));Z=V if extra is None else np.column_stack([V,extra/max(np.linalg.norm(extra),1e-30)]);U,sv,_=np.linalg.svd(Z,full_matrices=False);U=U[:,sv>sv[0]*1e-12];u=U@np.linalg.lstsq(M@U,d,rcond=None)[0];dx=H@u+off;res=np.linalg.norm(J@dx-b)/np.linalg.norm(b)
    if res<=.05:break
   if res>.05:dx=np.linalg.solve(J,b);fb=1
  step=1.
  while step>1/128 and max(abs(target-base.pq(Y,x+step*dx)))>=err:step/=2
  logs.append(dict(iteration=k+1,mismatch=err,dimension=dim,linear_residual=res,quantum_evals=qe,classical_evals=ce,fallback=fb,selected=chosen,step=step))
  if step<=1/128:break
  x+=step*dx
 return base.state(x),logs,time.perf_counter()-start

def main():
 p=argparse.ArgumentParser();p.add_argument('--bus',type=int,choices=[33,69],nargs='+',default=[33,69]);p.add_argument('--cases',nargs='+',default=['S1','S2','S3','S4','S5','S6']);p.add_argument('--budget',type=int,default=20);p.add_argument('--gate',type=float,default=.5);p.add_argument('--out',default='results');a=p.parse_args();torch.set_num_threads(1);out=Path(a.out);out.mkdir(exist_ok=True);models={}
 for name in ['Neural','Quantum']:
  model=legacy.GNN();model.load_state_dict(torch.load(Path(__file__).parent/'models'/f'{name}.pt',weights_only=True));model.eval();models[name]=model
 rows=[];logs=[];volt=[]
 for n in a.bus:
  edges,z,s0=base.network(33) if n==33 else feeder69.network();Y=base.ybus(n,edges,z);bus=17 if n==33 else 60
  for case in a.cases:
   for h,lf,pv,bat,ev,soc,esoc in profile(case):
    s=s0*lf;s[bus]-=pv+bat+ev
    for method in ['NR','Neural_only']:
     v,l,t=solve(Y,s,method,models,a.budget,a.gate)
     if method=='NR':ref=v.copy()
     loss=sum(abs((v[i]-v[j])/zz)**2*zz for (i,j),zz in zip(edges,z))*1000;err=max(abs((v*np.conj(Y@v)+s)[1:]));key=dict(buses=n,scenario=case,hour=h,method=method)
     rows.append(dict(**key,load_factor=lf,pv_mw=pv,bess_mw=bat,v2g_mw=ev,soc=soc,ev_soc=esoc,min_v=min(abs(v)),max_v=max(abs(v)),loss_kw=loss.real,loss_kvar=loss.imag,mismatch=err,converged=err<1e-6,voltage_mae=np.mean(abs(abs(v)-abs(ref))),seconds=t,iterations=len(l),quantum_calls=sum(x['quantum_evals']>0 for x in l),fallbacks=sum(x['fallback'] for x in l),mean_dimension=np.mean([x['dimension'] for x in l]) if l else 0));logs.extend(dict(**key,**x) for x in l);volt.extend(dict(**key,bus=i+1,voltage=vv) for i,vv in enumerate(abs(v)))
   pd.DataFrame(rows).to_csv(out/'hourly.csv',index=False);pd.DataFrame(logs).to_csv(out/'iterations.csv',index=False);pd.DataFrame(volt).to_csv(out/'voltage.csv',index=False);print(n,case,flush=True)
 df=pd.DataFrame(rows);agg=df.groupby(['buses','method']).agg(hours=('hour','count'),converged=('converged','sum'),max_mismatch=('mismatch','max'),max_mae=('voltage_mae','max'),seconds=('seconds','mean'),iterations=('iterations','sum'),quantum_calls=('quantum_calls','sum'),fallbacks=('fallbacks','sum'),dimension=('mean_dimension','mean'));agg.to_csv(out/'aggregate.csv');print(agg.to_string())
 for n,g in df[(df.scenario=='S4')].groupby('buses'):
  for method,k in g.groupby('method'):plt.plot(k.hour,k.min_v,label=method)
  plt.axhline(.95,ls='--');plt.xlabel('Hour');plt.ylabel('Minimum voltage (pu)');plt.legend();plt.tight_layout();plt.savefig(out/f'voltage_{n}.png',dpi=300);plt.close()
  k=g[g.method=='NR'];plt.plot(k.hour,k.pv_mw,label='PV');plt.plot(k.hour,k.bess_mw,label='BESS');plt.plot(k.hour,k.v2g_mw,label='V2G');plt.xlabel('Hour');plt.ylabel('MW');plt.legend();plt.tight_layout();plt.savefig(out/f'dispatch_{n}.png',dpi=300);plt.close()
if __name__=='__main__':main()
