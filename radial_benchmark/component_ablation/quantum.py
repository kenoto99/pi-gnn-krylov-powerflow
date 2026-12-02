import argparse,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import base,legacy

def direction(A,r,theta,budget,return_theta=False):
    B=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12); d=r/np.maximum(np.linalg.norm(A,axis=1),1e-12); d=d/max(np.linalg.norm(d),1e-30)
    B=torch.tensor(B,dtype=torch.float64);d=torch.tensor(d,dtype=torch.float64)
    best=[np.inf,None]; calls=0
    def fun(t):
        nonlocal calls
        calls+=1; p=torch.tensor(t,dtype=torch.float64,requires_grad=True);v=legacy.circuit(p);w=B@v;loss=1-(w@d)**2/(w@w).clamp_min(1e-30);loss.backward()
        if float(loss.detach())<best[0]:best[:]=[float(loss.detach()),t.copy()]
        return float(loss.detach()),p.grad.numpy()
    # Hard cap on joint objective/gradient calls, including line search.
    class Stop(Exception):pass
    def capped(t):
        if calls>=budget:raise Stop()
        return fun(t)
    try:minimize(capped,theta,jac=True,method='L-BFGS-B',options={'maxfun':budget,'maxiter':budget,'ftol':1e-13,'gtol':1e-10})
    except Stop:pass
    return (best[1] if return_theta else base.circuit(best[1],4)),calls

def run(Y,s,model,mode,seed,budget,rounds):
    m=len(s)-1;x=np.r_[np.zeros(m),np.ones(m)];target=-np.r_[s[1:].real,s[1:].imag];rng=np.random.default_rng(seed);logs=[];trace=[];start=time.perf_counter()
    for k in range(30):
        b=target-base.pq(Y,x);err=max(abs(b))
        if err<1e-8:break
        J=base.jac(Y,x);q,A,r,c,W=legacy.block(J,b);u=np.zeros(16);ne=0
        def reconstruct(u):
            dx=np.zeros_like(b);dx[q]=u;dx[c]=W[:,-1]-W[:,:-1]@u;return dx
        count=rounds if mode!='Single' else 1
        prev=1.;res=1.
        for j in range(count):
            residual=r-A@u
            if np.linalg.norm(residual)<1e-15:break
            with torch.no_grad():theta=model(*legacy.features(Y,x,b,q,A,residual)).numpy().astype(float)
            if j and mode=='QRC':theta=rng.uniform(-np.pi,np.pi,16)
            allocation=min(budget-ne, max(1,int(budget*(.65 if j==0 else (.35 if res/max(prev,1e-30)>.8 else .2))))) if mode=='Adaptive' else budget//count
            if allocation<=0:break
            prev=res
            v,n=direction(A,residual,theta,allocation);ne+=n;w=A@v;u+=v*(w@residual/max(w@w,1e-30));res=np.linalg.norm(J@reconstruct(u)-b)/np.linalg.norm(b)
            trace.append(dict(iteration=k+1,round=j+1,residual=res,evaluations=ne))
            if res<=.05:break
        dx=reconstruct(u);res=np.linalg.norm(J@dx-b)/np.linalg.norm(b);fallback=res>.05
        if fallback:dx=np.linalg.solve(J,b)
        step=1.
        while step>1/128 and max(abs(target-base.pq(Y,x+step*dx)))>=err:step/=2
        logs.append(dict(iteration=k+1,residual=res,fallback=int(fallback),evaluations=ne))
        if step<=1/128:break
        x+=step*dx
    return base.state(x),logs,trace,time.perf_counter()-start

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='results/gnn.pt');p.add_argument('--tests',type=int,default=3);p.add_argument('--budget',type=int,default=240);p.add_argument('--rounds',type=int,default=6);a=p.parse_args();assert a.budget>=a.rounds>=1
    out=Path('benchmark_'+str(a.budget)+('_retrained' if 'residual_gnn' in a.checkpoint else ''));out.mkdir(exist_ok=True);e,z,s=base.network(33);Y=base.ybus(33,e,z);model=legacy.GNN();model.load_state_dict(torch.load(Path(a.checkpoint),map_location='cpu',weights_only=True));model.eval();rng=np.random.default_rng(9);rows=[];logs=[];traces=[]
    for i in range(a.tests):
        load=s*rng.uniform(.65,1.4);load[17]-=rng.uniform(0,1.2);ref,_,_=base.solve(Y,load,'NR')
        for mode in ['Single','QRC','Adaptive']:
            v,l,tr,t=run(Y,load,model,mode,i,a.budget,a.rounds);rows.append(dict(test=i,method=mode,seconds=t,iterations=len(l),fallbacks=sum(r['fallback'] for r in l),evaluations=sum(r['evaluations'] for r in l),mismatch=max(abs((v*np.conj(Y@v)+load)[1:])),voltage_mae=np.mean(abs(abs(v)-abs(ref)))));logs.extend(dict(test=i,method=mode,**r) for r in l);traces.extend(dict(test=i,method=mode,**r) for r in tr)
    df=pd.DataFrame(rows);ll=pd.DataFrame(logs);tt=pd.DataFrame(traces);df.to_csv(out/'summary.csv',index=False);ll.to_csv(out/'iterations.csv',index=False);tt.to_csv(out/'corrections.csv',index=False);print(df.groupby('method').mean().to_string());print(ll.groupby('method').mean().to_string());
    for (i,k),g in tt[tt.method=='Adaptive'].groupby(['test','iteration']):plt.semilogy(g['round'],g.residual,marker='.',alpha=.65)
    plt.axhline(.05,ls='--',label='Acceptance threshold');plt.xlabel('Correction round');plt.ylabel('Full Jacobian relative residual');plt.legend();plt.tight_layout();plt.savefig(out/'corrections.png',dpi=300)
if __name__=='__main__':main()
