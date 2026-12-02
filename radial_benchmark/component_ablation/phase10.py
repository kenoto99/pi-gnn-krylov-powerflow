import argparse,time
from pathlib import Path
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base,legacy,quantum

def basis(A,b,m,extra=None):
    d=np.maximum(np.linalg.norm(A,axis=1),1e-12); B=A/d[:,None]; v=b/d; v/=np.linalg.norm(v); Q=[]
    for j in range(m):
        Q.append(v.copy()); w=B@v
        for _ in range(2):
            for q in Q:w-=q*(q@w)
        if np.linalg.norm(w)<1e-12:break
        v=w/np.linalg.norm(w)
    if extra is not None:Q.append(extra/ max(np.linalg.norm(extra),1e-30))
    Z=np.column_stack(Q); U,s,_=np.linalg.svd(Z,full_matrices=False); U=U[:,s>s[0]*1e-12]
    return U@np.linalg.lstsq(A@U,b,rcond=None)[0],U.shape[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--tests',type=int,default=3);p.add_argument('--budget',type=int,default=60);p.add_argument('--seed',type=int,default=2026);p.add_argument('--dimensions',type=int,nargs='+',default=[4,8,12,16]);p.add_argument('--out',default='benchmark');a=p.parse_args();assert a.tests>0 and a.budget>0 and all(2<=m<=16 for m in a.dimensions)
    torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);e,z,s=base.network(33);Y=base.ybus(33,e,z);model=legacy.GNN();model.load_state_dict(torch.load(Path(__file__).parent/'results/residual_gnn.pt',map_location='cpu',weights_only=True));model.eval();rng=np.random.default_rng(a.seed);rr=np.random.default_rng(a.seed+1);rows=[]
    for i in range(a.tests):
        scale=rng.uniform(.65,1.4);dg=rng.uniform(0,1.2);load=s*scale;load[17]-=dg;x=np.r_[np.zeros(32),np.ones(32)];target=-np.r_[load[1:].real,load[1:].imag]
        for k in range(30):
            b=target-base.pq(Y,x)
            if max(abs(b))<1e-8:break
            J=base.jac(Y,x);q,A,r,c,W=legacy.block(J,b)
            t=time.perf_counter()
            with torch.no_grad():theta=model(*legacy.features(Y,x,b,q,A,r)).numpy().astype(float)
            v,n=quantum.direction(A,r,theta,a.budget);qt=time.perf_counter()-t
            t=time.perf_counter(); diag=np.diag(A); classical=r/np.where(abs(diag)>1e-12,diag,1.);ct=time.perf_counter()-t
            t=time.perf_counter(); random=rr.normal(size=16);rt=time.perf_counter()-t
            for m in a.dimensions:
                for mode,extra,cost,ne in [('Classical',None,0,0),('Quantum',v,qt,n),('Random',random,rt,0),('Jacobi',classical,ct,0)]:
                    t=time.perf_counter();u,rank=basis(A,r,m-(extra is not None),extra);dx=np.zeros_like(b);dx[q]=u;dx[c]=W[:,-1]-W[:,:-1]@u;res=np.linalg.norm(J@dx-b)/np.linalg.norm(b);elapsed=time.perf_counter()-t+cost
                    rows.append(dict(test=i,iteration=k+1,load_scale=scale,dg_mw=dg,method=mode,dimension=m,rank=rank,residual=res,accepted=res<=.05,evaluations=ne,seconds=elapsed))
            x+=np.linalg.solve(J,b)
        else:raise RuntimeError('Reference NR failed')
    df=pd.DataFrame(rows);df.to_csv(out/'matched.csv',index=False);agg=df.groupby(['method','dimension']).agg(samples=('residual','size'),residual=('residual','mean'),acceptance=('accepted','mean'),seconds=('seconds','mean'),rank=('rank','mean'));agg.to_csv(out/'aggregate.csv');print(agg.to_string())
    for mode,g in agg.reset_index().groupby('method'):plt.semilogy(g.dimension,g.residual,marker='o',label=mode)
    plt.axhline(.05,ls='--',label='Acceptance threshold');plt.xlabel('Total direction count');plt.ylabel('Mean full Jacobian relative residual');plt.legend();plt.tight_layout();plt.savefig(out/'residual.png',dpi=300)
if __name__=='__main__':main()
