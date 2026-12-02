"""Resume the original Monte Carlo sequence; one writer at a time."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import argparse, numpy as np, pandas as pd, torch
import gated, run as c, experiment, legacy
from scipy.stats import wilcoxon
GATES=(.05,.01,.001)
EXPECTED={(0.,'Sparse')}|{(g,m) for g in GATES for m in ('Classical','Gated')}
def atomic(df,path):
    tmp=Path(str(path)+'.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,path)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=100); p.add_argument('--batch',type=int,default=10); a=p.parse_args()
    if a.count<1 or a.batch<1: p.error('positive count and batch required')
    path=Path('mc.csv'); df=pd.read_csv(path) if path.exists() else pd.DataFrame(); done=set()
    if not df.empty:
        for i,g in df.groupby('scenario'):
            if len(g)!=7 or set(zip(g.gate,g.method))!=EXPECTED: raise ValueError(f'Invalid checkpoint scenario {i}')
            done.add(int(i))
        if done!=set(range(len(done))) or len(done)>a.count: raise ValueError('Noncontiguous checkpoint or count below checkpoint')
    torch.set_num_threads(1); net=experiment.Typed(legacy.GNN()); net.load_state_dict(torch.load('typed.pt',weights_only=True,map_location='cpu')); net.eval()
    rng=np.random.default_rng(20261202); start=len(done)
    for i in range(min(a.count,start+a.batch)):
        f=rng.uniform(.9,1.1)*rng.uniform(.95,1.05,c.n)
        orders=[rng.permutation(['Classical','Gated']) for _ in GATES]
        if i in done: continue
        v0,d0=gated.solve(f,'Sparse',.05,net,0); rows=[dict(scenario=i,gate=0.,method='Sparse',mae=0.,**d0)]
        for gate,order in zip(GATES,orders):
            for method in order:
                v,d=gated.solve(f,method,gate,net,0); rows.append(dict(scenario=i,gate=gate,method=method,mae=np.mean(abs(abs(v)-abs(v0))),**d))
        df=pd.concat([df,pd.DataFrame(rows)],ignore_index=True); atomic(df,path); print(f'Checkpoint: {i+1}/{a.count}',flush=True)
    summary=df.groupby(['gate','method']).agg(runs=('converged','size'),converged=('converged','sum'),median_ms=('seconds',lambda x:1000*x.median()),calls=('calls','sum'),used=('used','sum'),iterations=('iterations','sum'),fallbacks=('fallbacks','sum'),max_mae=('mae','max')).reset_index(); atomic(summary,'summary.csv')
    out=[]; rng=np.random.default_rng(42)
    for gate in GATES:
        t=df[df.gate==gate].pivot(index='scenario',columns='method',values='seconds'); d=1000*(t.Gated-t.Classical).to_numpy(); boot=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); pv=wilcoxon(d).pvalue if np.any(d) else 1.; out.append(dict(gate=gate,n=len(d),mean_difference_ms=d.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p=pv,p_adjusted=min(1,3*pv)))
    atomic(pd.DataFrame(out),'paired.csv'); print(summary.to_string(index=False))
if __name__=='__main__': main()
