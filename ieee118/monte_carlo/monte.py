import gated,run as c,experiment,legacy,torch,numpy as np,pandas as pd
from scipy.stats import wilcoxon
import argparse
p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=100);args=p.parse_args()
torch.set_num_threads(1);net=experiment.Typed(legacy.GNN());net.load_state_dict(torch.load('typed.pt',weights_only=True));net.eval();rng=np.random.default_rng(20261202);rows=[]
for i in range(args.count):
 f=rng.uniform(.9,1.1)*rng.uniform(.95,1.05,c.n)
 v0,d0=gated.solve(f,'Sparse',.05,net,0);rows.append(dict(scenario=i,gate=0,method='Sparse',mae=0,**d0))
 for gate in [.05,.01,.001]:
  for method in rng.permutation(['Classical','Gated']):
   v,d=gated.solve(f,method,gate,net,0);rows.append(dict(scenario=i,gate=gate,method=method,mae=np.mean(abs(abs(v)-abs(v0))),**d))
 pd.DataFrame(rows).to_csv('mc.csv',index=False)
df=pd.DataFrame(rows);a=df.groupby(['gate','method']).agg(runs=('converged','size'),converged=('converged','sum'),median_ms=('seconds',lambda x:1000*x.median()),calls=('calls','sum'),used=('used','sum'),iterations=('iterations','sum'),fallbacks=('fallbacks','sum'),max_mae=('mae','max'));a.to_csv('summary.csv');print(a.to_string())
out=[];rng=np.random.default_rng(42)
for gate in [.05,.01,.001]:
 p=df[df.gate==gate].pivot(index='scenario',columns='method',values='seconds');d=1000*(p.Gated-p.Classical).to_numpy();boot=d[rng.integers(0,len(d),(10000,len(d)))].mean(1);out.append(dict(gate=gate,mean_difference_ms=d.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p=wilcoxon(d).pvalue))
pd.DataFrame(out).to_csv('paired.csv',index=False)
