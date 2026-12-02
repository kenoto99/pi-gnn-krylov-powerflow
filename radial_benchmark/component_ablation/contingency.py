import numpy as np,pandas as pd,torch
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import connected_components
import run as c, gated, experiment, legacy

def outage(k):
 l=c.br[k];i,j=[c.ids[int(x)] for x in l[:2]];y=1/complex(l[2],l[3]);t=(l[8] or 1)*np.exp(1j*np.deg2rad(l[9]));a=y+1j*l[4]/2
 Y=original.copy();Y[i,i]-=a/abs(t)**2;Y[j,j]-=a;Y[i,j]+=y/t.conjugate();Y[j,i]+=y/t
 G=np.zeros((c.n,c.n))
 for m,b in enumerate(c.br):
  if m!=k and b[10]:u,v=[c.ids[int(x)] for x in b[:2]];G[u,v]=G[v,u]=1
 return csc_matrix(Y),connected_components(csc_matrix(G),directed=False)[0]
if __name__=='__main__':
 torch.set_num_threads(1);net=experiment.Typed(legacy.GNN());net.load_state_dict(torch.load('typed.pt',weights_only=True));net.eval();original=c.Y.toarray();screen=[];rows=[]
 for k in range(len(c.br)):
  Y,n=outage(k);screen.append(dict(branch=k+1,from_bus=int(c.br[k,0]),to_bus=int(c.br[k,1]),components=n))
 pd.DataFrame(screen).to_csv('screen.csv',index=False)
 # deterministic sample across branch list, not severity-ranked
 eligible=[x['branch']-1 for x in screen if x['components']==1];chosen=np.random.default_rng(1182026).choice(eligible,20,replace=False)
 for k in chosen:
  c.Y,_=outage(k);g=abs(c.Y.toarray());np.fill_diagonal(g,0);experiment.g=g/g.sum(1,keepdims=True)
  v0,d0=gated.solve(1.,'Sparse',.05,net,0)
  for method,gate in [('Sparse',.05),('Classical',.001),('Gated',.001),('Classical',0),('Gated',0)]:
   v,d=(v0,d0) if method=='Sparse' else gated.solve(1.,method,gate,net,0)
   rows.append(dict(branch=k+1,method=method,gate=gate,mae=np.mean(abs(abs(v)-abs(v0))) if d0['converged'] and d['converged'] else np.nan,min_v=min(abs(v)),**d))
  pd.DataFrame(rows).to_csv('n1.csv',index=False)
 df=pd.DataFrame(rows);print(df.groupby(['method','gate']).agg(n=('converged','size'),ok=('converged','sum'),ms=('seconds',lambda x:1000*x.median()),calls=('calls','sum'),used=('used','sum'),iterations=('iterations','sum'),fallbacks=('fallbacks','sum'),mae=('mae','max')).to_string())
