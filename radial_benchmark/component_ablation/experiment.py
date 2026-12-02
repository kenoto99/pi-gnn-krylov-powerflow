import copy,time
import numpy as np,pandas as pd,torch
from scipy.sparse import diags,bmat
import run as c,legacy,krylov,selection
from pathlib import Path
torch.manual_seed(118);torch.set_num_threads(1)
Y=c.Y; n=c.n; p=c.p; ref=c.ref; g=abs(Y.toarray());np.fill_diagonal(g,0);g/=g.sum(1,keepdims=True)
class Typed(legacy.GNN):
 def __init__(self,old):
  super().__init__();self.load_state_dict(old.state_dict());self.enc=torch.nn.Linear(12,32)
  with torch.no_grad():self.enc.weight.zero_();self.enc.weight[:,:6].copy_(old.enc.weight);self.enc.bias.copy_(old.enc.bias)
def sample(rng):
 f=rng.uniform(.9,1.1,n);typ=c.bus[:,1].copy();q=np.flatnonzero(typ==1);v=np.ones(n,complex);v[c.gi]=c.vg[c.gi];qg=np.zeros(n)
 # Randomly clamp a subset of PV buses to a reactive bound, as a synthetic active-set stress test.
 pv=np.flatnonzero(typ==2);sw=rng.choice(pv,size=rng.integers(0,9),replace=False);typ[sw]=1;qg[sw]=rng.choice([-1,1],len(sw));qg[sw]=np.where(qg[sw]>0,c.qmax[sw],c.qmin[sw]);q=np.flatnonzero(typ==1)
 target=np.r_[(c.pg-f*c.bus[:,2])[p],(qg-f*c.bus[:,3])[q]]/c.base
 # Sample first or second Newton linearization, without target solution labels.
 for k in range(rng.integers(1,3)):
  S=v*np.conj(Y@v);r=target-np.r_[S.real[p],S.imag[q]];I=Y@v;D=diags(v);N=diags(v/abs(v));a=1j*D@(diags(I)-Y@D).conjugate();b=D@(Y@N).conjugate()+diags(I.conj())@N;J=bmat([[a[p,:][:,p].real,b[p,:][:,q].real],[a[q,:][:,p].imag,b[q,:][:,q].imag]],format='csc').toarray()
  if k==0: vv=v.copy();dx=np.linalg.solve(J,r);ang=np.angle(v);mag=abs(v);ang[p]+=dx[:len(p)];mag[q]+=dx[len(p):];v=mag*np.exp(1j*ang)
  else:vv=v.copy()
 sel,A,b,rest,W=legacy.block(J,r);H=np.zeros((len(r),16));H[sel]=np.eye(16);H[rest]=-W[:,:-1];off=np.zeros(len(r));off[rest]=W[:,-1];M=J@H/np.linalg.norm(r);d=(r-J@off)/np.linalg.norm(r);mask=np.zeros(len(r));mask[sel]=1;F=np.zeros((n,12));F[p,0]=r[:len(p)];F[q,1]=r[len(p):];F[:,2]=np.angle(vv);F[:,3]=abs(vv);F[p,4]=mask[:len(p)];F[q,5]=mask[len(p):];F[:,6:9]=np.column_stack([typ==3,typ==2,typ==1]);F[:,9]=c.qmin/c.base;F[:,10]=c.qmax/c.base;F[c.gi,11]=c.vg[c.gi];feat=tuple(torch.tensor(x,dtype=torch.float32) for x in (F,g,A/np.linalg.norm(A),b/np.linalg.norm(b)));return krylov.prepare((feat,M,d,A,b))
def inp(f,typed):return f if typed else (f[0][...,:6],*f[1:])
def main():
 old=legacy.GNN();old.load_state_dict(torch.load('models/Quantum.pt',weights_only=True));old.eval();net=Typed(old);sets=[[sample(np.random.default_rng(seed+i)) for i in range(count)] for seed,count in [(11800,40),(11900,12),(12000,20)]];tr,va,te=sets;opt=torch.optim.Adam(net.parameters(),lr=.0005);hist=[];best=float('inf')
 for ep in range(16):
  if ep:
   for ids in torch.randperm(len(tr)).split(8):
    loss=torch.stack([krylov.loss(net,[tr[i]],True,.001) for i in ids]).mean();opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():val=float(torch.stack([krylov.loss(net,[x],True) for x in va]).mean());hist.append(dict(epoch=ep,val=val))
  if val<best:best=val;state=copy.deepcopy(net.state_dict())
 net.load_state_dict(state);torch.save(state,'typed.pt');pd.DataFrame(hist).to_csv('training.csv',index=False);rows=[]
 for i,(f,M,d,A,b,V,P,e) in enumerate(te):
  for name in ['Classical8','Frozen','Frozen_refined','Typed','Typed_refined','Random_refined','Classical_optimized','Exact16']:
   t=time.perf_counter();z=None;calls=0;basis=V
   if name=='Classical8':basis=selection.space(A,b,8)
   elif name=='Exact16':basis=np.eye(16)
   elif name=='Classical_optimized':z,calls=selection.classical(np.random.default_rng(i).normal(size=16),P,e,20)
   else:
    with torch.no_grad():theta=(net if name.startswith('Typed') else old)(*inp(f,name.startswith('Typed'))).numpy().astype(float)
    if name=='Random_refined':theta=np.random.default_rng(i).uniform(-np.pi,np.pi,16)
    if name.endswith('refined'):z,calls=krylov.refine(theta,V,P,e,20)
    else:z=legacy.circuit(torch.tensor(theta)).numpy()
   r=selection.residual(M,d,basis,z);rows.append(dict(test=i,method=name,residual=r,accepted=r<=.05,seconds=time.perf_counter()-t,evaluations=calls))
 df=pd.DataFrame(rows);df.to_csv('results.csv',index=False);agg=df.groupby('method').agg(residual=('residual','mean'),acceptance=('accepted','mean'),seconds=('seconds','mean'));agg.to_csv('aggregate.csv');print(hist[0],hist[-1],best);print(agg)
if __name__=='__main__':main()
