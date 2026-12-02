import numpy as np,pandas as pd,torch,time
from scipy.sparse import diags,bmat
from scipy.sparse.linalg import spsolve
import run as c,legacy,krylov,selection,experiment

def solve(f,method,gate,net,repeat):
 t=time.perf_counter();typ=c.bus[:,1].copy();qg=np.zeros(c.n);v=np.ones(c.n,complex)*np.exp(1j*np.deg2rad(c.bus[c.ref[0],8]));v[c.gi]*=c.vg[c.gi];p=c.p;Y=c.Y;it=sw=fb=calls=used=0;ok=False;dims=[];res=[]
 for outer in range(c.n):
  q=np.flatnonzero(typ==1);target=np.r_[(c.pg-f*c.bus[:,2])[p],(qg-f*c.bus[:,3])[q]]/c.base
  def mismatch(v):
   s=v*np.conj(Y@v);return target-np.r_[s.real[p],s.imag[q]]
  for k in range(40):
   r=mismatch(v);err=max(abs(r))
   if err<1e-9:break
   I=Y@v;D=diags(v);N=diags(v/abs(v));a=1j*D@(diags(I)-Y@D).conjugate();b=D@(Y@N).conjugate()+diags(I.conj())@N;J=bmat([[a[p,:][:,p].real,b[p,:][:,q].real],[a[q,:][:,p].imag,b[q,:][:,q].imag]],format='csc')
   if method=='Sparse':dx=spsolve(J,r)
   else:
    j=J.toarray();sel,A,b,rest,W=legacy.block(j,r);H=np.zeros((len(r),16));H[sel]=np.eye(16);H[rest]=-W[:,:-1];off=np.zeros(len(r));off[rest]=W[:,-1];M=j@H/np.linalg.norm(r);d=(r-j@off)/np.linalg.norm(r)
    def candidate(V):
     U,s,_=np.linalg.svd(V,full_matrices=False);U=U[:,s>s[0]*1e-12];u=U@np.linalg.lstsq(M@U,d,rcond=None)[0];return np.linalg.norm(M@u-d),u
    V=selection.space(A,b,8);rr,u=candidate(V);dim=8
    if method=='Gated' and rr>gate:
     calls+=1;V7=selection.space(A,b,7);P,e=selection.project(M,d,V7);mask=np.zeros(len(r));mask[sel]=1;F=np.zeros((c.n,12));F[p,0]=r[:len(p)];F[q,1]=r[len(p):];F[:,2]=np.angle(v);F[:,3]=abs(v);F[p,4]=mask[:len(p)];F[q,5]=mask[len(p):];F[:,6:9]=np.column_stack([typ==3,typ==2,typ==1]);F[:,9]=c.qmin/c.base;F[:,10]=c.qmax/c.base;F[c.gi,11]=c.vg[c.gi];feat=tuple(torch.tensor(x,dtype=torch.float32) for x in (F,experiment.g,A/np.linalg.norm(A),b/np.linalg.norm(b)))
     with torch.no_grad():theta=net(*feat).numpy().astype(float)
     z,_=krylov.refine(theta,V7,P,e,20);rq,uq=candidate(np.column_stack([V7,z]));
     if rq<rr:rr,u=rq,uq;used+=1
    while rr>gate and dim<16:
     dim+=1;rr,u=candidate(selection.space(A,b,dim))
    dx=H@u+off;actual=np.linalg.norm(J@dx-r)/np.linalg.norm(r);dims.append(dim);res.append(actual)
    if actual>gate:dx=spsolve(J,r);fb+=1
   step=1.;ang=np.angle(v);mag=abs(v)
   while step>=1/128:
    aa=ang.copy();mm=mag.copy();aa[p]+=step*dx[:len(p)];mm[q]+=step*dx[len(p):];w=mm*np.exp(1j*aa)
    if min(mm)>0 and max(abs(mismatch(w)))<err:break
    step/=2
   if step<1/128:break
   v=w;it+=1
  err=max(abs(mismatch(v)));actual=(v*np.conj(Y@v)).imag*c.base+f*c.bus[:,3];pv=np.flatnonzero(typ==2);viol=pv[(actual[pv]>c.qmax[pv]+1e-5)|(actual[pv]<c.qmin[pv]-1e-5)]
  if err>=1e-9:break
  if not len(viol):ok=True;break
  qg[viol]=np.clip(actual[viol],c.qmin[viol],c.qmax[viol]);typ[viol]=1;sw+=len(viol)
 return v,dict(converged=ok,iterations=it,switches=sw,mismatch=err,calls=calls,used=used,fallbacks=fb,mean_dim=np.mean(dims) if dims else 0,max_linear_residual=max(res,default=0),seconds=time.perf_counter()-t)
if __name__=='__main__':
 torch.set_num_threads(1);old=legacy.GNN();net=experiment.Typed(old);net.load_state_dict(torch.load('typed.pt',weights_only=True));net.eval();rows=[]
 for f in [.9,.95,1,1.05,1.1]:
  for gate in [.05,.001]:
   for rep in range(3):
    vr,_=solve(f,'Sparse',gate,net,rep)
    for method in np.random.default_rng(rep).permutation(['Sparse','Classical','Gated']):
     v,d=solve(f,method,gate,net,rep);rows.append(dict(load=f,gate=gate,repeat=rep,method=method,voltage_mae=np.mean(abs(abs(v)-abs(vr))),**d))
 df=pd.DataFrame(rows);df.to_csv('gated_results.csv',index=False);a=df.groupby(['gate','method']).agg(runs=('converged','size'),converged=('converged','sum'),ms=('seconds',lambda x:1000*x.median()),iterations=('iterations','sum'),calls=('calls','sum'),used=('used','sum'),fallbacks=('fallbacks','sum'),mae=('voltage_mae','max'),dimension=('mean_dim','mean'));a.to_csv('gated_aggregate.csv');print(a.to_string())
