import numpy as np, pandas as pd, time
from scipy.sparse import csc_matrix,diags,bmat
from scipy.sparse.linalg import spsolve,gmres,spilu,LinearOperator
from case118 import case118
c=case118(); bus=c['bus']; gen=c['gen']; br=c['branch']; base=c['baseMVA']; n=len(bus); ids={int(b):i for i,b in enumerate(bus[:,0])}; Y=np.zeros((n,n),complex)
for l in br:
 if not l[10]:continue
 i,j=ids[int(l[0])],ids[int(l[1])]; y=1/complex(l[2],l[3]); t=(l[8] or 1)*np.exp(1j*np.deg2rad(l[9])); a=y+1j*l[4]/2
 Y[i,i]+=a/abs(t)**2;Y[j,j]+=a;Y[i,j]-=y/t.conjugate();Y[j,i]-=y/t
Y+=np.diag((bus[:,4]+1j*bus[:,5])/base);Y=csc_matrix(Y)
ref=np.flatnonzero(bus[:,1]==3); p=np.flatnonzero(bus[:,1]!=3); g=gen[gen[:,7]>0]; gi=np.array([ids[int(i)] for i in g[:,0]]); pg=np.bincount(gi,g[:,1],minlength=n); qmax=np.bincount(gi,g[:,3],minlength=n);qmin=np.bincount(gi,g[:,4],minlength=n); vg=bus[:,7].copy();vg[gi]=g[:,5]
def solve(f,method,limits):
 start=time.perf_counter(); typ=bus[:,1].copy(); qg=np.zeros(n); v=np.ones(n,complex)*np.exp(1j*np.deg2rad(bus[ref[0],8])); v[gi]*=vg[gi]; it=sw=0; ok=False; fb=0
 for outer in range(n):
  q=np.flatnonzero(typ==1); target=np.r_[(pg-f*bus[:,2])[p],(qg-f*bus[:,3])[q]]/base
  def mismatch(v):
   s=v*np.conj(Y@v);return target-np.r_[s.real[p],s.imag[q]]
  for k in range(40):
   r=mismatch(v);err=np.max(abs(r));
   if err<1e-9:break
   I=Y@v;D=diags(v);N=diags(v/abs(v));a=1j*D@(diags(I)-Y@D).conjugate();b=D@(Y@N).conjugate()+diags(I.conj())@N
   J=bmat([[a[p,:][:,p].real,b[p,:][:,q].real],[a[q,:][:,p].imag,b[q,:][:,q].imag]],format='csc')
   if method=='Dense':dx=np.linalg.solve(J.toarray(),r)
   elif method=='Sparse':dx=spsolve(J,r)
   elif method=='ILU_GMRES':
    try:
     M=LinearOperator(J.shape,matvec=spilu(J,drop_tol=1e-4,fill_factor=10).solve);dx,info=gmres(J,r,M=M,rtol=1e-10,atol=0)
     if info or np.linalg.norm(J@dx-r)>1e-8*np.linalg.norm(r):raise RuntimeError()
    except RuntimeError:dx=spsolve(J,r);fb+=1
   else:
    A=J.toarray(); sel=np.argsort(abs(r))[-16:];rest=np.setdiff1d(np.arange(len(r)),sel); W=np.linalg.solve(A[np.ix_(rest,rest)],np.column_stack([A[np.ix_(rest,sel)],r[rest]])); B=A[np.ix_(sel,rest)];dx=np.zeros(len(r));dx[sel]=np.linalg.solve(A[np.ix_(sel,sel)]-B@W[:,:-1],r[sel]-B@W[:,-1]);dx[rest]=W[:,-1]-W[:,:-1]@dx[sel]
   step=1.;ang=np.angle(v);mag=abs(v)
   while step>=1/128:
    aa=ang.copy();mm=mag.copy();aa[p]+=step*dx[:len(p)];mm[q]+=step*dx[len(p):];w=mm*np.exp(1j*aa)
    if min(mm)>0 and max(abs(mismatch(w)))<err:break
    step/=2
   if step<1/128:break
   v=w;it+=1
  err=max(abs(mismatch(v))); actual=(v*np.conj(Y@v)).imag*base+f*bus[:,3]; pv=np.flatnonzero(typ==2); viol=pv[(actual[pv]>qmax[pv]+1e-5)|(actual[pv]<qmin[pv]-1e-5)]
  if err>=1e-9:break
  if not limits or not len(viol):ok=True;break
  qg[viol]=np.clip(actual[viol],qmin[viol],qmax[viol]);typ[viol]=1;sw+=len(viol)
 return v,dict(converged=ok,iterations=it,switches=sw,mismatch=err,min_v=min(abs(v)),max_v=max(abs(v)),slack_q=actual[ref[0]],slack_p=(v*np.conj(Y@v)).real[ref[0]]*base+f*bus[ref[0],2],fallbacks=fb,seconds=time.perf_counter()-start)
if __name__=='__main__':
 rows=[];vol=[]
 print(n,len(g),len(br),np.unique(bus[:,1],return_counts=True),bus[:,2].sum(),bus[:,3].sum())
 for f in [.9,.95,1,1.05,1.1]:
  for lim in [False,True]:
   for method in ['Dense','Sparse','ILU_GMRES','Schur']:
    v,d=solve(f,method,lim)
    if method=='Dense':vr=v.copy()
    rows.append(dict(load=f,limits=lim,method=method,voltage_mae=np.mean(abs(abs(v)-abs(vr))),**d));vol.extend(dict(load=f,limits=lim,method=method,bus=i+1,voltage=x) for i,x in enumerate(abs(v)))
 pd.DataFrame(rows).to_csv('results.csv',index=False);pd.DataFrame(vol).to_csv('voltage.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
