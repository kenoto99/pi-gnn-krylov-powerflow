import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'../ieee118/reference'))
import run as original
from case118 import case118
import numpy as np,pandas as pd
from scipy.optimize import root
c=case118(); b=c['bus']; g=c['gen']; l=c['branch']; n=len(b); base=c['baseMVA']; ids={int(v):i for i,v in enumerate(b[:,0])}
F=np.zeros((len(l),n)); T=F.copy()
for k,z in enumerate(l): F[k,ids[int(z[0])]]=1; T[k,ids[int(z[1])]]=1
ys=l[:,10]/(l[:,2]+1j*l[:,3]); bc=1j*l[:,4]*l[:,10]/2; tap=np.where(l[:,8]==0,1,l[:,8])*np.exp(1j*np.deg2rad(l[:,9])); yf=((ys+bc)/abs(tap)**2)[:,None]*F-(ys/tap.conj())[:,None]*T; yt=-(ys/tap)[:,None]*F+(ys+bc)[:,None]*T
Y=F.T@yf+T.T@yt+np.diag((b[:,4]+1j*b[:,5])/base)
p=np.where(b[:,1]!=3)[0]; q=np.where(b[:,1]==1)[0]; ref=np.where(b[:,1]==3)[0]; a=np.full(n,np.deg2rad(b[ref[0],8])); m=np.ones(n); pg=np.zeros(n)
for z in g[g[:,7]>0]: i=ids[int(z[0])];pg[i]+=z[1];m[i]=z[5]
def voltage(x):
 aa=a.copy();mm=m.copy();aa[p]=x[:len(p)];mm[q]=x[len(p):];return mm*np.exp(1j*aa)
rows=[]
for f in [.9,.95,1,1.05,1.1]:
 def fun(x):
  v=voltage(x); s=v*np.conj(Y@v);return np.r_[s.real[p]-(pg-f*b[:,2])[p]/base,s.imag[q]+f*b[q,3]/base]
 sol=root(fun,np.r_[a[p],m[q]],method='hybr',tol=1e-11);v=voltage(sol.x); w,d=original.solve(f,'Sparse',False)
 def loss(v):return base*np.real(np.sum((F@v)*np.conj(yf@v)+(T@v)*np.conj(yt@v)))
 rows.append(dict(load=f,success=sol.success,mismatch=max(abs(fun(sol.x))),max_vm_error=max(abs(abs(v)-abs(w))),max_angle_error=max(abs(np.angle(v/w))),loss_MW=loss(v),relative_loss_error=abs(loss(v)-loss(w))/abs(loss(w))))
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv(Path(__file__).with_name('verification.csv'),index=False)
