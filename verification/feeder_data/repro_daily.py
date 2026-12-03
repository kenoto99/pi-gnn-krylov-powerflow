import sys, numpy as np, pandas as pd
B=sys.argv[1]; sys.path.insert(0,B)
import base, feeder69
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

def nr(Y,s):
    n=len(s);x=np.r_[np.zeros(n-1),np.ones(n-1)];t=-np.r_[s[1:].real,s[1:].imag]
    for k in range(30):
        b=t-base.pq(Y,x)
        if max(abs(b))<1e-10:break
        x+=np.linalg.solve(base.jac(Y,x),b)
    return base.state(x)
ref=pd.read_csv(B+'/../data/unified_hourly.csv'); 
for name,(e,z,s0),bus in [('33',base.network(33),17),('69',feeder69.network(),60)]:
    Y=base.ybus(len(s0),e,z)
    for case in ['S1','S2','S3','S4','S5','S6']:
        mins=[];maxs=[];loss=0
        for h,lf,pv,bat,ev,soc,esoc in profile(case):
            s=s0*lf;s[bus]-=pv+bat+ev;v=nr(Y,s);mins.append(abs(v).min());maxs.append(abs(v).max())
            loss+=sum(abs((v[i]-v[j])/zz)**2*zz.real for (i,j),zz in zip(e,z))*1000
        print(name,case,"%.6f %.6f %.2f"%(min(mins),max(maxs),loss))
