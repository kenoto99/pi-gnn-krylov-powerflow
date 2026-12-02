"""Phase 1–3: balanced radial AC PF and ideal real-amplitude VQLS prototype."""
import argparse, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import pandas as pd
import matplotlib.pyplot as plt

# Baran-Wu 33-bus benchmark: from, to, R, X (ohm); loads in kW/kvar.
BR=np.array([[1,2,.0922,.047],[2,3,.493,.2511],[3,4,.366,.1864],[4,5,.3811,.1941],[5,6,.819,.707],[6,7,.1872,.6188],[7,8,.7114,.2351],[8,9,1.03,.74],[9,10,1.044,.74],[10,11,.1966,.065],[11,12,.3744,.1238],[12,13,1.468,1.155],[13,14,.5416,.7129],[14,15,.591,.526],[15,16,.7463,.545],[16,17,1.289,1.721],[17,18,.732,.574],[2,19,.164,.1565],[19,20,1.5042,1.3554],[20,21,.4095,.4784],[21,22,.7089,.9373],[3,23,.4512,.3083],[23,24,.898,.7091],[24,25,.896,.7011],[6,26,.203,.1034],[26,27,.2842,.1447],[27,28,1.059,.9337],[28,29,.8042,.7006],[29,30,.5075,.2585],[30,31,.9744,.963],[31,32,.3105,.3619],[32,33,.341,.5302]])
LD=np.array([[0,0],[100,60],[90,40],[120,80],[60,30],[60,20],[200,100],[200,100],[60,20],[60,20],[45,30],[60,35],[60,35],[120,80],[60,10],[60,20],[60,20],[90,40],[90,40],[90,40],[90,40],[90,40],[90,50],[420,200],[420,200],[60,25],[60,25],[60,20],[120,70],[200,600],[150,70],[210,100],[60,40]])
def network(n):
    if n==33: return BR[:,:2].astype(int)-1, (BR[:,2]+1j*BR[:,3])/12.66**2, (LD[:,0]+1j*LD[:,1])/1000
    import pandapower.networks as pn
    net=pn.case69(); ids=list(net.bus.index); ix={v:i for i,v in enumerate(ids)}
    assert ix[net.ext_grid.bus.iloc[0]]==0 and len(net.trafo)==0
    lines=net.line[net.line.in_service]; edges=np.array([[ix[a],ix[b]] for a,b in zip(lines.from_bus,lines.to_bus)])
    z=(lines.r_ohm_per_km.to_numpy()+1j*lines.x_ohm_per_km.to_numpy())*lines.length_km.to_numpy()/lines.parallel.to_numpy()/float(net.bus.vn_kv.iloc[0])**2
    s=np.zeros(n,complex)
    for _,r in net.load[net.load.in_service].iterrows(): s[ix[r.bus]]+=(r.p_mw+1j*r.q_mvar)*r.scaling
    return edges,z,s

def ybus(n,e,z):
    Y=np.zeros((n,n),complex)
    for (i,j),v in zip(e,1/z): Y[i,i]+=v;Y[j,j]+=v;Y[i,j]-=v;Y[j,i]-=v
    return Y

def state(x):
    m=len(x)//2; return np.r_[1.,x[m:]]*np.exp(1j*np.r_[0.,x[:m]])
def pq(Y,x):
    v=state(x); s=(v*np.conj(Y@v))[1:]; return np.r_[s.real,s.imag]
def jac(Y,x):
    # central finite difference, independently reproducible
    h=1e-5; eye=np.eye(len(x))*h
    return np.column_stack([(pq(Y,x+d)-pq(Y,x-d))/(2*h) for d in eye])
def schur(J,b,q):
    c=np.setdiff1d(np.arange(len(b)),q); D=J[np.ix_(c,c)]; E=J[np.ix_(c,q)]; B=J[np.ix_(q,c)]
    W=np.linalg.solve(D,np.column_stack((E,b[c]))); A=J[np.ix_(q,q)]-B@W[:,:-1]; r=b[q]-B@W[:,-1]
    return A,r,c,W,np.linalg.cond(D)
def circuit(theta,nq):
    # RY layers and nearest-neighbour CNOTs, exact real statevector.
    v=np.zeros(2**nq);v[0]=1; idx=np.arange(len(v))
    for l,layer in enumerate(theta.reshape(-1,nq)):
        for q,a in enumerate(layer):
            i=idx[(idx&(1<<q))==0];j=i|(1<<q); u=v[i].copy();w=v[j].copy();c=np.cos(a/2);s=np.sin(a/2);v[i]=c*u-s*w;v[j]=s*u+c*w
        if l<len(theta)//nq-1:
            for q in range(nq-1): v=v[idx^(((idx>>q)&1)<<(q+1))]
    return v

def quantum(A,b,rng,nq,budget):
    def calc(t):
        v=circuit(t,nq); av=A@v; a=av@b/max(av@av,1e-30); x=a*v; return np.linalg.norm(A@x-b)**2/max(b@b,1e-30),x
    opt=minimize(lambda t:calc(t)[0],rng.uniform(-np.pi,np.pi,nq*4),method='COBYLA',options={'maxiter':budget,'tol':1e-8}); cost,x=calc(opt.x); return x,np.sqrt(cost),opt.nfev

def solve(Y,s,method,seed=1,nq=4,budget=400):
    m=len(s)-1;x=np.r_[np.zeros(m),np.ones(m)]; target=-np.r_[s[1:].real,s[1:].imag];rng=np.random.default_rng(seed); log=[]; start=time.perf_counter()
    for k in range(30):
        b=target-pq(Y,x); err=np.max(abs(b))
        if err<1e-8: break
        J=jac(Y,x); fallback=0; ne=0; residual=np.nan; cond=np.nan
        if method=='NR': dx=np.linalg.solve(J,b)
        else:
            d=2**nq; assert d<len(b)
            candidates=[np.arange(d)]
            if method=='Adaptive':
                candidates += [np.sort(np.argsort(abs(b))[-d:]),np.arange(len(b)-d,len(b)),np.sort(np.argsort(np.linalg.norm(J,axis=0))[-d:])]
            options=[]
            for q in candidates:
                try:
                    A,r,c,W,kc=schur(J,b,q); ka=np.linalg.cond(A); options.append((np.log1p(ka)+.25*np.log1p(kc),q,A,r,c,W,ka))
                except np.linalg.LinAlgError: pass
            if not options: dx=np.linalg.solve(J,b);fallback=1
            else:
                _,q,A,r,c,W,cond=min(options,key=lambda a:a[0]); u,residual,ne=quantum(A,r,rng,nq,budget); dx=np.zeros_like(b);dx[q]=u;dx[c]=W[:,-1]-W[:,:-1]@u
                if np.linalg.norm(J@dx-b)>0.05*np.linalg.norm(b): dx=np.linalg.solve(J,b);fallback=1
        step=1.
        while step>1/128 and np.max(abs(target-pq(Y,x+step*dx)))>=err: step/=2
        if step<=1/128: break
        x+=step*dx;log.append(dict(iteration=k+1,mismatch=err,condition=cond,quantum_residual=residual,evaluations=ne,fallback=fallback))
    return state(x),log,time.perf_counter()-start

def bfs(e,z,s):
    n=len(s);parent={0:-1};order=[0];links={}
    for i in order:
        for k,(a,b) in enumerate(e):
            j=b if a==i else a if b==i else -1
            if j>=0 and j not in parent: parent[j]=i;links[j]=k;order.append(j)
    assert len(order)==n and len(e)==n-1
    v=np.ones(n,complex);log=[];start=time.perf_counter()
    for k in range(100):
        I=np.conj(s/v);I[0]=0
        for j in reversed(order[1:]): I[parent[j]]+=I[j]
        w=v.copy();w[0]=1
        for j in order[1:]: w[j]=w[parent[j]]-z[links[j]]*I[j]
        log.append(dict(iteration=k+1,mismatch=np.max(abs(w-v)),evaluations=0,fallback=0));delta=np.max(abs(w-v));v=w
        if delta<1e-11: break
    return v,log,time.perf_counter()-start

def main():
    p=argparse.ArgumentParser();p.add_argument('--bus',type=int,choices=[33,69],default=33);p.add_argument('--budget',type=int,default=400);p.add_argument('--seed',type=int,default=1);p.add_argument('--load',type=float,default=1);p.add_argument('--pv-mw',type=float,default=0);p.add_argument('--bess-mw',type=float,default=0);p.add_argument('--v2g-mw',type=float,default=0);p.add_argument('--out',default='results');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    e,z,s=network(a.bus);s*=a.load;s[17 if a.bus==33 else 60]-=a.pv_mw+a.bess_mw+a.v2g_mw;Y=ybus(a.bus,e,z); rows=[];profiles={};logs=[]
    for method in ['NR','BFS','Fixed','Adaptive']:
        v,l,t=bfs(e,z,s) if method=='BFS' else solve(Y,s,method,a.seed,budget=a.budget);profiles[method]=abs(v);err=np.max(abs((v*np.conj(Y@v)+s)[1:]));loss=sum((abs((v[i]-v[j])/zz)**2*zz.real for (i,j),zz in zip(e,z)))*1000
        rows.append(dict(method=method,converged=err<1e-6,mismatch_pu=err,min_voltage_pu=min(abs(v)),loss_kw=loss,voltage_mae_pu=np.mean(abs(abs(v)-profiles['NR'])),seconds=t,iterations=len(l),quantum_evaluations=sum(r['evaluations'] for r in l),fallbacks=sum(r['fallback'] for r in l)));logs.extend(dict(method=method,**r) for r in l)
    df=pd.DataFrame(rows);print(df.to_string(index=False));df.to_csv(out/'summary.csv',index=False);pd.DataFrame(logs).to_csv(out/'iterations.csv',index=False);pd.DataFrame(profiles).assign(bus=np.arange(1,a.bus+1)).to_csv(out/'voltage.csv',index=False)
    for m,v in profiles.items():plt.plot(np.arange(1,a.bus+1),v,label=m)
    plt.axhline(.95,ls='--');plt.xlabel('Bus');plt.ylabel('Voltage (p.u.)');plt.legend();plt.tight_layout();plt.savefig(out/'voltage.png',dpi=300);plt.close()
if __name__=='__main__':main()
