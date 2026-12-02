import argparse,time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import base

torch.set_num_threads(1)
class GNN(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Linear(6,32); self.msg=nn.ModuleList([nn.Linear(64,32) for _ in range(3)]); self.head=nn.Sequential(nn.Linear(32+272,64),nn.Tanh(),nn.Linear(64,16))
    def forward(self,f,g,A,b):
        h=self.enc(f).tanh()
        for layer in self.msg: h=layer(torch.cat([h,g@h],-1)).tanh()
        return self.head(torch.cat([h.mean(-2),A.flatten(-2),b],-1))*3.14

def circuit(t):
    v=torch.zeros((*t.shape[:-1],16),dtype=t.dtype);v[...,0]=1
    idx=torch.arange(16)
    for l in range(4):
        for q in range(4):
            i=idx[(idx&(1<<q))==0];j=i|(1<<q);a=t[...,4*l+q,None]/2;c=a.cos();s=a.sin();w=v.clone();w[...,i]=c*v[...,i]-s*v[...,j];w[...,j]=s*v[...,i]+c*v[...,j];v=w
        if l<3:
            for q in range(3):v=v[...,idx^(((idx>>q)&1)<<(q+1))]
    return v

def block(J,b,adaptive=True):
    d=16; qs=[np.arange(d)]
    if adaptive:qs += [np.sort(np.argsort(abs(b))[-d:]),np.arange(len(b)-d,len(b)),np.sort(np.argsort(np.linalg.norm(J,axis=0))[-d:])]
    opts=[]
    for q in qs:
        A,r,c,W,k=base.schur(J,b,q);opts.append((np.log1p(np.linalg.cond(A))+.25*np.log1p(k),q,A,r,c,W))
    return min(opts,key=lambda x:x[0])[1:]

def features(Y,x,b,q,A,r):
    n=len(Y);m=n-1; mask=np.zeros(2*m);mask[q]=1
    f=np.column_stack([np.r_[0,b[:m]],np.r_[0,b[m:]],np.r_[0,x[:m]],np.r_[1,x[m:]],np.r_[0,mask[:m]],np.r_[0,mask[m:]]]);g=abs(Y.copy());np.fill_diagonal(g,0);g/=np.maximum(g.sum(1,keepdims=True),1e-12)
    return tuple(torch.tensor(a,dtype=torch.float32) for a in (f,g,A/max(np.linalg.norm(A),1e-12),r/max(np.linalg.norm(r),1e-12)))

def samples(Y,s,count,seed):
    rng=np.random.default_rng(seed);m=len(s)-1
    for _ in range(count):
        load=s*rng.uniform(.65,1.4);load[17]-=rng.uniform(0,1.2);x=np.r_[np.zeros(m),np.ones(m)];target=-np.r_[load[1:].real,load[1:].imag]
        for k in range(3):
            b=target-base.pq(Y,x);J=base.jac(Y,x);q,A,r,c,W=block(J,b);yield features(Y,x,b,q,A,r);x+=np.linalg.solve(J,b)

def loss(model,batch):
    f,g,A,b=batch;t=model(f,g,A,b);v=circuit(t);av=(A@v.unsqueeze(-1)).squeeze(-1);return (1-(av*b).sum(-1).square()/av.square().sum(-1).clamp_min(1e-12)).mean()

def enhanced(A,r,theta,budget):
    scale=1/np.maximum(np.linalg.norm(A,axis=1),1e-12)
    B=scale[:,None]*A; d=scale*r
    def calc(t):
        v=base.circuit(t,4); w=B@v
        return 1-(w@d)**2/max((w@w)*(d@d),1e-30)
    def recover(t):
        v=base.circuit(t,4); w=A@v; u=v*(w@r/max(w@w,1e-30))
        return np.linalg.norm(A@u-r)**2/max(r@r,1e-30),u
    best,u=recover(theta); ne=0; depth=3
    for stage in range(2):
        if stage: theta=np.r_[theta,np.zeros(4)]
        opt=minimize(calc,theta,method='L-BFGS-B',options={'maxiter':budget,'ftol':1e-12});ne+=opt.nfev;theta=opt.x
        cost,v=recover(theta)
        if cost<best: best,u,depth=cost,v,len(theta)//4-1
        if best<1e-4: break
    return best,u,ne,depth,np.linalg.cond(B)

def run(Y,s,model,mode,seed,budget):
    m=len(s)-1;x=np.r_[np.zeros(m),np.ones(m)];target=-np.r_[s[1:].real,s[1:].imag];rng=np.random.default_rng(seed);rows=[];start=time.perf_counter()
    for k in range(30):
        b=target-base.pq(Y,x);err=max(abs(b))
        if err<1e-8:break
        J=base.jac(Y,x);q,A,r,c,W=block(J,b,mode!='Fixed');theta=rng.uniform(-np.pi,np.pi,16)
        if mode in ['GNN','Enhanced']:
            with torch.no_grad():theta=model(*features(Y,x,b,q,A,r)).numpy().astype(float)
        def calc(t):
            v=base.circuit(t,4);av=A@v;u=v*(av@r/max(av@av,1e-30));return np.linalg.norm(A@u-r)**2/max(r@r,1e-30),u
        initial=calc(theta)[0];depth=3;cond=np.linalg.cond(A)
        if mode=='Enhanced': cost,u,ne,depth,cond=enhanced(A,r,theta,budget)
        else:
            opt=minimize(lambda t:calc(t)[0],theta,method='COBYLA',options={'maxiter':budget,'tol':1e-8});cost,u=calc(opt.x);ne=opt.nfev
        dx=np.zeros_like(b);dx[q]=u;dx[c]=W[:,-1]-W[:,:-1]@u;res=np.linalg.norm(J@dx-b)/np.linalg.norm(b);fallback=res>.05
        if fallback:dx=np.linalg.solve(J,b)
        step=1
        while step>1/128 and max(abs(target-base.pq(Y,x+step*dx)))>=err:step/=2
        rows.append(dict(iteration=k+1,initial_cost=initial,final_cost=cost,full_residual=res,fallback=int(fallback),evaluations=ne,depth=depth,condition=np.linalg.cond(A),scaled_condition=cond))
        if step<=1/128:break
        x+=step*dx
    return base.state(x),rows,time.perf_counter()-start

def main():
    p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=80);p.add_argument('--epochs',type=int,default=60);p.add_argument('--tests',type=int,default=5);p.add_argument('--budget',type=int,default=400);a=p.parse_args();torch.manual_seed(7);out=Path('results');out.mkdir(exist_ok=True);e,z,s=base.network(33);Y=base.ybus(33,e,z);model=GNN();opt=torch.optim.Adam(model.parameters(),lr=.002);data=list(samples(Y,s,a.train,7));val=list(samples(Y,s,20,8));pack=lambda d:tuple(torch.stack(x) for x in zip(*d));val=pack(val);hist=[]
    for ep in range(a.epochs):
        for ids in torch.randperm(len(data)).split(32):
            l=loss(model,pack([data[i] for i in ids]));opt.zero_grad();l.backward();opt.step()
        with torch.no_grad():hist.append(dict(epoch=ep+1,validation_loss=float(loss(model,val))))
    torch.save(model.state_dict(),out/'gnn.pt');pd.DataFrame(hist).to_csv(out/'training.csv',index=False);rng=np.random.default_rng(9);rows=[];logs=[]
    for i in range(a.tests):
        load=s*rng.uniform(.65,1.4);load[17]-=rng.uniform(0,1.2);ref,_,_=base.solve(Y,load,'NR')
        for mode in ['Fixed','Adaptive','GNN','Enhanced']:
            v,l,t=run(Y,load,model,mode,i,a.budget);rows.append(dict(test=i,method=mode,seconds=t,iterations=len(l),fallbacks=sum(r['fallback'] for r in l),evaluations=sum(r['evaluations'] for r in l),mismatch=max(abs((v*np.conj(Y@v)+load)[1:])),voltage_mae=np.mean(abs(abs(v)-abs(ref)))));logs.extend(dict(test=i,method=mode,**r) for r in l)
    df=pd.DataFrame(rows);df.to_csv(out/'summary.csv',index=False);pd.DataFrame(logs).to_csv(out/'iterations.csv',index=False);print(df.groupby('method').mean().to_string());plt.plot([r['epoch'] for r in hist],[r['validation_loss'] for r in hist]);plt.xlabel('Epoch');plt.ylabel('Validation normalized residual cost');plt.tight_layout();plt.savefig(out/'training.png',dpi=300)
if __name__=='__main__':main()
