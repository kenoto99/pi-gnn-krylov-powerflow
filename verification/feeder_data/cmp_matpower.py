import sys,re,os,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,sys.argv[1]); import base, feeder69
def parse(fn):
    t=open(os.path.join(HERE,fn)).read(); out={}
    for name in ['bus','branch','baseMVA']:
        if name=='baseMVA': out[name]=float(re.search(r'mpc.baseMVA\s*=\s*([\d.]+)',t).group(1)); continue
        m=re.search(r'mpc\.%s\s*=\s*\[(.*?)\];'%name,t,re.S).group(1)
        rows=[l.split('%')[0].replace(';','').split() for l in m.strip().split('\n')]
        out[name]=np.array([[float(x) for x in r] for r in rows if r])
    out['txt']=t; return out
for fn,(e,z,s) in [('case33bw.m',base.network(33)),('case69.m',feeder69.network())]:
    d=parse(fn); br=d['branch']; bus=d['bus']; n=len(bus)
    # MATPOWER branch r,x in pu on baseMVA and Vbase (12.66 kV); code z in pu on 1 MVA
    zm={ (int(min(a,b))-1,int(max(a,b))-1): complex(r,x) for a,b,r,x in br[:,:4] if True}
    status=br[:,10] if br.shape[1]>10 else np.ones(len(br))
    zc={(min(a,b),max(a,b)):v for (a,b),v in zip(e,z)}
    common=set(zm)&set(zc); onlyM=set(zm)-set(zc); onlyC=set(zc)-set(zm)
    # convert: matpower pu (baseMVA) -> 1MVA pu: z_1 = z_mp * (1/baseMVA)
    rel=max(abs(zm[k]-zc[k]*12.66**2)/abs(zm[k]) for k in common); worst=sorted(common,key=lambda k:-abs(zm[k]-zc[k]*12.66**2)/abs(zm[k]))[:3]; print('  worst',[(k,zm[k],zc[k]*12.66**2) for k in worst])
    pd_=(bus[:,2]+1j*bus[:,3]); 
    print(fn,'baseMVA',d['baseMVA'],'branches M/C',len(zm),len(zc),'onlyM',sorted(onlyM),'onlyC',sorted(onlyC),'inactive',int((status==0).sum()))
    print('  max rel z diff (ohm):',rel)
    dl=abs(pd_/1000-s); print('  max load diff (MW):',dl.max(),'at bus',dl.argmax()+1, 'total MATPOWER kW',pd_.sum(),'code kW',s.sum()*1000)
