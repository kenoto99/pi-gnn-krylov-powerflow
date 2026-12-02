from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
from matplotlib.patches import FancyBboxPatch
p.rcParams.update({'font.size':9,'font.family':'serif','font.serif':['Nimbus Roman','Times New Roman','Liberation Serif'],'mathtext.fontset':'cm','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'legend.fontsize':8,'lines.linewidth':1.3})
F=Path('figures'); F.mkdir(exist_ok=True)
def save(f,name):
 f.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.04);p.close(f)
def chart(w=3.45,h=2.3):return p.subplots(figsize=(w,h),layout='constrained')
H=pd.read_csv('data/hourly.csv'); V=pd.read_csv('data/voltage.csv'); I=pd.read_csv('data/iterations.csv'); T=pd.read_csv('data/training.csv'); A=pd.read_csv('data/adaptive_matched.csv'); N=pd.read_csv('data/noise.csv'); G=pd.read_csv('data/aggregate.csv')
assert len(H)==864 and H.converged.all()
for n in (33,69):
 h=H[(H.buses==n)&(H.method=='NR')]; s=h[h.scenario=='S4']; f,a=chart()
 for c,g in h.groupby('scenario'):a.plot(g.hour,g.min_v,label=c,ls='--' if c in ['S5','S6'] else '-')
 a.axhline(.95,color='black',ls=':',label='0.95 pu');a.set(xlabel='Hour',ylabel='Minimum voltage (pu)',xticks=range(0,24,4));a.legend(ncol=2);save(f,f'voltage_{n}')
 f,a=chart(3.45,2.55); z=V[(V.buses==n)&(V.method=='NR')&(V.scenario=='S4')].pivot(index='bus',columns='hour',values='voltage'); im=a.imshow(z,aspect='auto',origin='lower',extent=[-.5,23.5,.5,n+.5],vmin=.88,vmax=1.02,cmap='viridis');a.set(xlabel='Hour',ylabel='Bus',xticks=range(0,24,4));a.grid(False);f.colorbar(im,ax=a,label='Voltage (pu)');save(f,f'heatmap_{n}')
 f,a=chart(); methods=['Classical','Neural','Classical_optimized','Quantum_refined','Adaptive'];g=A[A.buses==n];a.boxplot([g[g.method==m].residual for m in methods],tick_labels=['Krylov','Neural','C-opt','Q-opt','Adaptive'],showmeans=True);a.set(ylabel='Full relative residual');a.tick_params(axis='x',rotation=20);save(f,f'residual_{n}')
 if n==33:
  f,a=chart();
  for c,l in [('pv_mw','PV'),('bess_mw','BESS'),('v2g_mw','V2G')]:a.step(s.hour,s[c],where='post',label=l)
  a.set(xlabel='Hour',ylabel='Power (MW)',xticks=range(0,24,4));a.legend();save(f,'dispatch_33')
  f,a=chart();a.step(s.hour,s.soc*100,where='post',label='BESS');a.step(s.hour,s.ev_soc*100,where='post',label='EV');a.axhline(10,ls=':',color='gray');a.axhline(25,ls='--',color='gray');a.set(xlabel='Hour (end-of-step SOC)',ylabel='SOC (%)',xticks=range(0,24,4));a.legend();save(f,'soc_33')
f,a=chart();
for m,g in T.groupby('model'):a.plot(g.epoch,g['mean'],label=m)
a.set(xlabel='Epoch',ylabel='Balanced validation loss');a.legend();save(f,'training')
f,a=chart(); x=np.arange(3); methods=['NR','Classical','Adaptive'];
for j,n in enumerate([33,69]):a.bar(x+(j-.5)*.34,[1000*G[(G.buses==n)&(G.method==m)].seconds.iloc[0] for m in methods],.34,label=f'{n}-bus',hatch=['','//'][j])
a.set(xticks=x,xticklabels=['NR','Classical\nexpansion','Adaptive\nexpansion'],ylabel='Mean time (ms/hour)');a.legend();save(f,'runtime')
f,a=chart(); g=I[I.method=='Adaptive']; x=np.arange(2); calls=[(g[g.buses==n].quantum_evals>0).mean()*100 for n in [33,69]];a.bar(x,calls,label='Quantum invoked');a.bar(x,100-np.array(calls),bottom=calls,label='Not invoked',hatch='//');a.set(xticks=x,xticklabels=['33-bus','69-bus'],ylabel='Newton updates (%)',ylim=(0,100));a.legend(loc='upper center');save(f,'invocation')
f,a=chart(3.45,2.5);g=N[(N.dimension==8)&(N.buses==33)];
for m in ['Amplitude','Depolarizing','Phase']:
 k=g[g.noise==m];a.plot(k.p,k.residual,marker='o',label=m)
a.axhline(g[g.noise=='Classical'].residual.iloc[0],color='black',ls='--',label='Classical');a.set(xlabel='Local channel parameter',ylabel='Full relative residual');a.legend();save(f,'noise_33')
def diagram(name,labels):
 f,a=p.subplots(figsize=(3.45,len(labels)*.76));f.subplots_adjust(left=.02,right=.98,bottom=.015,top=.985);a.set(xlim=(0,1),ylim=(0,len(labels)));a.axis('off')
 checks=[]
 for i,l in enumerate(labels):
  y=len(labels)-i-.86; box=FancyBboxPatch((.055,y),.89,.72,boxstyle='round,pad=.012',facecolor='#edf2f6',edgecolor='#354b60',linewidth=.8);a.add_patch(box)
  t=a.text(.5,y+.36,l,ha='center',va='center',fontsize=9,linespacing=1.15);checks.append((box,t))
  if i<len(labels)-1:a.annotate('',(.5,y-.27),(.5,y-.015),arrowprops={'arrowstyle':'->','lw':.8,'shrinkA':0,'shrinkB':0})
 f.canvas.draw();r=f.canvas.get_renderer()
 for box,t in checks:
  bb=box.get_window_extent(r);tb=t.get_window_extent(r)
  assert bb.x0+3<tb.x0 and tb.x1<bb.x1-3 and bb.y0+3<tb.y0 and tb.y1<bb.y1-3,(name,t.get_text())
 save(f,name)
diagram('architecture',['33/69-bus network\nHourly PQ injections','AC mismatch and\nNewton Jacobian','Adaptive Schur reduction\n(16 variables)','GNN prediction: classical vector\nor quantum circuit angles','Projected residual refinement\nand conditional selection','Rank-filtered\nKrylov subspace expansion','Full residual verification\nand Newton backtracking'])
diagram('gnn',['Bus features: 6 per node\nNormalized adjacency','Encoder: 6 to 32\nTanh activation','Three message-passing layers\n64 to 32 features','Mean pooling (32) + matrix (256)\n+ right-hand side (16)','Dense head\n304 to 64 to 16','Separate trained models:\nvector or circuit angles'])
diagram('flowchart',['Refine classical direction\nand compute $\\epsilon_C$','If $\\epsilon_C$ exceeds gate:\nrefine quantum direction','Select quantum only if\n$\\epsilon_Q+0.01<\\epsilon_C$','For $m=8,\\ldots,16$:\nsolve projected least squares','Accept correction if full\nrelative residual is at most 0.05','If no dimension passes:\nuse direct Newton solve','Backtrack; update or stop'])
f,a=p.subplots(figsize=(7.1,2.05));a.axis('off');a.set(xlim=(-.9,14.6),ylim=(-.65,3.65))
for q in range(4):
 y=3-q;a.plot([-.2,14.3],[y,y],color='black',lw=.8);a.text(-.3,y,f'$q_{q}$',ha='right',va='center')
 for l in range(4):
  x=4*l;a.add_patch(FancyBboxPatch((x-.28,y-.23),.56,.46,boxstyle='square,pad=.03',facecolor='white',edgecolor='black'));a.text(x,y,rf'$R_y$',ha='center',va='center',fontsize=8);a.text(x,y+.32,rf'$\theta_{{{4*l+q}}}$',ha='center',fontsize=7)
for l in range(3):
 for q in range(3):
  x=4*l+q+1;y=3-q;a.plot([x,x],[y,y-1],color='black',lw=.8);a.plot(x,y,'ko',ms=3);a.plot(x,y-1,'o',mfc='white',mec='black',ms=9);a.plot(x,y-1,'k+',ms=7)
save(f,'circuit')
