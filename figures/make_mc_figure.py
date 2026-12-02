import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).resolve().parent.parent
s=pd.read_csv(p/'data/monte_carlo/paired.csv').sort_values('gate',ascending=False)
plt.rcParams.update({'font.family':'serif','font.size':8,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.35,1.65))
y=range(len(s)); m=s.mean_difference_ms
ax.errorbar(m,y,xerr=[m-s.lo,s.hi-m],fmt='o',capsize=3,color='black'); ax.axvline(0,color='gray',linestyle='--',linewidth=.8); ax.set_yticks(list(y),[f'{g:.3f}' for g in s.gate]); ax.invert_yaxis(); ax.set_ylabel('Residual gate'); ax.set_xlabel('Hybrid minus classical runtime (ms)'); ax.grid(axis='x',alpha=.2); fig.tight_layout(pad=.5); fig.savefig(p/'figures/mc_paired.pdf'); plt.close(fig)
