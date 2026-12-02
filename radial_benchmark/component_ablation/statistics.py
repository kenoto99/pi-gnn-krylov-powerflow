import pandas as pd,numpy as np
from scipy.stats import wilcoxon
from pathlib import Path
p=Path(__file__).parent
d=pd.read_csv(p/'ablation.csv');assert len(d)==117 and not d.duplicated(['branch','repeat','method']).any() and d.converged.all()
a=d.groupby(['branch','method']).seconds.median().unstack()*1000
rng=np.random.default_rng(20261202); rows=[]
for m in ['BudgetKrylov','BudgetOptimized']:
 x=(a.BudgetHybrid-a[m]).values; boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
 rows.append(dict(control=m,n=len(x),mean_difference_ms=x.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),p=wilcoxon(x,method='exact').pvalue,hybrid_slower=sum(x>0)))
r=pd.DataFrame(rows);r['p_bonferroni']=np.minimum(1,r.p*2);r.to_csv(p/'paired_statistics.csv',index=False);a.to_csv(p/'branch_median_ms.csv');print(r.to_string(index=False));print(d.groupby('method').agg(max_mismatch=('mismatch','max'),max_residual=('max_linear_residual','max')))
