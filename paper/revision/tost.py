import pandas as pd, numpy as np
from scipy import stats
r=pd.read_csv('results/listening_test/ratings.csv'); r=r[(r.listener!='L12')&(r['repeat']==0)]
m=r.groupby(['listener','system']).score.mean().unstack()
for a,b in [('f5','vits'),('f5','mms'),('vits','mms')]:
    d=(m[a]-m[b]).values; n=len(d); md=d.mean(); se=d.std(ddof=1)/np.sqrt(n); t90=stats.t.ppf(0.95,n-1)
    lo,hi=md-t90*se,md+t90*se
    res=[]
    for M in (0.3,0.5):
        p=max(stats.t.sf((md+M)/se,n-1), stats.t.cdf((md-M)/se,n-1))
        # power of TOST at true diff 0 with this sd
        sd=d.std(ddof=1); nc=M/(sd/np.sqrt(n)); tc=t90
        pw=max(0, 2*stats.nct.cdf(nc-0, n-1, 0)-1) if False else max(0, 1-2*stats.nct.sf(tc, n-1, nc)) 
        res.append(f"M={M}: p_TOST={p:.3f}")
    print(f"{a}-{b}: dMOS={md:+.2f}, 90% CI [{lo:+.2f},{hi:+.2f}], sd={d.std(ddof=1):.2f}; "+'; '.join(res))
