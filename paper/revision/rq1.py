import pandas as pd, numpy as np, sys
P='results/per_utterance/'
def load(f,ck):
    d=pd.read_csv(P+f+'.csv'); return d[d.checkpoint==ck].set_index('utt_id').sort_index()
B=10000; idx=np.random.default_rng(0).integers(0,200,(B,200))
for s,ref,ck in [('f5','f5_30h','model_200000'),('vits','size_vits_30h','vits_200000_dp0')]:
    r=load(ref,ck)
    for h in ['1h','2p5h','5h','10h','20h']:
        d=load(f'size_{s}_{h}',ck); assert (d.index==r.index).all()
        out=[]
        for k in ['char','word']:
            e1,n=d[k+'_err'].values,d[k+'_len'].values; e0=r[k+'_err'].values
            diff=100*(e1.sum()-e0.sum())/n.sum()
            bs=100*(e1[idx].sum(1)-e0[idx].sum(1))/n[idx].sum(1)
            lo,hi=np.percentile(bs,[2.5,97.5]); out.append(f"{k[0].upper()}ER {diff:+.2f} [{lo:+.2f},{hi:+.2f}]")
        print(s,h,' | '.join(out))
