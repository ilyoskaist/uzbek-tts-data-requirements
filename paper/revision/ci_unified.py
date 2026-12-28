# Har model uchun alohida random.Random(0), B=2000 — seed_repeats.py bilan bir xil usul.
import csv, random, sys
sys.path.insert(0,'.')
from paper.combine_eval import boot_ci, boot_diff, rate
P='results/per_utterance/'
def load(f,ck):
    d={}
    for r in csv.DictReader(open(P+f+'.csv')):
        if r['checkpoint']==ck: d[r['utt_id']]=r
    return d
for h in ['1h','2p5h','5h','10h','20h','30h']:
    f5=load('f5_30h' if h=='30h' else f'size_f5_{h}','model_200000'); vi=load(f'size_vits_{h}','vits_200000_dp0')
    utts=sorted(f5); out=[h]
    for d in (f5,vi):
        rr=[d[u] for u in utts]
        for k in ('char','word'):
            lo,hi=boot_ci(d,utts,k,random.Random(0)); out.append(f"{rate(rr,k):.2f} [{lo:.2f}, {hi:.2f}]")
    r_=boot_diff(vi,f5,utts,"word",random.Random(0)); lo,hi=r_[-2],r_[-1]
    out.append(f"{rate([vi[u] for u in utts],'word')-rate([f5[u] for u in utts],'word'):+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print(' | '.join(out))
