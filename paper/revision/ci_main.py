import csv, random, sys
sys.path.insert(0,'.')
from paper.combine_eval import boot_ci, boot_diff, rate
P='results/per_utterance/'
def load(f,ck):
    return {r['utt_id']:r for r in csv.DictReader(open(P+f+'.csv')) if r['checkpoint']==ck}
S={'rec':load('f5_30h','ground_truth'),'f5':load('f5_30h','model_last'),'v0':load('vits_30h_dp0','vits_800000_dp0'),
   'v8':load('vits_30h_dp0.8','vits_800000_dp0.8'),'mms':load('mms_tts','mms_uzb')}
utts=sorted(S['rec'])
for n,d in S.items():
    rr=[d[u] for u in utts]; o=[n]
    for k in ('char','word'):
        lo,hi=boot_ci(d,utts,k,random.Random(0)); o.append(f"{rate(rr,k):.2f} [{lo:.2f}, {hi:.2f}]")
    print(' | '.join(o))
for a,b in [('f5','rec'),('v0','rec'),('v0','f5'),('v8','v0'),('mms','f5'),('mms','v0')]:
    o=[f'{a}-{b}']
    for k in ('char','word'):
        r_=boot_diff(S[a],S[b],utts,k,random.Random(0)); o.append(' '.join(f'{x:+.2f}' for x in (r_ if isinstance(r_,tuple) else [r_])))
    print(' | '.join(o))
