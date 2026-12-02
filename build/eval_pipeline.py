"""End-to-end calibration check of scorer.grade() on held-out test documents (formal/academic)."""
import sys, json, random
from paths import B, D, ENGINE
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd, numpy as np
import scorer
from common import text_to_paras
N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
use_lm = '--no-lm' not in sys.argv
df = pd.read_parquet(B + '/corpus.parquet').reset_index(drop=True)
df['uid'] = df.index
te = df[df.uid.isin(pd.read_parquet(B + '/test_uids.parquet').uid)]
te = te[te.domain.isin(['academic', 'formal', 'sci', 'encyclopedic'])]
rows = []
for lab in (0, 1):
    for _, r in te[te.label == lab].sample(N, random_state=9).iterrows():
        res = scorer.grade(text_to_paras(r.text), use_lm=use_lm)
        if 'error' in res:
            continue
        rows.append(dict(label=lab, source=r.source, overall=res['overall'], doc=res['doc_prob'],
                         share=res['flagged_share'], **{f'f_{k}': v for k, v in res['families'].items()}))
d = pd.DataFrame(rows)
print(d.groupby('label')[['overall', 'doc', 'share'] + [c for c in d if c.startswith('f_')]].describe().T.round(3).to_string())
for t in (0.45, 0.6, 0.75):
    print(f'thr {t}: human flagged {(d[d.label == 0].overall >= t).mean():.2%}  AI caught {(d[d.label == 1].overall >= t).mean():.2%}')
print(d[(d.label == 0)].sort_values('overall', ascending=False).head(5).to_string())
