"""Median feature values for human vs AI text in formal/academic registers -> engine/data/reference_ranges.json"""
import sys, json, os
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
from paths import B, D, ENGINE
df = pd.read_parquet(B + '/corpus.parquet').reset_index(drop=True)
df['uid'] = df.index
df = df.merge(pd.read_parquet(B + '/feat_style.parquet'), on='uid')
if os.path.exists(B + '/feat_lm.parquet'):
    df = df.merge(pd.read_parquet(B + '/feat_lm.parquet'), on='uid', how='left')
acad = df[df.domain.isin(['academic', 'formal', 'sci', 'encyclopedic'])]
out = {}
for c in acad.columns:
    if c in ('text', 'label', 'source', 'domain', 'split', 'uid'):
        continue
    g = acad.groupby('label')[c].median()
    if len(g) == 2 and abs(g[0] - g[1]) < 1e-9:
        g = acad.groupby('label')[c].mean()  # medians tie (e.g. both 0): fall back to means
    if len(g) == 2:
        out[c] = dict(human=float(g[0]), ai=float(g[1]))
with open(os.path.join(ENGINE, 'data', 'reference_ranges.json'), 'w') as f:
    json.dump(out, f, indent=1)
for k in ['sent_len_cv', 'sig_words', 'ai_lex', 'trans_start', 'contractions', 'lm_ppl', 'lm_sent_ppl_cv', 'lm_top10', 'lm_bino', 't_participle_tail', 'mattr']:
    print(k, out.get(k))
