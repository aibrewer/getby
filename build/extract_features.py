"""Compute style (+LM) features for the corpus. Style features for all docs; LM features for a
stratified subsample (CPU-bound). Writes build/feat_style.parquet and build/feat_lm.parquet."""
import sys, os, time
from paths import B, D, ENGINE
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import features, lm
from common import split_sentences
df = pd.read_parquet(B + '/corpus.parquet').reset_index(drop=True)
df['uid'] = df.index

mode = sys.argv[1] if len(sys.argv) > 1 else 'style'
if mode == 'style':
    t = time.time()
    rows = []
    for i, r in df.iterrows():
        f = features.style_features(r.text, split_sentences(r.text))
        f['uid'] = r.uid
        rows.append(f)
        if i % 5000 == 0:
            print(i, round(time.time() - t), flush=True)
    pd.DataFrame(rows).to_parquet(B + '/feat_style.parquet')
    print('style done', len(rows))
else:
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 9000
    # oversample academic/formal registers
    w = df.domain.isin(['academic', 'formal', 'encyclopedic', 'sci', 'news', 'xsum']).map({True: 3.0, False: 1.0})
    sub = df.sample(N, weights=w, random_state=11)
    out = B + '/feat_lm.parquet'
    done = set()
    rows = []
    if os.path.exists(out):
        prev = pd.read_parquet(out)
        rows = prev.to_dict('records')
        done = set(prev.uid)
    t = time.time()
    k = 0
    for _, r in sub.iterrows():
        if r.uid in done:
            continue
        f = lm.doc_features(r.text, split_sentences(r.text))
        f['uid'] = r.uid
        rows.append(f)
        k += 1
        if k % 250 == 0:
            pd.DataFrame(rows).to_parquet(out)
            print(len(rows), f'{(time.time() - t) / k:.2f}s/doc', flush=True)
    pd.DataFrame(rows).to_parquet(out)
    print('lm done', len(rows))
