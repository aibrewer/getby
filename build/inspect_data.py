import sys, json, zipfile, io
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
from paths import B, D, ENGINE
def show(name, df):
    print('=====', name, df.shape); print(df.dtypes.to_string())
    for c in df.columns:
        v = df[c].iloc[0]
        print(f'  {c}: {str(v)[:160]!r}')
    for c in df.columns:
        try:
            if df[c].nunique() < 30:
                print('  counts', c, df[c].value_counts().head(12).to_dict())
        except TypeError:
            pass
with open(D + '/hc3/all.jsonl', encoding='utf-8') as f:
    show('hc3', pd.DataFrame([json.loads(l) for _, l in zip(range(50), f)]))
with zipfile.ZipFile(D + '/gpt_wiki_intro/GPT-wiki-intro.csv.zip') as z:
    show('wiki', pd.read_csv(z.open(z.namelist()[0]), nrows=50))
for n in ['hape-text_gpt-4o-2024-08-06', 'hape-text_human-chunk-1']:
    show(n, pd.read_parquet(D + rf'\hape\{n}.parquet'))
show('mage', pd.read_csv(D + '/mage/test.csv'))
show('artnitolog', pd.read_parquet(D + '/artnitolog/train-00000-of-00001.parquet'))
show('ai_human', pd.read_parquet(D + '/ai_human_text/test-00000-of-00001.parquet'))
show('pile', pd.read_parquet(D + '/detection_pile/train-00006-of-00007-3d8a471ba0cf1c8d.parquet'))
