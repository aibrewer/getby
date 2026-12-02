"""Assemble a balanced human-vs-AI corpus from the downloaded sources.
label: 1 = AI, 0 = human. Output: build/corpus.parquet
"""
import os
import sys, json, zipfile, ast, random, re
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
from paths import B, D, ENGINE
from common import normalize
random.seed(7)
OUT = os.path.join(B, 'corpus.parquet')
rows = []

def add(text, label, source, domain, split='train'):
    if not isinstance(text, str):
        return
    t = normalize(re.sub(r'\s+', ' ', text).strip())
    if sum(c.isupper() for c in t) / max(1, len(t)) < 0.004 or len(re.findall(r'[.!?]', t)) < 2:
        return  # lower-cased / unpunctuated sources distort sentence-level features
    n = len(t.split())
    if n < 40:
        return
    words = t.split()
    if n > 450:  # cap length so long docs don't dominate
        t = ' '.join(words[:450])
    rows.append(dict(text=t, label=label, source=source, domain=domain, split=split))

def cap(lst, k):
    random.shuffle(lst)
    return lst[:k]

# 1. gohumanize (paired; input = AI rewrite, output = human original)
for split in ['train', 'test']:
    with open(D + f'/gohumanize/{split}.jsonl', encoding='utf-8') as f:
        for l in f:
            r = json.loads(l)
            dom = 'formal' if r['category'] in ('modern', 'nonfiction') else 'fiction'
            add(r['input'], 1, 'gohumanize', dom, split)
            add(r['output'], 0, 'gohumanize', dom, split)

# 2. HAP-E human/AI parallel corpus (academic first)
h = pd.read_parquet(D + '/hape/hape-text_human-chunk-1.parquet')
h['base'] = h.doc_id.str.split('@').str[0]
h2 = pd.read_parquet(D + '/hape/hape-text_human-chunk-2.parquet')
h2['base'] = h2.doc_id.str.split('@').str[0]
for fn in ['hape-text_gpt-4o-2024-08-06', 'hape-text_gpt-4o-mini-2024-07-18', 'hape-text_llama-3-70B-Instruct']:
    a = pd.read_parquet(D + rf'\hape\{fn}.parquet')
    a['base'] = a.doc_id.str.split('@').str[0]
    a = a[a.base.isin(h.base)]
    g = a.base.str.split('_').str[0]
    lim = {k: (900 if k == 'acad' else 450) for k in g.unique()}
    for _, r in a[[i < lim[k] for i, k in zip(a.groupby(g).cumcount(), g)]].iterrows():
        dom = 'academic' if r.base.startswith('acad') else r.base.split('_')[0]
        add(r.text, 1, 'hape', dom)
for hh in (h, h2):
    g = hh.base.str.split('_').str[0]
    lim = {k: (1400 if k == 'acad' else 700) for k in g.unique()}
    for _, r in hh[[i < lim[k] for i, k in zip(hh.groupby(g).cumcount(), g)]].iterrows():
        dom = 'academic' if r.base.startswith('acad') else r.base.split('_')[0]
        add(r.text, 0, 'hape', dom)

# 3. artnitolog: human + 7 LLMs on essays / news / stories
a = pd.read_parquet(D + '/artnitolog/train-00000-of-00001.parquet')
models = [c for c in a.columns if c not in ('dataset_name', 'id', 'prompt', 'human')]
for _, r in a.iterrows():
    dom = {'essay': 'academic', 'reuters': 'news', 'wp': 'fiction'}[r.dataset_name]
    add(r.human, 0, 'artnitolog', dom)
    for m in random.sample(models, 2):
        add(r[m], 1, 'artnitolog', dom)

# 4. HC3 (reddit_eli5, open_qa, wiki_csai, medicine, finance)
hc = []
with open(D + '/hc3/all.jsonl', encoding='utf-8') as f:
    for l in f:
        hc.append(json.loads(l))
for r in cap(hc, 3500):
    for t in r['human_answers'][:1]:
        add(t, 0, 'hc3', 'qa_' + r['source'])
    for t in r['chatgpt_answers'][:1]:
        add(t, 1, 'hc3', 'qa_' + r['source'])

# 5. GPT-wiki-intro (Curie) - small sample, encyclopedic register
with zipfile.ZipFile(D + '/gpt_wiki_intro/GPT-wiki-intro.csv.zip') as z:
    w = pd.read_csv(z.open(z.namelist()[0]), usecols=['wiki_intro', 'generated_intro']).sample(1500, random_state=1)
for _, r in w.iterrows():
    add(r.wiki_intro, 0, 'gpt_wiki_intro', 'encyclopedic')
    add(r.generated_intro, 1, 'gpt_wiki_intro', 'encyclopedic')

# 6. MAGE test (label 1 = human in MAGE)
m = pd.read_csv(D + '/mage/test.csv')
for lab in (0, 1):
    s = m[m.label == lab].sample(3000, random_state=2)
    for _, r in s.iterrows():
        dom = str(r.src).split('_')[0]
        add(r.text, 0 if lab == 1 else 1, 'mage', dom)

# 7. Student essays (DAIGT-style)
e = pd.read_parquet(D + '/ai_human_text/test-00000-of-00001.parquet')
for g in (0, 1):
    for t in e[e.generated == g].text.sample(3000, random_state=3):
        add(t, int(g), 'student_essays', 'academic')

# 8. AI text detection pile (AI-only shard) - modest sample of extra AI news/web prose
p = pd.read_parquet(D + '/detection_pile/train-00006-of-00007-3d8a471ba0cf1c8d.parquet').sample(1500, random_state=4)
for t in p.text:
    add(t, 1, 'detection_pile', 'web')

df = pd.DataFrame(rows).drop_duplicates('text')
df.to_parquet(OUT)
print(df.shape)
print(df.groupby(['source', 'label']).size().unstack())
print(df.groupby('domain').label.agg(['mean', 'size']).sort_values('size', ascending=False).head(20))
