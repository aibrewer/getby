"""Mine AI-vs-human marker n-grams (Monroe et al. 2008 log-odds with informative Dirichlet prior)
and merge them with published lists (Kobak 2025 excess vocab, Liang 2024, Wikipedia Signs of AI writing).
Output: engine/data/lexicon.json
"""
import os, sys, re, json, math, collections
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
from paths import B, D, ENGINE
OUT = os.path.join(ENGINE, 'data', 'lexicon.json')
df = pd.read_parquet(B + '/corpus.parquet')
# Prefer formal/academic registers for marker mining (where the user's text lives)
formal = df[df.domain.isin(['academic', 'formal', 'encyclopedic', 'sci', 'news', 'qa_wiki_csai', 'qa_medicine',
                            'qa_finance', 'qa_open_qa', 'spok', 'blog', 'xsum', 'tvm'])]
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")

def grams(t):
    w = TOK.findall(t.lower())
    for x in w:
        yield x
    for a, b in zip(w, w[1:]):
        yield a + ' ' + b
    for a, b, c in zip(w, w[1:], w[2:]):
        yield a + ' ' + b + ' ' + c

def counts(texts):
    c = collections.Counter()
    for t in texts:
        c.update(set(grams(t)))  # document frequency (robust to repetition)
    return c

ai = counts(formal[formal.label == 1].text)
hu = counts(formal[formal.label == 0].text)
n_ai = (formal.label == 1).sum(); n_hu = (formal.label == 0).sum()
prior = ai + hu
a0 = sum(prior.values())
alpha = 0.01
res = []
for g, p in prior.items():
    if p < 25:
        continue
    y1, y0 = ai[g], hu[g]
    ag = alpha * p
    # document-level log-odds
    l1 = math.log((y1 + ag) / (n_ai - y1 + ag * 50))
    l0 = math.log((y0 + ag) / (n_hu - y0 + ag * 50))
    d = l1 - l0
    var = 1 / (y1 + ag) + 1 / (y0 + ag)
    z = d / math.sqrt(var)
    res.append((g, z, d, y1 / n_ai, y0 / n_hu))
res.sort(key=lambda r: -r[1])
ai_markers = [r for r in res if r[1] > 6 and r[2] > 0.5][:1500]
hu_markers = [r for r in res[::-1] if r[1] < -6 and r[2] < -0.5][:1500]
print('TOP AI:', [r[0] for r in ai_markers[:120]])
print('TOP HUMAN:', [r[0] for r in hu_markers[:120]])

# Published lists ---------------------------------------------------------
kob = pd.read_csv(os.path.join(D, 'kobak_excess_vocab', 'excess_words.csv'))
kobak_style = sorted(kob[kob['type'].astype(str).str.contains('style')].word.astype(str).str.lower())
liang = ['realm', 'intricate', 'showcasing', 'pivotal', 'commendable', 'innovative', 'meticulous', 'notable',
         'versatile', 'noteworthy', 'invaluable', 'potent', 'ingenious', 'cogent', 'tangible', 'profound',
         'methodical', 'laudable', 'lucid', 'appreciable', 'fascinating', 'adaptable', 'admirable', 'refreshing',
         'proficient', 'meticulously', 'intricacies']
wiki = ['additionally', 'align with', 'boasts', 'bolstered', 'crucial', 'deep dive', 'delve', 'emphasizing',
        'enduring', 'enhance', 'fostering', 'garner', 'highlight', 'interplay', 'intricate', 'intricacies',
        'landscape', 'meticulous', 'meticulously', 'pivotal', 'robust', 'showcase', 'tapestry', 'testament',
        'underscore', 'valuable', 'vibrant', 'stands as', 'serves as', 'is a testament', 'a crucial role',
        'a pivotal role', 'a vital role', 'a significant role', 'a key role', 'reflects broader', 'setting the stage',
        'evolving landscape', 'focal point', 'indelible mark', 'deeply rooted', 'valuable insights', 'resonate with',
        'in connection with', 'experts argue', 'despite these challenges', 'future outlook', 'shaping the',
        'marking a', 'represents a shift', 'key turning point', 'contributing to the', 'it is important to note',
        'it is worth noting', 'in today\'s', 'ever-evolving', 'navigate the complexities', 'plays a crucial role',
        'in conclusion', 'in summary', 'overall,', 'furthermore', 'moreover', 'a nuanced understanding',
        'multifaceted', 'holistic', 'paramount', 'seamless', 'leverage', 'harness', 'embark', 'unlock',
        'game-changer', 'cutting-edge', 'at the forefront', 'a myriad of', 'plethora', 'nestled', 'beacon']
lex = dict(
    mined_ai=[dict(g=r[0], z=round(r[1], 2), lor=round(r[2], 3), p_ai=round(r[3], 4), p_hu=round(r[4], 4)) for r in ai_markers],
    mined_human=[dict(g=r[0], z=round(r[1], 2), lor=round(r[2], 3), p_ai=round(r[3], 4), p_hu=round(r[4], 4)) for r in hu_markers],
    kobak_style=kobak_style, liang=liang, wikipedia=wiki,
    sources=dict(
        mined='Log-odds w/ informative Dirichlet prior over 7 corpora (gohumanize, HAP-E, artnitolog, HC3, GPT-wiki-intro, MAGE, detection pile), formal registers',
        kobak='Kobak et al. 2025, Science Advances 11(27): excess style words in PubMed abstracts 2024',
        liang='Liang et al. 2024 arXiv 2403.07183 / 2404.01268: over-represented adjectives in LLM-modified reviews/papers',
        wikipedia='Wikipedia:Signs of AI writing (words to watch)'))
import os
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(lex, f, ensure_ascii=False, indent=0)
print('wrote', OUT, len(ai_markers), len(hu_markers))
