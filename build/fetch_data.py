"""Download the benchmark corpora used to calibrate GetBY (size-capped)."""
import os, sys, urllib.request
sys.stdout.reconfigure(encoding='utf-8')
from paths import D as ROOT
HF = 'https://huggingface.co/datasets/{}/resolve/main/{}'
CAP = 400 * 1024 * 1024  # skip files bigger than 400 MB

FILES = [
    ('gohumanize', 'gohumanize/gohumanize-open-humanizer-dataset', 'train.jsonl'),
    ('gohumanize', 'gohumanize/gohumanize-open-humanizer-dataset', 'test.jsonl'),
    ('hc3', 'Hello-SimpleAI/HC3', 'all.jsonl'),
    ('gpt_wiki_intro', 'aadityaubhat/GPT-wiki-intro', 'GPT-wiki-intro.csv.zip'),
    ('human_vs_machine', 'NicolaiSivesind/human-vs-machine', 'research-abstracts-labeled.csv'),
    ('hape', 'browndw/human-ai-parallel-corpus', 'text_data/hape-text_gpt-4o-2024-08-06.parquet'),
    ('hape', 'browndw/human-ai-parallel-corpus', 'text_data/hape-text_gpt-4o-mini-2024-07-18.parquet'),
    ('hape', 'browndw/human-ai-parallel-corpus', 'text_data/hape-text_human-chunk-1.parquet'),
    ('hape', 'browndw/human-ai-parallel-corpus', 'text_data/hape-text_human-chunk-2.parquet'),
    ('hape', 'browndw/human-ai-parallel-corpus', 'text_data/hape-text_llama-3-70B-Instruct.parquet'),
    ('mage', 'yaful/MAGE', 'test.csv'),
    ('dmitva', 'dmitva/human_ai_generated_text', 'model_training_dataset.csv'),
    ('artnitolog', 'artnitolog/llm-generated-texts', 'data/train-00000-of-00001.parquet'),
    ('ai_human_text', 'andythetechnerd03/AI-human-text', 'data/test-00000-of-00001.parquet'),
    ('detection_pile', 'artem9k/ai-text-detection-pile', 'data/train-00006-of-00007-3d8a471ba0cf1c8d.parquet'),
]
EXTRA = [('kobak_excess_vocab',
          'https://raw.githubusercontent.com/berenslab/llm-excess-vocab/main/results/excess_words.csv',
          'excess_words.csv')]

def size_of(url):
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'getby-builder'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get('Content-Length') or 0)

def get(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print('have', dest); return
    try:
        n = size_of(url)
    except Exception as e:
        n = 0
    if n > CAP:
        print(f'SKIP (too big {n/1e6:.0f} MB)', url); return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={'User-Agent': 'getby-builder'})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, 'wb') as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b)
    print(f'got {os.path.getsize(dest)/1e6:.1f} MB', dest)

for d, rid, fn in FILES:
    try:
        get(HF.format(rid, fn), os.path.join(ROOT, d, os.path.basename(fn)))
    except Exception as e:
        print('FAIL', rid, fn, e)
for d, url, fn in EXTRA:
    get(url, os.path.join(ROOT, d, fn))
