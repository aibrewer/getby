"""Language-model signals used by commercial detectors, reproduced with small open models.

- Perplexity & burstiness (GPTZero-classic, ZeroGPT, Liang et al. 2023 used GPT-2 perplexity)
- GLTR token-rank buckets (Gehrmann et al. 2019): share of tokens in the model's top-10/100/1000
- Binoculars (Hans et al. 2024): log-perplexity / cross-perplexity between observer & performer
- Meaning preservation: MiniLM sentence-embedding cosine (aihumanizerbenchmark uses embedding cosine)

Everything degrades gracefully when torch/transformers are not installed (available() -> False).
"""
import os, math, functools
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

OBSERVER = 'gpt2'
PERFORMER = 'distilgpt2'
EMBEDDER = 'sentence-transformers/all-MiniLM-L6-v2'
MAX_TOK = 320


@functools.lru_cache(None)
def available():
    try:
        import torch, transformers  # noqa
        return True
    except Exception:
        return False


@functools.lru_cache(None)
def _models():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    tok = AutoTokenizer.from_pretrained(OBSERVER)
    obs = AutoModelForCausalLM.from_pretrained(OBSERVER).eval()
    perf = AutoModelForCausalLM.from_pretrained(PERFORMER).eval()
    return tok, obs, perf


def token_stats(text):
    """Per-token stats for one text: list of (char_start, char_end, nll, rank, xent)."""
    import torch
    tok, obs, perf = _models()
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=1024)
    ids = enc['input_ids']
    offs = enc['offset_mapping']
    out = []
    # slide in windows of 512 with full context per window
    W = 512
    for start in range(0, len(ids), W - 1):
        chunk = [tok.bos_token_id] + ids[start:start + W - 1]
        x = torch.tensor([chunk])
        with torch.no_grad():
            lo = obs(x).logits[0, :-1].float()
            lp = perf(x).logits[0, :-1].float()
        tgt = x[0, 1:]
        logp_o = torch.log_softmax(lo, -1)
        nll = -logp_o.gather(1, tgt[:, None])[:, 0]
        tgt_logit = lo.gather(1, tgt[:, None])
        rank = (lo > tgt_logit).sum(1) + 1
        p_perf = torch.softmax(lp, -1)
        xent = -(p_perf * logp_o).sum(-1)  # cross-perplexity term (Binoculars)
        for j in range(len(tgt)):
            k = start + j
            if k >= len(ids):
                break
            out.append((offs[k][0], offs[k][1], float(nll[j]), int(rank[j]), float(xent[j])))
        if start + W - 1 >= len(ids):
            break
    return out


def summarize(stats):
    if not stats:
        return dict(lm_ppl=0, lm_nll_std=0, lm_top10=0, lm_top100=0, lm_top1000=0, lm_bino=0)
    n = len(stats)
    nll = [s[2] for s in stats]
    mean = sum(nll) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in nll) / n)
    xent = sum(s[4] for s in stats) / n
    return dict(
        lm_ppl=math.exp(min(mean, 20)),
        lm_nll_mean=mean,
        lm_nll_std=sd,
        lm_top10=sum(s[3] <= 10 for s in stats) / n,
        lm_top100=sum(s[3] <= 100 for s in stats) / n,
        lm_top1000=sum(s[3] <= 1000 for s in stats) / n,
        lm_bino=mean / max(xent, 1e-6),
    )


CHUNK_WORDS = 220


def chunked_features(sentences):
    """Average doc_features over ~220-word chunks of whole sentences (same unit the model was trained on)."""
    chunks, cur, n = [], [], 0
    for s in sentences:
        cur.append(s); n += len(s.split())
        if n >= CHUNK_WORDS:
            chunks.append(cur); cur, n = [], 0
    if cur:
        if chunks and n < 80:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)
    feats = [doc_features(' '.join(c), c) for c in chunks[:12]]
    keys = feats[0].keys()
    return {k: sum(f[k] for f in feats) / len(feats) for k in keys}


def doc_features(text, sentences=None):
    """Document LM features + per-sentence perplexity spread (GPTZero 'burstiness')."""
    words = text.split()
    if len(words) > CHUNK_WORDS + 60:
        text = ' '.join(words[:CHUNK_WORDS + 60])
        if sentences:
            keep, n = [], 0
            for s in sentences:
                n += len(s.split())
                if n > CHUNK_WORDS + 60:
                    break
                keep.append(s)
            sentences = keep
    st = token_stats(text)
    f = summarize(st)
    if sentences:
        sp = sentence_ppl(text, sentences, st)
        vals = [math.log(v) for v in sp if v > 0]
        if len(vals) >= 2:
            m = sum(vals) / len(vals)
            f['lm_sent_ppl_cv'] = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) / max(m, 1e-6)
            f['lm_sent_ppl_min'] = min(vals)
        else:
            f['lm_sent_ppl_cv'] = 0.0
            f['lm_sent_ppl_min'] = vals[0] if vals else 0.0
    return f


def sentence_ppl(text, sentences, stats=None):
    """Perplexity of each sentence, computed in document context."""
    stats = stats if stats is not None else token_stats(text)
    spans, pos = [], 0
    for s in sentences:
        i = text.find(s[:30], pos)
        if i < 0:
            i = pos
        spans.append((i, i + len(s)))
        pos = i + len(s)
    out = []
    for a, b in spans:
        v = [t[2] for t in stats if t[0] >= a and t[1] <= b + 1]
        out.append(math.exp(min(sum(v) / len(v), 20)) if v else 0.0)
    return out


def sentence_details(text, sentences, stats=None):
    """Per-sentence dict of perplexity, GLTR top-10 share and Binoculars ratio."""
    stats = stats if stats is not None else token_stats(text)
    spans, pos = [], 0
    for s in sentences:
        i = text.find(s[:30], pos)
        if i < 0:
            i = pos
        spans.append((i, i + len(s)))
        pos = i + len(s)
    out = []
    for a, b in spans:
        v = [t for t in stats if t[0] >= a and t[1] <= b + 1]
        out.append(summarize(v))
    return out


# ---------------------------------------------------------------- meaning preservation
@functools.lru_cache(None)
def _embedder():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(EMBEDDER)
    m = AutoModel.from_pretrained(EMBEDDER).eval()
    return tok, m


def embed(texts):
    import torch
    tok, m = _embedder()
    vecs = []
    for t in texts:
        enc = tok(t, return_tensors='pt', truncation=True, max_length=256)
        with torch.no_grad():
            h = m(**enc).last_hidden_state[0]
        v = h.mean(0)
        vecs.append(v / v.norm())
    return vecs


def similarity(a, b):
    """Mean paragraph-level cosine similarity between two texts (lists of paragraphs accepted)."""
    if isinstance(a, str):
        a, b = [a], [b]
    va, vb = embed(a), embed(b)
    sims = [float((x * y).sum()) for x, y in zip(va, vb)]
    return sum(sims) / len(sims)


# MiniLM calibration (measured on 150 gohumanize fact-preserving paraphrase pairs):
#   paraphrase cosine percentiles 5/10/25/50/75 = 0.75/0.78/0.85/0.90/0.93; unrelated pairs median 0.16.
# The benchmark rescales text-embedding-3-large cosine 0.75->0, 1.0->1 and penalizes < 0.85. MiniLM is stricter,
# so we map MiniLM 0.65->0 and 0.92->1, warn below 0.80 and count drift below 0.72 (about the 3rd percentile).
MEANING_WARN = 0.80
MEANING_DRIFT = 0.72


def benchmark_meaning(cos):
    return max(0.0, min(1.0, (cos - 0.65) / 0.27))
