"""GetBY scoring engine: document + sentence AI-probability, detector-family breakdown."""
import math, functools, os, warnings
warnings.filterwarnings('ignore', message='X does not have valid feature names')
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
import numpy as np
import scipy.sparse as sp
import features, lm
from common import split_sentences, prose_paragraphs, words, MODELS, load_json, normalize


@functools.lru_cache(None)
def model():
    import joblib
    m = joblib.load(os.path.join(MODELS, 'detector.joblib'))
    extra = os.path.join(MODELS, 'sentence.joblib')  # sentence-window model, stored separately to keep files < 10 MB
    if 'lrS' not in m and os.path.exists(extra):
        m['lrS'] = joblib.load(extra)
    return m


def _sig(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _row(d, cols):
    return np.array([[d.get(c, 0.0) for c in cols]], dtype=float)


def score_text_block(text, use_lm=True):
    """Doc-level probabilities for one block of prose."""
    M = model()
    sents = split_sentences(text)
    sf = features.style_features(text, sents)
    X = sp.hstack([M['wv'].transform([text]), M['cv'].transform([text])]).tocsr()
    a = float(M['lrA'].decision_function(X)[0])
    sf_all = dict(sf, textA=a)
    fam = dict(classifier=_sig(a), stylometric=float(M['hgbC'].predict_proba(_row(sf, M['STYLE']))[0, 1]))
    lmf = None
    if use_lm and lm.available() and M.get('hgbF') is not None:
        lmf = lm.chunked_features(sents)
        fam['perplexity'] = float(M['hgbB'].predict_proba(_row(dict(sf, **lmf), M['BCOLS']))[0, 1])
        p0 = float(M['hgb0'].predict_proba(_row(sf_all, M['META0']))[0, 1])
        z = np.array([[_logit(p0), _logit(fam['perplexity'])]])
        overall = float(M['hgbF'].predict_proba(z)[0, 1])  # logistic stack (see build/train.py)
    else:
        overall = float(M['hgb0'].predict_proba(_row(sf_all, M['META0']))[0, 1])
    return dict(prob=overall, families=fam, style=sf, lm=lmf, n_sents=len(sents))


def grade(paras, use_lm=True):
    """Score a document. paras: list of {id,text,style}. Returns a result dict."""
    M = model()
    prose = [dict(p, text=normalize(p['text'])) for p in prose_paragraphs(paras)]
    full ='\n\n'.join(p['text'] for p in prose)
    if len(words(full)) < 25:
        return dict(error='Not enough prose to grade (need at least ~25 words of body text).')
    doc = score_text_block(full, use_lm)
    sentences = []
    for p in prose:
        ss = split_sentences(p['text'])
        if not ss:
            continue
        lens = [len(words(s)) for s in ss]
        wins = [' '.join(ss[max(0, i - 1): i + 2]) for i in range(len(ss))]
        Xs = sp.hstack([M['wv'].transform(wins), M['cv'].transform(wins)]).tocsr()
        pw = M['lrS'].predict_proba(Xs)[:, 1]
        det = lm.sentence_details(p['text'], ss) if (use_lm and lm.available()) else [None] * len(ss)
        for i, s in enumerate(ss):
            reasons = features.sentence_triggers(s, lens[i - 1] if i > 0 else None,
                                                 lens[i + 1] if i + 1 < len(ss) else None)
            z = 0.75 * _logit(float(pw[i])) + 0.35 * _logit(doc['prob'])
            strong = sum(1 for r in reasons if not r.startswith('uniform'))
            z += 0.45 * min(strong, 4) - (0.4 if strong == 0 else 0)
            ppl = None
            if det[i] is not None and det[i]['lm_ppl'] > 0 and lens[i] >= 6:
                ppl = det[i]['lm_ppl']
                z += max(-1.0, min(1.0, 0.6 * (math.log(45) - math.log(ppl))))
                if ppl < 18:
                    reasons.append(f'very predictable wording (GPT-2 perplexity {ppl:.0f})')
            if lens[i] < 5:
                z = min(z, 0)  # fragments carry little signal
            sentences.append(dict(para=p['id'], idx=i, text=s, prob=_sig(z), reasons=reasons, ppl=ppl))
    probs = [s['prob'] for s in sentences]
    wts = [max(len(words(s['text'])), 1) for s in sentences]
    flagged = [s for s in sentences if s['prob'] >= 0.6]
    share = sum(w for s, w in zip(sentences, wts) if s['prob'] >= 0.6) / sum(wts)
    # Final AI score blends document classifier and share of AI-like sentences (GPTZero-style mixed reporting)
    overall = 0.65 * doc['prob'] + 0.35 * share
    verdict = ('Likely AI-written' if overall >= 0.75 else 'Mixed / possibly AI-assisted' if overall >= 0.45
               else 'Likely human-written' if overall >= 0.2 else 'Human-written')
    return dict(overall=overall, verdict=verdict, doc_prob=doc['prob'], families=doc['families'],
                style=doc['style'], lm=doc['lm'], sentences=sentences, flagged_share=share,
                n_flagged=len(flagged), n_sentences=len(sentences),
                n_words=len(words(full)), prose_ids=[p['id'] for p in prose])


def ranges():
    try:
        return load_json('reference_ranges.json')
    except Exception:
        return {}


def level(p):
    if p >= 0.8:
        return 'high'
    if p >= 0.6:
        return 'medium'
    if p >= 0.45:
        return 'low'
    return None
