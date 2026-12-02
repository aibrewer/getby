"""Stylometric + lexical features (the non-LM half of what AI detectors weigh) and
per-sentence "why was this flagged" triggers.
"""
import re, math, functools
from common import split_sentences, words, load_json

TRANSITIONS = ['additionally', 'furthermore', 'moreover', 'however', 'overall', 'consequently', 'ultimately',
               'notably', 'importantly', 'in conclusion', 'in summary', 'in addition', 'as a result',
               'thus', 'therefore', 'hence', 'indeed', 'conversely', 'similarly', 'subsequently', 'nevertheless',
               'nonetheless', 'specifically', 'crucially', 'significantly', 'interestingly', 'by contrast',
               'in essence', 'to summarize', 'on the other hand', 'in today', 'in the realm']
TEMPLATES = {
    'not_only': r'\bnot only\b[^.]{1,120}\bbut (also)?\b',
    'not_just': r'\bnot (just|merely|simply)\b[^.]{1,80}\b(but|it\'?s)\b',
    'important_to': r'\bit is (important|crucial|essential|vital|worth noting|imperative|noteworthy) (to|that)\b',
    'this_verb': r'\b(this|these|which|such) (highlights?|underscores?|demonstrates?|illustrates?|emphasi[sz]es?|showcases?|reflects?|reveals?|signals?|suggests?)\b',
    'participle_tail': r',\s(highlighting|underscoring|emphasi[sz]ing|ensuring|reflecting|showcasing|demonstrating|fostering|contributing|making it|thereby|paving|enabling|allowing|leading to|resulting in|creating|offering|providing|signaling|illustrating)\b',
    'plays_role': r'\bplays? an? (crucial|pivotal|vital|key|significant|important|central|critical|essential) role\b',
    'serves_as': r'\b(serves|stands|acts|functions) as (a|an|the)\b',
    'testament': r'\b(a testament to|a reminder (of|that)|a beacon of|a cornerstone of|the tapestry of)\b',
    'landscape': r'\b(landscape|realm|tapestry|journey|navigat(e|ing) the)\b',
    'rule_of_three': r'\b\w+(?:\s\w+)?,\s\w+(?:\s\w+)?,\s(and|or)\s\w+',
    'by_doing': r'^(by|through) (leveraging|utilizing|harnessing|examining|exploring|understanding|fostering|embracing|integrating|analyzing)\b',
    'in_conclusion': r'^(in conclusion|in summary|to conclude|overall|ultimately|to sum up)\b',
    'hedge_stack': r'\b(may|might|could|can) (potentially|possibly|significantly|ultimately)\b',
    'both_and': r'\bboth\b[^.]{1,60}\band\b',
    'whether_or': r'\bwhether (it\'?s|it is|through)\b',
    'from_to': r'\bfrom\s\w+(\s\w+)?\sto\s\w+(\s\w+)?,?\s(and|to)\b',
}
TEMPLATES_RE = {k: re.compile(v, re.I) for k, v in TEMPLATES.items()}
CONTRACTION = re.compile(r"\b(\w+n['’]t|\w+['’](re|ve|ll|d|m)|(it|that|there|here|what|who|he|she|let)['’]s)\b", re.I)
FIRST_PERSON = re.compile(r'\b(i|me|my|mine|we|our|us)\b', re.I)
SECOND_PERSON = re.compile(r'\b(you|your)\b', re.I)
DIGIT = re.compile(r'\d')


@functools.lru_cache(None)
def lexicon():
    lx = load_json('lexicon.json')
    ai = {}
    for r in lx['mined_ai']:
        ai[r['g']] = max(ai.get(r['g'], 0), r['lor'])
    hu = {r['g']: -r['lor'] for r in lx['mined_human']}
    pub = set(w.lower() for w in lx['kobak_style'] + lx['liang'] + lx['wikipedia'])
    # published "signature" words: those that are not near-universal function words
    stop = {'these', 'this', 'their', 'were', 'into', 'like', 'both', 'during', 'between', 'through', 'within',
            'while', 'using', 'based', 'across', 'however', 'despite', 'including', 'need', 'hold', 'holds',
            'role', 'analysis', 'approach', 'findings', 'outcomes', 'observed', 'identified', 'conditions',
            'leading', 'primary', 'statement', 'announced', 'fight', 'hardest', 'wandering', 'postponed',
            'individuals', 'understanding', 'challenges', 'challenge', 'impact', 'potential', 'complex',
            'specifically', 'particularly', 'typically', 'primarily', 'initially', 'demonstrated', 'remains',
            'research', 'study', 'studies', 'suggests', 'data', 'results', 'evidence', 'policy', 'effect', 'effects',
            'examines', 'investigates', 'assessed', 'conducted', 'employed', 'using', 'various', 'offer', 'offers',
            'presents', 'revealed', 'precise', 'promising', 'struggle', 'rethink', 'thorough', 'swift'}
    signature = {w for w in pub if w not in stop}
    return ai, hu, signature


@functools.lru_cache(None)
def _zipf():
    try:
        from wordfreq import zipf_frequency
        return zipf_frequency
    except Exception:
        return None


def _grams(tokens):
    for i, w in enumerate(tokens):
        yield w
        if i + 1 < len(tokens):
            yield w + ' ' + tokens[i + 1]
        if i + 2 < len(tokens):
            yield w + ' ' + tokens[i + 1] + ' ' + tokens[i + 2]


def lexicon_hits(text):
    ai, hu, sig = lexicon()
    toks = [w.lower().replace('’', "'") for w in words(text)]
    ai_score = hu_score = 0.0
    sig_hits, ai_hits = [], []
    for g in _grams(toks):
        if g in ai:
            ai_score += ai[g]
            if ai[g] > 0.9:
                ai_hits.append(g)
        if g in hu:
            hu_score += hu[g]
        if g in sig:
            sig_hits.append(g)
    return toks, ai_score, hu_score, sig_hits, ai_hits


def mattr(toks, w=50):
    if len(toks) < 2:
        return 1.0
    if len(toks) <= w:
        return len(set(toks)) / len(toks)
    vals = [len(set(toks[i:i + w])) / w for i in range(0, len(toks) - w + 1, 5)]
    return sum(vals) / len(vals)


def style_features(text, sentences=None):
    sents = sentences or split_sentences(text)
    toks, ai_score, hu_score, sig_hits, _ = lexicon_hits(text)
    n = max(len(toks), 1)
    lens = [len(words(s)) for s in sents] or [0]
    m = sum(lens) / len(lens)
    sd = math.sqrt(sum((l - m) ** 2 for l in lens) / len(lens))
    starts = [s.lower().lstrip('"\'(') for s in sents]
    f = dict(
        n_words=len(toks),
        sent_len_mean=m,
        sent_len_std=sd,
        sent_len_cv=sd / m if m else 0,
        sent_short=sum(l < 9 for l in lens) / len(lens),
        sent_long=sum(l > 34 for l in lens) / len(lens),
        ai_lex=ai_score / n * 100,
        hu_lex=hu_score / n * 100,
        sig_words=len(sig_hits) / n * 100,
        trans_start=sum(any(s.startswith(t) for t in TRANSITIONS) for s in starts) / len(starts),
        this_start=sum(bool(re.match(r'(this|these|such|it)\b', s)) for s in starts) / len(starts),
        contractions=len(CONTRACTION.findall(text)) / n * 100,
        first_person=len(FIRST_PERSON.findall(text)) / n * 100,
        second_person=len(SECOND_PERSON.findall(text)) / n * 100,
        emdash=(text.count('—') + text.count(' -- ')) / n * 100,
        semicolon=text.count(';') / n * 100,
        colon=text.count(':') / n * 100,
        parens=text.count('(') / n * 100,
        question=text.count('?') / len(sents),
        exclaim=text.count('!') / len(sents),
        commas=text.count(',') / len(sents),
        digits=len(DIGIT.findall(text)) / n * 100,
        mattr=mattr(toks),
        word_len=sum(len(t) for t in toks) / n,
        long_words=sum(len(t) >= 10 for t in toks) / n,
        first_word_rep=1 - len(set(s.split(' ')[0] for s in starts)) / len(starts) if len(starts) > 2 else 0,
    )
    for k, r in TEMPLATES_RE.items():
        f['t_' + k] = sum(len(r.findall(s)) for s in sents) / len(sents)
    z = _zipf()
    if z:
        zs = [z(t, 'en') for t in toks[:400]]
        f['zipf_mean'] = sum(zs) / len(zs) if zs else 0
        f['zipf_std'] = math.sqrt(sum((v - f['zipf_mean']) ** 2 for v in zs) / len(zs)) if zs else 0
        f['zipf_rare'] = sum(v < 3.0 for v in zs) / len(zs) if zs else 0
        f['zipf_common'] = sum(v > 5.5 for v in zs) / len(zs) if zs else 0
    return f


# ---------------------------------------------------------------- explanations
def sentence_triggers(s, prev_len=None, next_len=None):
    """Return list of short human-readable reasons a sentence looks AI-written."""
    reasons = []
    low = s.lower()
    _, ai_score, _, sig_hits, ai_hits = lexicon_hits(s)
    if sig_hits:
        reasons.append('AI-signature words: ' + ', '.join(sorted(set(sig_hits))[:5]))
    strong = [g for g in ai_hits if g not in sig_hits and ' ' in g]
    if strong:
        reasons.append('AI-typical phrasing: ' + ', '.join(sorted(set(strong))[:4]))
    if any(low.lstrip('"\'(').startswith(t) for t in TRANSITIONS):
        reasons.append('formulaic transition opener')
    names = {'not_only': '"not only...but also" construction', 'not_just': '"not just X, but Y" construction',
             'important_to': '"it is important to..." filler', 'this_verb': '"this highlights/underscores" summary clause',
             'participle_tail': 'trailing ", -ing" commentary clause', 'plays_role': '"plays a crucial role" cliche',
             'serves_as': '"serves as" copula avoidance', 'testament': 'stock metaphor (testament/cornerstone/tapestry)',
             'landscape': 'abstract metaphor (landscape/realm/journey)', 'rule_of_three': 'list-of-three rhythm',
             'by_doing': '"By fostering/leveraging..." opener', 'in_conclusion': 'stock conclusion opener',
             'hedge_stack': 'stacked hedge (may potentially)', 'whether_or': '"whether it\'s..." construction',
             'from_to': '"from X to Y" sweep'}
    for k, r in TEMPLATES_RE.items():
        if k in names and r.search(s):
            reasons.append(names[k])
    n = len(words(s))
    if prev_len is not None and next_len is not None and n > 14 and abs(n - prev_len) <= 4 and abs(n - next_len) <= 4:
        reasons.append('uniform sentence length (low burstiness)')
    return reasons
