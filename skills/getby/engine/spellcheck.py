"""/spellcheck - spelling, grammar-pattern and mechanics checker with a highlighted .docx report.

usage: python spellcheck.py <file> [--out DIR] [--json-only]
       python spellcheck.py --text-file pasted.txt [--name NAME]
       python spellcheck.py --add-word WORD      (adds to personal dictionary)
"""
import sys, os, re, json, argparse, functools, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import utf8_stdout, read_input, out_dir_for, stem_for, unique_path, is_heading, DATA, split_sentences
import docxout as dx

utf8_stdout()
USER_DICT = os.path.join(DATA, 'user_dictionary.txt')
TOKEN = re.compile(r"[A-Za-z][A-Za-z'’\-]*[A-Za-z]|[A-Za-z]")

URLISH = re.compile(r'(https?://\S+|www\d?\.\S+|\b[\w\-]+(\.[\w\-]+)+/\S*|\b[\w.\-]+\.(com|org|edu|gov|net|io)\b\S*|\S+@\S+)')
VOWEL_SOUND_EXCEPT_AN ={'one', 'once', 'uni', 'unic', 'unif', 'union', 'unique', 'unit', 'univ', 'use', 'usu', 'uter',
                         'eu', 'ewe', 'ubiq', 'uran', 'urin', 'util', 'utop', 'usa', 'u.s', 'ukr', 'unan', 'uri'}
SILENT_H = ('hour', 'honest', 'honor', 'honour', 'heir', 'herb')

GRAMMAR = [
    (r'\b(could|should|would|must|might) of\b', 'grammar', r'\1 have', '"of" should be "have" after a modal verb'),
    (r'\balot\b', 'spelling', 'a lot', '"alot" is not a word'),
    (r'\b(more|less|better|worse|greater|fewer|rather|other|larger|smaller|higher|lower|stronger|weaker|older|'
     r'younger|faster|slower|easier|harder|earlier|later|longer|shorter|likelier|cheaper|bigger|wider|sooner|quicker|'
     r'simpler|clearer|newer|safer|richer|poorer|smarter|deeper|closer|further|farther|lesser|costlier|heavier|'
     r'lighter|stricter|broader|narrower|riskier|healthier|happier|busier|tougher|weaker)\b'
     r'([^.,;:!?]{0,40}?) then\b', 'grammar', r'\1\2 than', 'use "than" for comparisons'),
    (r'\bthere\s+(?!is\b|are\b|was\b|were\b|has\b|have\b|had\b|seems\b|appears\b|exists\b|remains\b|lies\b|'
     r'comes\b|goes\b|stands\b|follows\b|arises\b|emerges\b|sits\b|lives\b)([a-z]+s)\b', 'grammar', r'their \1',
     'did you mean "their" (possessive)?'),
    (r'\bits (a|an|the|not|been|very|important|clear|likely|possible|also)\b', 'grammar', r"it's \1",
     '"its" is possessive; did you mean "it\'s" (it is)?'),
    (r"\bit['’]s (own|self)\b", 'grammar', r'its \1', '"it\'s" means "it is"; possessive is "its"'),
    (r'\btheir (is|are|was|were)\b', 'grammar', r'there \1', 'did you mean "there"?'),
    (r'\bthere (own|own\b|respective)\b', 'grammar', r'their \1', 'did you mean "their" (possessive)?'),
    (r"\bthey['’]re (own)\b", 'grammar', r'their \1', 'did you mean "their"?'),
    (r'\byour (welcome|a|an|the|not|going)\b', 'grammar', r"you're \1", 'did you mean "you\'re" (you are)?'),
    (r'\b(an|the|this|that|no|any|significant|negative|positive|large|small|major) affect\b', 'grammar', r'\1 effect',
     '"effect" is usually the noun'),
    (r'\bto effect (the|their|his|her|our|student|people|how)\b', 'grammar', r'to affect \1', '"affect" is usually the verb'),
    (r'\bto loose\b', 'grammar', 'to lose', '"lose" = misplace/fail; "loose" = not tight'),
    (r'\b(less) (people|students|participants|veterans|cases|items|years|errors|respondents)\b', 'style',
     r'fewer \2', 'use "fewer" with countable nouns'),
    (r'\bwho(\s)(?=is\b)', None, None, None),  # placeholder (no-op)
    (r'\birregardless\b', 'grammar', 'regardless', 'nonstandard'),
    (r'\bcould care less\b', 'style', "couldn't care less", 'idiom is "couldn\'t care less"'),
    (r'\bdata (is|was|shows|suggests|indicates)\b', 'style', None,
     'in formal academic writing "data" is often plural ("data are/show"); check your style guide'),
    (r'\bin regards to\b', 'grammar', 'in regard to', 'standard form is "in regard to" or "regarding"'),
    (r'(?:^|(?<=[.;:!?]\s)|(?<=,\s)|(?<=\band\s)|(?<=\bbut\s))(each|every) (of the |of these |of those )?\w+ (are|were|have)\b', 'grammar', None,
     'subject-verb agreement: "each/every" takes a singular verb'),
    (r'\bbetween (you|him|her|them) and I\b', 'grammar', r'between \1 and me', 'object pronoun after a preposition'),
    (r'\bthe reason is because\b', 'style', 'the reason is that', 'redundant phrasing'),
    (r'\bfor all intensive purposes\b', 'spelling', 'for all intents and purposes', 'eggcorn'),
    (r"(?-i:(?<![.\w'_])i(?= (am|was|think|believe|have|had|will|would|can|could|did|do|feel|felt|found|argue|"
     r"plan|want|wanted|also|personally|really|just|never|know|knew|see|saw|chose|decided|hope|learned)\b|'m|'ve|'d|'ll))",
     'grammar', 'I', 'capitalize "I"'),
    (r'\b(\w+) \1\b', 'grammar', r'\1', 'repeated word'),
]
GRAMMAR = [(re.compile(p, re.I), k, rep, msg) for p, k, rep, msg in GRAMMAR if k]

MECHANICS = [
    (re.compile(r'(?<=\S)  +(?=\S)'), 'style', ' ', 'extra space'),
    (re.compile(r'\s+([,.;:!?])(?!\d)'), 'grammar', r'\1', 'space before punctuation'),
    (re.compile(r'(?<=\()\s+|\s+(?=\))'), 'grammar', '', 'extra space inside parentheses'),
    (re.compile(r'(?<=[A-Za-z\)])[.,;:!?](?=[A-Za-z]{2,})(?!(?:org|com|edu|gov|net|html?|pdf|io|uk)\b)'), 'grammar',
     None, 'missing space after punctuation'),
    (re.compile(r'(?<=[.!?]) +(?=[a-z]{2,})'), 'grammar', None, 'lowercase letter after sentence-ending punctuation'),
    (re.compile(r',,|\.\.(?!\.)'), 'grammar', None, 'doubled punctuation'),
]


@functools.lru_cache(None)
def checker():
    from spellchecker import SpellChecker
    sc = SpellChecker(distance=2)
    if os.path.exists(USER_DICT):
        with open(USER_DICT, encoding='utf-8') as f:
            sc.word_frequency.load_words([w.strip().lower() for w in f if w.strip()])
    return sc


@functools.lru_cache(None)
def zipf():
    from wordfreq import zipf_frequency
    return zipf_frequency


@functools.lru_cache(None)
def user_words():
    if not os.path.exists(USER_DICT):
        return set()
    with open(USER_DICT, encoding='utf-8') as f:
        return {w.strip().lower() for w in f if w.strip()}


def is_misspelled(w, sentence_start):
    lw = w.lower().replace('’', "'")
    if len(lw) <= 1 or lw in user_words():
        return False
    if w.isupper() and len(w) <= 6:
        return False  # acronym
    if w[0].isupper() and not sentence_start:
        return False  # probable proper noun
    if lw in known_misspellings():
        return True
    parts = re.split(r"[-']", lw)
    sc = checker()
    z = zipf()
    for part in parts:
        if not part or part in ('s', 't', 're', 've', 'll', 'd', 'm'):
            continue
        if part in known_misspellings():
            return True
        if part in sc:
            continue
        zp = z(part, 'en')
        if zp >= 3.3:
            continue  # common real word missing from the dictionary (dataset, millennials)
        if zp < 0.5 and len(part) > 3 and not w[0].isupper():
            # unseen anywhere: likely a typo unless it is a long technical compound
            near = [c for c in (sc.edit_distance_1(part) or []) if c in sc]
            if near or len(part) < 9:
                return True
            continue
        # rare-but-attested (jargon like covariates vs typos like recieving):
        # call it a typo only when a far more common dictionary word is one edit away
        near = [c for c in sc.edit_distance_1(part) if c in sc]
        if any(z(c, 'en') >= max(3.0, zp + 1.6) for c in near):
            return True
    return False


@functools.lru_cache(None)
def known_misspellings():
    try:
        with open(os.path.join(DATA, 'misspellings.json'), encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return {}
    uw = user_words()
    return {k: v for k, v in d.items() if k not in uw}


def suggest(w):
    km = known_misspellings().get(w.lower())
    if km:
        c = km[0]
        return c[0].upper() + c[1:] if w[0].isupper() else c
    c = checker().correction(w.lower())
    if not c or c == w.lower():
        cands = checker().candidates(w.lower()) or []
        c = sorted(cands, key=lambda x: -zipf()(x, 'en'))[0] if cands else None
    if c and w[0].isupper():
        c = c[0].upper() + c[1:]
    return c


def check_paragraph(text):
    issues = []
    taken = []

    def add(a, b, kind, msg, sug=None):
        for x, y in taken:
            if a < y and b > x:
                return
        taken.append((a, b))
        if sug and text[a:a + 1].isupper() and sug[:1].islower():
            sug = sug[0].upper() + sug[1:]
        issues.append(dict(start=a, end=b, kind=kind, text=text[a:b], message=msg, suggestion=sug))

    # spelling
    sent_starts = {0}
    for m in re.finditer(r'[.!?]["\')\]]*\s+', text):
        sent_starts.add(m.end())
    masked = URLISH.sub(lambda m: ' ' * len(m.group(0)), text)
    for m in TOKEN.finditer(masked):
        w = m.group(0)
        if any(ch.isdigit() for ch in w):
            continue
        if re.search(r'[a-z][A-Z]', w) or masked[m.end():m.end() + 1] in ('_', '@') or masked[m.start() - 1:m.start()] == '_':
            continue  # camelCase / variable_names / handles
        if is_misspelled(w, m.start() in sent_starts):
            s = suggest(w)
            add(m.start(), m.end(), 'spelling', f'Possible misspelling' + (f'; did you mean "{s}"?' if s else ''), s)
    # a / an
    for m in re.finditer(r'\b(a|an|A|An)\s+([A-Za-z][\w\-]*)', text):
        art, nxt = m.group(1).lower(), m.group(2)
        low = nxt.lower()
        vowel = low[0] in 'aeiou'
        if low.startswith(SILENT_H):
            vowel = True
        if vowel and any(low.startswith(x) for x in VOWEL_SOUND_EXCEPT_AN):
            vowel = False
        if nxt.isupper() and len(nxt) <= 5:  # acronyms: an MBA, a NASA
            vowel = low[0] in 'aefhilmnorsx'
        if art == 'a' and vowel:
            add(m.start(1), m.end(1), 'grammar', f'Use "an" before "{nxt}"', 'an' if m.group(1) == 'a' else 'An')
        elif art == 'an' and not vowel:
            add(m.start(1), m.end(1), 'grammar', f'Use "a" before "{nxt}"', 'a' if m.group(1) == 'an' else 'A')
    for rx, kind, rep, msg in GRAMMAR:
        for m in rx.finditer(text):
            if 'repeated word' in msg and m.group(1).lower() in ('that', 'had', 'is', 'very'):
                continue  # "that that"/"had had" can be legitimate
            sug = m.expand(rep) if rep else None
            add(m.start(), m.end(), kind, msg[0].upper() + msg[1:], sug)
    for rx, kind, rep, msg in MECHANICS:
        for m in rx.finditer(masked):
            before = re.search(r'([A-Za-z]+)\W*$', text[max(0, m.start() - 12):m.start()])
            prev_tok = before.group(1) if before else ''
            if ('missing space' in msg or 'lowercase letter' in msg) and (
                    len(prev_tok) == 1 or prev_tok.lower() in ('al', 'eg', 'ie', 'vs', 'etc', 'cf', 'pp', 'p', 'no',
                                                               'fig', 'approx', 'ed', 'eds', 'vol')):
                continue  # e.g. i.e. U.S. et al. p. 5
            if 'lowercase letter' in msg and text[m.start() - 1] != '.' and text[m.start() - 1] not in '!?':
                continue
            add(m.start(), m.end(), kind, msg[0].upper() + msg[1:], m.expand(rep) if rep else None)
    # sentence-level
    for s in split_sentences(text):
        i = text.find(s)
        first = re.match(r'^[\s"\'(\[]*([A-Za-z])', s)
        if first and first.group(1).islower() and not re.match(r'^[\s"\'(\[]*(e\.g|i\.e|et al|p\b|pp\b|vs\b|www|http)', s):
            j = i + first.start(1)
            add(j, j + 1, 'grammar', 'Sentence should start with a capital letter', first.group(1).upper())
        nw = len(s.split())
        if nw > 48:
            add(i, i + len(s), 'style', f'Very long sentence ({nw} words); consider splitting', None)
    if text.count('(') != text.count(')'):
        k = text.rfind('(') if text.count('(') > text.count(')') else text.rfind(')')
        add(k, k + 1, 'grammar', 'Unbalanced parenthesis', None)
    if text.count('"') % 2 == 1:
        k = text.rfind('"')
        add(k, k + 1, 'grammar', 'Unbalanced quotation mark', None)
    return sorted(issues, key=lambda x: x['start'])


def build_report(paras, results, out_path, name):
    d = dx.new_doc()
    d.add_heading(f'GetBY SpellCheck: {name}', 0)
    counts = {}
    for r in results.values():
        for i in r:
            counts[i['kind']] = counts.get(i['kind'], 0) + 1
    d.add_paragraph(f'Spelling: {counts.get("spelling", 0)}   Grammar/mechanics: {counts.get("grammar", 0)}   '
                    f'Style notes: {counts.get("style", 0)}   ({time.strftime("%Y-%m-%d %H:%M")})')
    dx.legend(d, [('spell', 'Spelling'), ('grammar', 'Grammar / mechanics'), ('style', 'Style note')])
    d.add_paragraph('Each highlight has a margin comment with the suggested fix. '
                    'Add a word you want accepted with: /spellcheck add <word>').runs[0].italic = True
    hl = dict(spelling='spell', grammar='grammar', style='style')
    for pa in paras:
        t = pa['text']
        if not t.strip():
            continue
        issues = results.get(pa['id'], [])
        q = d.add_heading(level=3) if is_heading(pa) and not issues else d.add_paragraph()
        pos = 0
        for it in issues:
            if it['start'] < pos:
                continue
            if it['start'] > pos:
                dx.run(q, t[pos:it['start']])
            r = dx.run(q, t[it['start']:it['end']], hl=hl[it['kind']])
            msg = it['message'] + (f' Suggestion: "{it["suggestion"]}"' if it.get('suggestion') else '')
            dx.comment(d, r, msg)
            pos = it['end']
        if pos < len(t):
            dx.run(q, t[pos:])
    if any(results.values()):
        d.add_heading('All issues', 2)
        rows = [['#', 'Type', 'Found', 'Suggestion', 'Note']]
        k = 0
        for pa in paras:
            for it in results.get(pa['id'], []):
                k += 1
                rows.append([k, it['kind'], it['text'][:60], it.get('suggestion') or '', it['message'][:90]])
        dx.table(d, rows)
    path = unique_path(out_path)
    d.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', nargs='?')
    ap.add_argument('--text-file')
    ap.add_argument('--name')
    ap.add_argument('--out')
    ap.add_argument('--json-only', action='store_true')
    ap.add_argument('--add-word', nargs='+')
    a = ap.parse_args()
    if a.add_word:
        os.makedirs(DATA, exist_ok=True)
        with open(USER_DICT, 'a', encoding='utf-8') as f:
            for w in a.add_word:
                f.write(w.strip() + '\n')
        print(json.dumps(dict(added=a.add_word)))
        return
    src = a.path or a.text_file
    if not src or not os.path.exists(src):
        print(json.dumps(dict(error=f'File not found: {src}'))); sys.exit(1)
    paras, _ = read_input(src)
    results = {}
    in_refs = False
    for pa in paras:
        if re.match(r'^(references|works cited|bibliography)\s*$', pa['text'].strip(), re.I):
            in_refs = True
        if pa['text'].strip() and not in_refs:
            results[pa['id']] = check_paragraph(pa['text'])
    allis = [dict(para=pid, **{k: v for k, v in i.items() if k in ('kind', 'text', 'suggestion', 'message')})
             for pid, lst in results.items() for i in lst]
    out = dict(total=len(allis), spelling=sum(i['kind'] == 'spelling' for i in allis),
               grammar=sum(i['kind'] == 'grammar' for i in allis), style=sum(i['kind'] == 'style' for i in allis),
               issues=allis[:60])
    if not a.json_only:
        real = a.path if a.path else None
        name = a.name or stem_for(real)
        od = a.out or out_dir_for(real)
        out['report'] = build_report(paras, results, os.path.join(od, f'{name} - GetBY SpellCheck.docx'), name)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
