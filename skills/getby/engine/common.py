"""Shared helpers for GetBY: reading inputs, splitting text, output locations."""
import os, re, sys, json, datetime

ENGINE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ENGINE, 'data')
MODELS = os.path.join(ENGINE, 'models')
DEFAULT_OUT = os.path.join(os.path.expanduser('~'), 'Documents', 'GetBY')


def utf8_stdout():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass


# ---------------------------------------------------------------- reading
def read_input(path):
    """Return (paragraphs, kind). paragraphs: list of dicts {id, text, style}."""
    ext = os.path.splitext(path)[1].lower()
    paras = []
    if ext == '.docx':
        import docx
        d = docx.Document(path)
        for i, p in enumerate(d.paragraphs):
            paras.append(dict(id=i, text=p.text, style=p.style.name if p.style is not None else ''))
        return paras, 'docx'
    if ext == '.pdf':
        try:
            import fitz
            doc = fitz.open(path)
            raw = '\n\n'.join(page.get_text('text') for page in doc)
        except Exception:
            from pypdf import PdfReader
            raw = '\n\n'.join(pg.extract_text() or '' for pg in PdfReader(path).pages)
        # PDF lines are hard-wrapped: rejoin lines inside a paragraph
        blocks = re.split(r'\n\s*\n', raw)
        text = '\n\n'.join(re.sub(r'-\n(?=[a-z])', '', b).replace('\n', ' ').strip() for b in blocks)
        return text_to_paras(text), 'pdf'
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    return text_to_paras(text), 'text'


def text_to_paras(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    chunks = re.split(r'\n\s*\n', text) if '\n\n' in text.strip() else text.split('\n')
    out = []
    for c in chunks:
        c = re.sub(r'[ \t]*\n[ \t]*', ' ', c).strip()
        if c:
            out.append(dict(id=len(out), text=c, style=''))
    return out


def is_heading(p):
    s = (p.get('style') or '').lower()
    if s.startswith('heading') or s == 'title' or s == 'subtitle':
        return True
    t = p['text'].strip()
    words = t.split()
    return 0 < len(words) <= 12 and not re.search(r'[.!?:;]["\')]?$', t) and not t.endswith(',')


def is_reference_like(t):
    """Citations / reference-list entries should not be graded or rewritten."""
    return bool(re.match(r'^\s*(\[\d+\]|\d+\.\s+[A-Z][a-z]+,|[A-Z][A-Za-z\-]+,\s+[A-Z]\.)', t)) or \
        bool(re.search(r'\(\d{4}[a-z]?\)\.|doi\.org|https?://|Retrieved from', t))


def prose_paragraphs(paras):
    """Paragraphs that count as body prose for grading."""
    out, in_refs = [], False
    for p in paras:
        t = p['text'].strip()
        if not t:
            continue
        if re.match(r'^(references|works cited|bibliography|literature cited)\s*$', t, re.I):
            in_refs = True
            continue
        if in_refs or is_heading(p) or is_reference_like(t) or len(t.split()) < 6:
            continue
        out.append(p)
    return out


# ---------------------------------------------------------------- splitting
_ABBR = r'(?:e\.g|i\.e|et al|etc|vs|Dr|Mr|Mrs|Ms|Prof|Fig|Figs|Eq|No|Vol|pp|cf|approx|St|Jr|Sr|U\.S|U\.K|Inc|Ltd|Co|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)'
_SPLIT = re.compile(r'(?<=[.!?])["\'”’)\]]*\s+(?=["\'“‘(\[]?[A-Z0-9])')


def split_sentences(text):
    text = text.strip()
    if not text:
        return []
    protected = re.sub(r'\b(' + _ABBR + r')\.', lambda m: m.group(1) + '․', text, flags=re.I)
    protected = re.sub(r'\b([A-Z])\.(?=\s?[A-Z]\.?)', lambda m: m.group(1) + '․', protected)  # initials
    parts = _SPLIT.split(protected)
    return [p.replace('․', '.').strip() for p in parts if p.strip()]


def normalize(t):
    """Canonical surface form used for BOTH training and scoring, so detectors can't key on
    tokenization or quote style (removes dataset artifacts like ' . ' and curly vs straight quotes)."""
    t = t.replace('‘', "'").replace('’', "'").replace('“', '"').replace('”', '"')
    t = t.replace(' ', ' ').replace('​', '').replace('﻿', '')
    t = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r'\1', t)
    t = re.sub(r'\s+([.,;:!?%)\]])', r'\1', t)
    t = re.sub(r'([(\[$])\s+', r'\1', t)
    t = re.sub(r'[ \t]+', ' ', t)
    return t.strip()


def head_chars(texts, n=1500):
    """Used inside the pickled char-n-gram pipeline (must stay importable as common.head_chars)."""
    return [t[:n] for t in texts]


WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def words(text):
    return WORD.findall(text)


# ---------------------------------------------------------------- outputs
def out_dir_for(src_path=None):
    if src_path and os.path.exists(src_path):
        return os.path.dirname(os.path.abspath(src_path))
    os.makedirs(DEFAULT_OUT, exist_ok=True)
    return DEFAULT_OUT


def stem_for(src_path=None, default='Pasted text'):
    if src_path and os.path.exists(src_path):
        return os.path.splitext(os.path.basename(src_path))[0]
    return default + ' ' + datetime.datetime.now().strftime('%Y-%m-%d %H%M')


def unique_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f'{base} ({i}){ext}'):
        i += 1
    return f'{base} ({i}){ext}'


def load_json(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as f:
        return json.load(f)
