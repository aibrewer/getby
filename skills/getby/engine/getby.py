"""/getby - humanize workflow helper.

  python getby.py prepare <file>  |  prepare --text-file pasted.txt [--name NAME]
      -> creates a work folder, grades the original, prints paragraphs + flagged sentences (JSON)
  python getby.py check <workdir> <rewrite.json>
      -> grades the rewritten version, meaning similarity, length ratio, benchmark-style composite
  python getby.py finalize <workdir> <rewrite.json>
      -> writes "<name> - GetBY (changes).docx" (highlighted diff) and "<name> - GetBY (clean).docx"

rewrite.json = {"<paragraph id>": "rewritten paragraph text", ...}  (omit unchanged paragraphs)
"""
import sys, os, re, json, time, argparse, copy, difflib, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (utf8_stdout, read_input, out_dir_for, stem_for, unique_path, prose_paragraphs, words,
                    split_sentences, DEFAULT_OUT)
import scorer, lm, docxout as dx

utf8_stdout()
SPECIAL = ('w:footnoteReference', 'w:endnoteReference', 'w:fldChar', 'w:fldSimple', 'w:hyperlink', 'w:drawing',
           'w:object', 'm:oMath', 'w:instrText')


def locked_ids(src, kind):
    """Paragraphs in a .docx that contain footnotes/fields/links/images/equations (rewriting would break them)."""
    if kind != 'docx':
        return set()
    import docx
    d = docx.Document(src)
    out = set()
    for i, p in enumerate(d.paragraphs):
        xml = p._p.xml
        if any(('<' + t) in xml for t in SPECIAL):
            out.add(i)
    return out


def compact(res, prose, lock):
    by = {}
    for s in res['sentences']:
        by.setdefault(s['para'], []).append(s)
    paras = []
    for p in prose:
        ss = by.get(p['id'], [])
        pp = max([s['prob'] for s in ss], default=0)
        paras.append(dict(
            id=p['id'], locked=p['id'] in lock, words=len(words(p['text'])),
            max_ai=round(pp * 100), text=p['text'],
            flagged=[dict(ai=round(s['prob'] * 100), sentence=s['text'], why=s['reasons'])
                     for s in ss if s['prob'] >= 0.45]))
    return paras


def cmd_prepare(a):
    src = a.path or a.text_file
    paras, kind = read_input(src)
    real = a.path if a.path else None
    name = a.name or stem_for(real)
    wd = os.path.join(DEFAULT_OUT, '.work', re.sub(r'[^\w\- ]', '_', name)[:60] + time.strftime('-%H%M%S'))
    os.makedirs(wd, exist_ok=True)
    res = scorer.grade(paras)
    if 'error' in res:
        print(json.dumps(res)); sys.exit(1)
    prose = prose_paragraphs(paras)
    lock = locked_ids(src, kind)
    meta = dict(src=os.path.abspath(src), real_src=os.path.abspath(real) if real else None, kind=kind, name=name,
                out_dir=a.out or out_dir_for(real), paras=paras, prose_ids=[p['id'] for p in prose],
                locked=sorted(lock),
                before=dict(overall=res['overall'], verdict=res['verdict'], families=res['families'],
                            n_flagged=res['n_flagged'], n_sentences=res['n_sentences'],
                            sent_len_cv=res['style']['sent_len_cv'], sent_len_mean=res['style']['sent_len_mean']))
    with open(os.path.join(wd, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False)
    st = res['style']
    out = dict(
        workdir=wd, name=name, input_kind=kind,
        before=dict(ai_probability=round(res['overall'] * 100), verdict=res['verdict'],
                    families={k: round(v * 100) for k, v in res['families'].items()},
                    flagged=f"{res['n_flagged']}/{res['n_sentences']}"),
        voice_stats=dict(
            words=res['n_words'], sentence_len_mean=round(st['sent_len_mean'], 1),
            sentence_len_cv=round(st['sent_len_cv'], 2), contractions_per_100w=round(st['contractions'], 2),
            first_person_per_100w=round(st['first_person'], 2), transition_openers=round(st['trans_start'], 2),
            ai_signature_words_per_100w=round(st['sig_words'], 2),
            gpt2_perplexity=round((res['lm'] or {}).get('lm_ppl', 0), 1)),
        targets=dict(sentence_len_cv='>= 0.42 (human academic median 0.39; AI 0.30)',
                     ai_signature_words_per_100w='<= 1.2 (human median 0.7; AI 3.3)',
                     transition_openers='<= 0.08 share of sentences (human mean 0.08; AI 0.16)',
                     contractions='do not add (rare in both human and AI academic text: 0.05 vs 0.02 per 100 words)',
                     semicolons='1-2 where natural (human mean 0.64/100w; AI 0.15)',
                     length_ratio='0.85-1.15 of original (benchmark penalizes <0.6 or >1.4)',
                     meaning_similarity='>= 0.80 MiniLM cosine per paragraph (faithful paraphrase median 0.90; '
                                        'drift penalty < 0.72)'),
        paragraphs=compact(res, prose, lock),
        non_prose_ids=[p['id'] for p in paras if p['text'].strip() and p['id'] not in meta['prose_ids']],
    )
    print(json.dumps(out, indent=1, ensure_ascii=False))


def load(wd, rw):
    with open(os.path.join(wd, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    with open(rw, encoding='utf-8') as f:
        rew = {int(k): v.strip() for k, v in json.load(f).items()}
    return meta, rew


def merged(meta, rew):
    return [dict(p, text=rew.get(p['id'], p['text'])) for p in meta['paras']]


def readability(text):
    """0-1 proxy: Flesch-Kincaid grade in 9-17 (college prose) scores 1; drops outside."""
    ss = split_sentences(text)
    ws = words(text)
    if not ss or not ws:
        return 0.5
    syl = sum(max(1, len(re.findall(r'[aeiouy]+', w.lower())) - (1 if w.lower().endswith('e') and len(w) > 3 else 0))
              for w in ws)
    fk = 0.39 * len(ws) / len(ss) + 11.8 * syl / len(ws) - 15.59
    if 9 <= fk <= 17:
        return 1.0
    return max(0.0, 1 - min(abs(fk - 9), abs(fk - 17)) / 8)


def cmd_check(a, quiet=False):
    meta, rew = load(a.workdir, a.rewrite)
    new = merged(meta, rew)
    res = scorer.grade(new)
    ids = [i for i in meta['prose_ids'] if i in rew]
    orig = {p['id']: p['text'] for p in meta['paras']}
    sims = []
    per = []
    if ids and lm.available():
        for i in ids:
            s = lm.similarity(orig[i], rew[i])
            sims.append(s)
            per.append((i, s))
    w0 = sum(len(words(orig[i])) for i in meta['prose_ids'])
    w1 = sum(len(words(rew.get(i, orig[i]))) for i in meta['prose_ids'])
    ratio = w1 / max(w0, 1)
    cos = sum(sims) / len(sims) if sims else 1.0
    bypass = 1 - res['overall']
    meaning = lm.benchmark_meaning(cos)
    read = readability(' '.join(rew.get(i, orig[i]) for i in meta['prose_ids']))
    pen = 0
    pen += sum(1 for _, s in per if s < lm.MEANING_DRIFT)
    pen += 1 if ratio > 1.4 or ratio < 0.6 else 0
    pen += 2 if not rew else 0
    composite = max(0, min(100, 42 * bypass + 32 * meaning + 16 * read + 10 * 0.5 - pen))
    by = {}
    for s in res['sentences']:
        by.setdefault(s['para'], []).append(s)
    still = []
    for i in meta['prose_ids']:
        for s in by.get(i, []):
            if s['prob'] >= 0.6:
                still.append(dict(para=i, ai=round(s['prob'] * 100), sentence=s['text'], why=s['reasons'][:4]))
    out = dict(
        before=round(meta['before']['overall'] * 100), after=round(res['overall'] * 100), verdict=res['verdict'],
        families={k: round(v * 100) for k, v in res['families'].items()},
        flagged=f"{res['n_flagged']}/{res['n_sentences']}",
        sentence_len_cv=round(res['style']['sent_len_cv'], 2),
        ai_signature_words_per_100w=round(res['style']['sig_words'], 2),
        meaning_cosine=round(cos, 3), low_meaning_paragraphs=[dict(para=i, cos=round(s, 3)) for i, s in per if s < lm.MEANING_WARN],
        length_ratio=round(ratio, 2),
        benchmark_estimate=dict(composite=round(composite, 1), bypass=round(bypass * 100, 1),
                                meaning=round(meaning * 100, 1), readability=round(read * 100, 1), penalty=-pen,
                                note='aihumanizerbenchmark.com v1.3 weights 42/32/16/10; bypass estimated by GetBY Grade'),
        still_flagged=still[:25])
    if not quiet:
        print(json.dumps(out, indent=1, ensure_ascii=False))
    return out, res


TOK = re.compile(r'\s+|[^\s]+')


def diff_runs(old, new, min_keep=3):
    """Phrase-level diff: unchanged stretches shorter than `min_keep` words between two edits are folded into the
    edit, so the changes copy reads as whole replaced phrases instead of word confetti."""
    a, b = TOK.findall(old), TOK.findall(new)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    blocks = []  # [kind, old_text, new_text]
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        ta, tb = ''.join(a[i1:i2]), ''.join(b[j1:j2])
        if op == 'equal':
            blocks.append(['eq', ta, tb])
        else:
            blocks.append(['chg', ta, tb])
    merged = []
    for i, blk in enumerate(blocks):
        short_eq = (blk[0] == 'eq' and len(blk[1].split()) < min_keep and 0 < i < len(blocks) - 1)
        if (blk[0] == 'chg' or short_eq) and merged and merged[-1][0] == 'chg':
            merged[-1][1] += blk[1]
            merged[-1][2] += blk[2]
        elif short_eq:
            merged.append(['chg', blk[1], blk[2]])
        else:
            merged.append(list(blk))
    out = []
    for kind, ta, tb in merged:
        if kind == 'eq':
            out.append(('eq', ta))
            continue
        # keep surrounding whitespace outside the coloured runs
        lead = re.match(r'\s*', ta).group(0) if ta.strip() else ''
        if ta.strip():
            out.append(('del', ta.strip()))
        if tb.strip():
            out.append(('ins', (' ' if ta.strip() else '') + tb.strip()))
        trail = re.search(r'\s*$', tb or ta).group(0)
        if trail:
            out.append(('eq', trail))
    return out


def write_runs(d, par, segs, font, show_deletions=True):
    for kind, txt in segs:
        if kind == 'eq':
            r = par.add_run(txt)
        elif kind == 'ins':
            r = dx.run(par, txt, hl='insert')
        else:
            if not show_deletions or not txt.strip():
                continue
            r = dx.run(par, txt, strike=True, color='C00000')
        dx.apply_font(r, font)


def replace_text(par, text, font):
    for r in list(par.runs):
        r._element.getparent().remove(r._element)
    r = par.add_run(text)
    dx.apply_font(r, font)


def cmd_finalize(a):
    import docx
    out, res = cmd_check(a, quiet=True)
    meta, rew = load(a.workdir, a.rewrite)
    for i in meta['locked']:
        rew.pop(i, None)
    od = meta['out_dir']
    name = meta['name']
    changes_path = unique_path(os.path.join(od, f'{name} - GetBY (changes).docx'))
    clean_path = unique_path(os.path.join(od, f'{name} - GetBY (clean).docx'))
    orig = {p['id']: p['text'] for p in meta['paras']}
    if meta['kind'] == 'docx':
        dc = docx.Document(meta['src'])
        dn = docx.Document(meta['src'])
        for i, (pc, pn) in enumerate(zip(dc.paragraphs, dn.paragraphs)):
            if i in rew and rew[i] != orig.get(i):
                font = dx.base_font(pc)
                segs = diff_runs(orig[i], rew[i])
                for r in list(pc.runs):
                    r._element.getparent().remove(r._element)
                write_runs(dc, pc, segs, font)
                replace_text(pn, rew[i], font)
    else:
        dc, dn = dx.new_doc(), dx.new_doc()
        from common import is_heading
        for p in meta['paras']:
            t = p['text']
            if not t.strip():
                continue
            if is_heading(p) and p['id'] not in rew:
                dc.add_heading(t, 2); dn.add_heading(t, 2)
                continue
            pc, pn = dc.add_paragraph(), dn.add_paragraph()
            if p['id'] in rew and rew[p['id']] != t:
                write_runs(dc, pc, diff_runs(t, rew[p['id']]), {})
                pn.add_run(rew[p['id']])
            else:
                pc.add_run(t); pn.add_run(t)
    # change log appended to the changes copy only
    dc.add_page_break()
    dc.add_heading('GetBY change summary', 1)
    dx.legend(dc, [('insert', 'Inserted / rewritten text')])
    p = dc.paragraphs[-1]
    r = p.add_run(' deleted text '); r.font.strike = True
    rows = [['Measure', 'Before', 'After'],
            ['GetBY AI probability', f"{out['before']}%", f"{out['after']}%"],
            ['Verdict', meta['before']['verdict'], out['verdict']],
            ['Flagged sentences', f"{meta['before']['n_flagged']}/{meta['before']['n_sentences']}", out['flagged']],
            ['Sentence-length variation (burstiness)', f"{meta['before']['sent_len_cv']:.2f}", f"{out['sentence_len_cv']:.2f}"],
            ['Meaning preserved (embedding cosine)', '-', f"{out['meaning_cosine']:.3f}"],
            ['Length ratio (after/before words)', '1.00', f"{out['length_ratio']:.2f}"],
            ['Benchmark-style composite (est.)', '-', f"{out['benchmark_estimate']['composite']}"]]
    for k, v in res['families'].items():
        b = meta['before']['families'].get(k)
        rows.append([f'Detector family: {k}', f'{round(b * 100)}%' if b is not None else '-', f'{round(v * 100)}%'])
    dx.table(dc, rows)
    dc.add_paragraph(f'Paragraphs rewritten: {sum(1 for i in rew if rew[i] != orig.get(i))}. '
                     f'Locked (footnotes/fields/links, left untouched): {len(meta["locked"])}. '
                     'Scores are GetBY estimates of how detector methods weigh the text; no tool can guarantee a '
                     'specific detector result.')
    dc.save(changes_path)
    dn.save(clean_path)
    out.update(changes_doc=changes_path, clean_doc=clean_path)
    print(json.dumps({k: out[k] for k in ('before', 'after', 'verdict', 'flagged', 'meaning_cosine', 'length_ratio',
                                         'benchmark_estimate', 'changes_doc', 'clean_doc')}, indent=1,
                     ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare'); p.add_argument('path', nargs='?'); p.add_argument('--text-file')
    p.add_argument('--name'); p.add_argument('--out')
    for c in ('check', 'finalize'):
        q = sub.add_parser(c); q.add_argument('workdir'); q.add_argument('rewrite')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        src = a.path or a.text_file
        if not src or not os.path.exists(src):
            print(json.dumps(dict(error=f'File not found: {src}'))); sys.exit(1)
        cmd_prepare(a)
    elif a.cmd == 'check':
        cmd_check(a)
    else:
        cmd_finalize(a)


if __name__ == '__main__':
    main()
