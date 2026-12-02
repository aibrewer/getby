"""/grade - detector-style AI-probability report with highlighted sentences.

usage: python grade.py <file.docx|.txt|.md|.pdf> [--out DIR] [--no-lm] [--json-only]
       python grade.py --text-file pasted.txt [--name "My essay"]
"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import utf8_stdout, read_input, out_dir_for, stem_for, unique_path, is_heading, split_sentences
import scorer, docxout as dx

utf8_stdout()

FEATURE_ROWS = [
    # key, label, how detectors read it, direction(+1 means higher = more AI)
    ('lm_ppl', 'Perplexity (GPT-2)', 'Lower = more predictable = more AI-like', -1, 'lm'),
    ('lm_sent_ppl_cv', 'Burstiness (sentence perplexity spread)', 'Lower = flatter = more AI-like', -1, 'lm'),
    ('lm_top10', 'GLTR: share of top-10 tokens', 'Higher = more AI-like', +1, 'lm'),
    ('lm_bino', 'Binoculars score', 'Lower = more AI-like', -1, 'lm'),
    ('sent_len_cv', 'Sentence-length variation', 'Lower = more uniform = more AI-like', -1, 'style'),
    ('sig_words', 'AI-signature words / 100 words', 'Higher = more AI-like', +1, 'style'),
    ('ai_lex', 'AI-typical phrasing density', 'Higher = more AI-like', +1, 'style'),
    ('trans_start', 'Sentences opening with transitions', 'Higher = more AI-like', +1, 'style'),
    ('contractions', 'Contractions / 100 words', 'Lower = more AI-like', -1, 'style'),
    ('t_participle_tail', 'Trailing ", -ing" clauses per sentence', 'Higher = more AI-like', +1, 'style'),
    ('mattr', 'Lexical diversity (MATTR)', 'Mid-high, even = AI-like', 0, 'style'),
]


def build_report(res, paras, src, out_path, name):
    d = dx.new_doc()
    d.add_heading(f'GetBY Grade Report: {name}', 0)
    p = d.add_paragraph()
    pct = round(res['overall'] * 100)
    dx.run(p, f'AI probability: {pct}%   ', bold=True, size=16,
           color='C00000' if pct >= 75 else 'C55A11' if pct >= 45 else '2E7D32')
    dx.run(p, f'({res["verdict"]})', italic=True, size=12)
    d.add_paragraph(f'{res["n_flagged"]} of {res["n_sentences"]} sentences flagged '
                    f'({round(res["flagged_share"] * 100)}% of the text by words). Words graded: {res["n_words"]}. '
                    f'Generated {time.strftime("%Y-%m-%d %H:%M")}.')
    d.add_heading('Detector-family scores', 2)
    fam = res['families']
    rows = [['Detector family', 'What it emulates', 'AI probability']]
    rows.append(['Trained classifier', 'Pangram, Originality.ai, Copyleaks, Turnitin-style supervised models',
                 f'{round(fam["classifier"] * 100)}%'])
    if 'perplexity' in fam:
        rows.append(['Perplexity / burstiness', 'GPTZero (classic), ZeroGPT, Binoculars, GLTR',
                     f'{round(fam["perplexity"] * 100)}%'])
    rows.append(['Stylometric markers', 'Writing-style tells (Kobak 2025, Liang 2024, Wikipedia AI signs)',
                 f'{round(fam["stylometric"] * 100)}%'])
    rows.append(['Overall (ensemble + sentence share)', 'GetBY combined score', f'{pct}%'])
    dx.table(d, rows)
    d.add_heading('What is driving the score', 2)
    rng = scorer.ranges()
    rows = [['Signal', 'This text', 'Typical human', 'Typical AI', 'How detectors read it']]
    for key, label, how, direc, src_k in FEATURE_ROWS:
        val = (res['lm'] or {}).get(key) if src_k == 'lm' else res['style'].get(key)
        if val is None:
            continue
        r = rng.get(key, {})
        if r:
            h, a_ = r['human'], r['ai']
            gap = abs(a_ - h) / (abs(h) + abs(a_) + 1e-9)
            if gap < 0.025:
                how = 'Weak signal in academic text'
            else:
                how = ('Higher' if a_ > h else 'Lower') + ' = more AI-like'
                closer_ai = abs(val - a_) < abs(val - h)
                how += ' (this text: AI side)' if closer_ai else ' (this text: human side)'
        rows.append([label, f'{val:.2f}', f'{r["human"]:.2f}' if r else '-', f'{r["ai"]:.2f}' if r else '-', how])
    dx.table(d, rows)
    d.add_heading('Highlighted text', 2)
    dx.legend(d, [('high', 'High AI probability (80%+)'), ('medium', 'Medium (60-80%)'), ('low', 'Borderline (45-60%)')])
    d.add_paragraph('Hover over or open the margin comments to see why each sentence was flagged.').runs[0].italic = True
    by_para = {}
    for s in res['sentences']:
        by_para.setdefault(s['para'], []).append(s)
    for pa in paras:
        if not pa['text'].strip():
            continue
        if pa['id'] not in by_para:
            if is_heading(pa):
                d.add_heading(pa['text'], 3)
            else:
                q = d.add_paragraph()
                dx.run(q, pa['text'], color='808080')
            continue
        q = d.add_paragraph()
        for s in by_para[pa['id']]:
            lv = scorer.level(s['prob'])
            r = dx.run(q, s['text'], hl=lv)
            dx.run(q, ' ')
            if lv in ('high', 'medium'):
                why = '; '.join(s['reasons']) or 'Overall phrasing/token pattern matches AI training data'
                dx.comment(d, r, f'AI probability {round(s["prob"] * 100)}%. Why: {why}.')
    d.add_heading('Method', 2)
    d.add_paragraph(
        'GetBY Grade reproduces the published techniques used by commercial detectors. It does not call or copy '
        'their proprietary models, so treat the number as an estimate, not a guarantee of what any one '
        'detector will say. Components: (1) a supervised n-gram classifier trained on ~49,000 labeled human/AI '
        'documents from 7 public corpora (gohumanize open-humanizer, HAP-E, artnitolog LLM texts, HC3, '
        'GPT-wiki-intro, MAGE, AI-text detection pile); (2) GPT-2 perplexity, sentence '
        'burstiness, GLTR rank buckets and a Binoculars-style observer/performer ratio; (3) stylometric tells from '
        'Kobak et al. 2025 (excess vocabulary), Liang et al. 2024, and Wikipedia "Signs of AI writing". '
        'Sentences are scored in context (a 3-sentence window), like GPTZero.')
    path = unique_path(out_path)
    d.save(path)
    return path


def summary(res):
    top = sorted(res['sentences'], key=lambda s: -s['prob'])[:8]
    return dict(
        ai_probability=round(res['overall'] * 100), verdict=res['verdict'],
        families={k: round(v * 100) for k, v in res['families'].items()},
        flagged=f'{res["n_flagged"]}/{res["n_sentences"]} sentences',
        key_signals={k: round(v, 2) for k, v in {**res['style'], **(res['lm'] or {})}.items()
                     if k in ('lm_ppl', 'lm_sent_ppl_cv', 'sent_len_cv', 'sig_words', 'trans_start', 'contractions')},
        top_flagged=[dict(prob=round(s['prob'] * 100), text=s['text'][:160], why=s['reasons'][:4]) for s in top
                     if s['prob'] >= 0.45])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', nargs='?')
    ap.add_argument('--text-file')
    ap.add_argument('--name')
    ap.add_argument('--out')
    ap.add_argument('--no-lm', action='store_true')
    ap.add_argument('--json-only', action='store_true')
    a = ap.parse_args()
    src = a.path or a.text_file
    if not src or not os.path.exists(src):
        print(json.dumps(dict(error=f'File not found: {src}'))); sys.exit(1)
    paras, kind = read_input(src)
    res = scorer.grade(paras, use_lm=not a.no_lm)
    if 'error' in res:
        print(json.dumps(res)); sys.exit(1)
    out = summary(res)
    if not a.json_only:
        real_src = a.path if a.path else None
        name = a.name or stem_for(real_src)
        od = a.out or out_dir_for(real_src)
        out['report'] = build_report(res, paras, src, os.path.join(od, f'{name} - GetBY Grade.docx'), name)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
