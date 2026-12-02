"""Word (.docx) output helpers shared by Grade, SpellCheck and GetBy."""
import docx
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

COLORS = dict(high=WD_COLOR_INDEX.RED, medium=WD_COLOR_INDEX.YELLOW, low=WD_COLOR_INDEX.TURQUOISE,
              insert=WD_COLOR_INDEX.BRIGHT_GREEN, spell=WD_COLOR_INDEX.PINK, grammar=WD_COLOR_INDEX.TURQUOISE,
              style=WD_COLOR_INDEX.YELLOW)
AUTHOR = 'GetBY'


def new_doc():
    d = docx.Document()
    st = d.styles['Normal']
    st.font.name = 'Calibri'
    st.font.size = Pt(11)
    return d


def run(par, text, hl=None, bold=False, italic=False, strike=False, color=None, size=None):
    r = par.add_run(text)
    if hl is not None:
        r.font.highlight_color = COLORS.get(hl, hl)
    r.bold = bold or None
    r.italic = italic or None
    if strike:
        r.font.strike = True
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    if size:
        r.font.size = Pt(size)
    return r


def comment(d, runs, text):
    try:
        d.add_comment(runs, text=text, author=AUTHOR, initials='GB')
    except Exception:
        pass  # older python-docx: silently skip comments


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement('w:shd')
    s.set(qn('w:val'), 'clear'); s.set(qn('w:color'), 'auto'); s.set(qn('w:fill'), hex_fill)
    tcPr.append(s)


def table(d, rows, header=True, widths=None, fills=None):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = 'Light Grid Accent 1' if 'Light Grid Accent 1' in [s.name for s in d.styles] else 'Table Grid'
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = ''
            p = c.paragraphs[0]
            rr = p.add_run(str(v))
            rr.font.size = Pt(9.5)
            if header and i == 0:
                rr.bold = True
            if fills and (i, j) in fills:
                shade(c, fills[(i, j)])
    return t


def legend(d, items):
    p = d.add_paragraph()
    run(p, 'Legend:  ', bold=True)
    for hl, label in items:
        run(p, f' {label} ', hl=hl)
        run(p, '   ')
    return p


def copy_paragraph_format(src_par, dst_par):
    dst_par.style = src_par.style
    dst_par.paragraph_format.alignment = src_par.paragraph_format.alignment


def base_font(par):
    """Font props of the first run, for re-applying to rewritten text."""
    for r in par.runs:
        if r.text.strip():
            return dict(name=r.font.name, size=r.font.size, bold=r.bold, italic=r.italic)
    return {}


def apply_font(r, f):
    if not f:
        return
    if f.get('name'):
        r.font.name = f['name']
    if f.get('size'):
        r.font.size = f['size']
