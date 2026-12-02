"""Install GetBY's three skills into Claude Code (~/.claude/skills). Re-run to update.

usage: python install.py [--target DIR]
"""
import argparse, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--target', default=os.path.join(os.path.expanduser('~'), '.claude', 'skills'))
a = ap.parse_args()
os.makedirs(a.target, exist_ok=True)
for name in ('getby', 'grade', 'spellcheck'):
    src = os.path.join(HERE, 'skills', name)
    dst = os.path.join(a.target, name)
    keep = None
    udict = os.path.join(dst, 'engine', 'data', 'user_dictionary.txt')
    if os.path.exists(udict):  # keep the personal spellcheck dictionary across updates
        with open(udict, encoding='utf-8') as f:
            keep = f.read()
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if keep is not None:
        with open(udict, 'w', encoding='utf-8') as f:
            f.write(keep)
    print('installed', dst)
for mod in ('docx', 'spellchecker', 'wordfreq', 'sklearn', 'joblib', 'numpy', 'scipy'):
    try:
        __import__(mod)
    except ImportError:
        print(f'missing Python package for "{mod}": run  pip install -r requirements.txt', file=sys.stderr)
print('Done. Restart Claude Code, then try:  /grade <path to a .docx>')
print('Self-test:  python "' + os.path.join(a.target, 'getby', 'engine', 'selftest.py') + '"')
