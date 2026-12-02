"""Shared paths for the GetBY build scripts. Override with environment variables if your layout differs.

GETBY_ENGINE  engine folder of the installed skill   (default ~/.claude/skills/getby/engine)
GETBY_DATA    raw downloaded data sets                (default <repo>/data, i.e. next to build/)
"""
import os, sys

B = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.environ.get('GETBY_ENGINE', os.path.join(os.path.expanduser('~'), '.claude', 'skills', 'getby', 'engine'))
D = os.environ.get('GETBY_DATA', os.path.join(os.path.dirname(B), 'data'))
if ENGINE not in sys.path:
    sys.path.insert(0, ENGINE)
