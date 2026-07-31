"""Ensure repo root is on sys.path so `from scripts.X import Y` works from any cwd."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_root_s = str(_ROOT)
if _root_s not in sys.path:
    sys.path.insert(0, _root_s)
