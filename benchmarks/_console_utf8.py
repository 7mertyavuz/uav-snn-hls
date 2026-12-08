"""
_console_utf8.py — import-yan-etkisiyle stdout/stderr'i utf-8'e sabitler.

Türkçe Windows konsolu (cp1254) ≥ ≤ → ≡ gibi karakterlerde UnicodeEncodeError verir;
CI'da PYTHONIOENCODING=utf-8 var ama çıplak `python <script>.py` çöküyordu. Bu modülü
en üstte import etmek (`import _console_utf8  # noqa: F401`) sorunu tek satırda çözer.
"""
import sys

for _stream in (sys.stdout, sys.stderr):
    _reconf = getattr(_stream, "reconfigure", None)
    if _reconf is not None:
        try:
            _reconf(encoding="utf-8")
        except Exception:
            pass
