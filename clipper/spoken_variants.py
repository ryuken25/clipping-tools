"""Spelling variants of the same SPOKEN Indonesian word (gak / nggak / enggak, gue / gua, lu / lo, tau / tahu ...).

One table, used wherever a plan's quote has to be found in the words that were heard (caption_asr pass comparison, fx_justify trigger quotes, hook_engine / ai_director quote
matching).  `canon(token)` maps any variant to ONE representative so 'gak' and 'nggak' compare equal; it never changes what is shown on screen.  Matching through the
table is a FALLBACK after the exact match and is always recorded (`fuzzy` note in the justification) - it does not loosen the justification rules (the trigger words must still
be aligned, not ragu, and in the beat).
"""
from __future__ import annotations

import re

VARIANT_GROUPS = [
    ("nggak", "gak", "ga", "enggak", "ngga", "ngak", "nggk", "gk", "engga", "tidak"), ("gue", "gua", "gw"), ("lu", "lo", "loe", "elu"),
    ("tahu", "tau"), ("sudah", "udah", "udh"), ("kalau", "kalo", "klo"), ("saja", "aja"), ("memang", "emang", "emg"),
    ("bagaimana", "gimana"), ("banget", "bgt"), ("sama", "sm"), ("yang", "yg"), ("dengan", "dgn"), ("simpan", "simpen"), ("umpetin", "umpetin"),
    ("sebenarnya", "sebenernya"), ("cuma", "cuman"), ("bukan", "bkn"), ("terus", "trus"),
]
_VAR = {w: g[0] for g in VARIANT_GROUPS for w in g}


def canon(token: str) -> str:
    """lower-case alphanumeric token -> the representative of its variant group (itself when it has none)."""
    n = re.sub(r"[^0-9a-z]", "", str(token).lower())
    return _VAR.get(n, n)
