"""Phrase-aware caption segmenter (WP1 / Kualitas, spec a.4).  Pure function; PIL only to measure text width.

    segment(words, *, max_words=3, font=None, size=96, min_size=64, safe_w=960, max_lines=2, fps=25, hold=0.18, lead=0.04,
            glossary=None, keyword_fn=None, symbols=False) -> [card]

words: clip/output-time dicts {"t": text, "s": start, "e": end, ...extra keys (ragu, ts_src, timing_source, p) are carried along}.
Cards use the same shape as pipeline.v2_build_cards ({"words": [...], "keyword", "start", "end"}) plus "lines", "size", "ragu", "ts_src",
so v4_layout_cards / v2_write_ass keep working.  Each card word gets "text", "start", "end", "shown", "raw", "sentence_end".

Rules
  * never split after a negation (nggak bisa), inside a glossary multi-word name (Gofar Hilman), between a number and its unit,
    between an honorific and a name (Om Ded), or between "yang" and the next word; protected groups may make a 4-word card
  * break at sentence end > pause >= 0.35 s > comma > before a conjunction (terus, tapi, karena, jadi, ...)
  * a card is at most `max_lines` (2) lines and never wider than safe_w: shrink the font down to min_size, then split at an allowed boundary
  * cards never overlap (end <= next start - 1 frame) and never appear more than 0.10 s before the first word's onset
  * words flagged ragu stay on screen (text of pass A); the card carries ragu=True
"""
from __future__ import annotations

import re
from pathlib import Path

NEGATIONS = {"nggak", "gak", "ga", "enggak", "engga", "ngga", "tidak", "tak", "bukan", "jangan", "belum", "ndak", "nda", "gk"}
HONORIFICS = {"om", "pak", "mas", "si", "bu", "bang", "kak", "mbak", "mbok", "bro", "sis", "pakde", "bude", "tante", "mba", "dr", "kang", "teh"}
CONJUNCTIONS = {"terus", "trus", "tapi", "karena", "jadi", "soalnya", "makanya", "kalau", "kalo", "cuma", "padahal", "sedangkan", "sampai"}
UNITS = {"milliar", "miliar", "juta", "ribu", "persen", "triliun", "kali", "tahun", "bulan", "hari", "jam", "menit", "detik", "kg", "km", "meter",
         "rupiah", "dolar", "orang", "biji", "buah", "ekor", "lembar", "ratus", "puluh", "juta", "cm"}
MAX_PROTECTED_WORDS = 4
PAUSE_BREAK_S = 0.35
HARD_GAP_S = 0.5
MAX_LEAD_S = 0.10


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s).lower())


def _clean_token(text: str, symbols: bool = False) -> str:
    if symbols:
        return re.sub(r"[^\w?!'\-%+$.,]", "", text, flags=re.UNICODE).strip(".,").upper()
    # a dot BETWEEN digits stays ("5.30" is a clock time; "530" reads as a number): every other dot is dropped as before
    return re.sub(r"[^\w?!'\-.]|(?<!\d)\.|\.(?!\d)", "", text, flags=re.UNICODE).strip("-'").upper() if not text.strip().startswith("[") else ""


def _font_path() -> Path:
    import os
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for file in ("ariblk.ttf", "bahnschrift.ttf", "arialbd.ttf", "arial.ttf"):
        if (windows / file).is_file():
            return windows / file
    return windows / "arial.ttf"


class _Measure:
    """text width in px at a given size; falls back to a rough estimate when no font file exists."""

    def __init__(self, font):
        self.font_file = font if font else None
        self._cache: dict = {}
        self._ok = True
        try:
            from PIL import ImageFont  # noqa: F401
            if self.font_file is None:
                self.font_file = str(_font_path())
            if not Path(self.font_file).is_file():
                self._ok = False
        except Exception:  # noqa: BLE001
            self._ok = False

    def width(self, text: str, size: int) -> float:
        if not self._ok:
            return len(text) * size * 0.68
        key = size
        f = self._cache.get(key)
        if f is None:
            from PIL import ImageFont
            f = self._cache[key] = ImageFont.truetype(str(self.font_file), size)
        return float(f.getlength(text))


def _protected_pairs(toks: list[dict], glossary_terms: list[list[str]]) -> list[bool]:
    """glue[i] True means token i must stay on the same card as token i+1."""
    n = len(toks)
    glue = [False] * max(0, n - 1)
    norms = [_norm(t["raw"]) for t in toks]
    for i in range(n - 1):
        a, b = norms[i], norms[i + 1]
        if toks[i]["sentence_end"] or toks[i + 1]["start"] - toks[i]["end"] >= PAUSE_BREAK_S:
            continue                        # a sentence end or a pause is always a legal break, whatever the word is
        if a in NEGATIONS or a == "yang":
            glue[i] = True
        elif a in HONORIFICS and not toks[i]["sentence_end"]:
            glue[i] = True
        elif a.isdigit() and b in UNITS:
            glue[i] = True
        elif a in {"gak", "nggak", "ga"} and b == "usah":
            glue[i] = True
    for term in glossary_terms:
        tn = [_norm(w) for w in term]
        k = len(tn)
        for i in range(n - k + 1):
            if norms[i:i + k] == tn:
                for j in range(i, i + k - 1):
                    glue[j] = True
    return glue


def _groups(toks: list[dict], glue: list[bool]) -> list[list[int]]:
    groups: list[list[int]] = []
    cur: list[int] = []
    for i in range(len(toks)):
        cur.append(i)
        if i >= len(glue) or not glue[i]:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    out: list[list[int]] = []
    for g in groups:
        while len(g) > MAX_PROTECTED_WORDS:      # a runaway chain is cut at the 4th word (nearest group boundary available)
            out.append(g[:MAX_PROTECTED_WORDS])
            g = g[MAX_PROTECTED_WORDS:]
        out.append(g)
    return out


def _lines_options(shown: list[str], glue_inner: list[bool]) -> list[list[list[int]]]:
    """Possible 1 or 2 line layouts (indices) honouring the no-split pairs."""
    n = len(shown)
    opts = [[list(range(n))]]
    for k in range(1, n):
        if not glue_inner[k - 1]:
            opts.append([list(range(k)), list(range(k, n))])
    return opts


def _best_layout(shown: list[str], glue_inner: list[bool], meas: _Measure, base: int, floor: int, safe_w: float, max_lines: int):
    """(size, lines, fits) searching font sizes base..floor.  One line at the largest size wins, else the most balanced 2-line split."""
    opts = [o for o in _lines_options(shown, glue_inner) if len(o) <= max_lines]
    for size in range(base, floor - 1, -4):
        best, best_w = None, 1e9
        for lines in opts:
            w = max(meas.width(" ".join(shown[i] for i in ln), size) for ln in lines)
            if w <= safe_w and len(lines) == 1:
                return size, lines, True
            if w < best_w:
                best, best_w = lines, w
        if best is not None and best_w <= safe_w:
            return size, best, True
    return floor, opts[-1] if opts else [list(range(len(shown)))], False


def segment(words: list[dict], *, max_words: int = 3, font: str | None = None, size: int = 96, min_size: int = 80, safe_w: float = 960,
            max_lines: int = 2, fps: float = 25.0, hold: float = 0.18, lead: float = 0.04, glossary: dict | list | None = None,
            keyword_fn=None, symbols: bool = False) -> list[dict]:
    if isinstance(glossary, dict):
        import glossary as _G
        terms = _G.multiword_terms(glossary)
    else:
        terms = [list(t) for t in (glossary or [])]
    frame = 1.0 / float(fps)
    toks: list[dict] = []
    for w in words or []:
        text = str(w.get("t", w.get("text", "")))
        if not text or text.startswith("["):
            continue
        shown = _clean_token(text, symbols)
        if not shown:
            continue
        s = float(w["s"] if "s" in w else w["start"])
        e = float(w["e"] if "e" in w else w["end"])
        toks.append({**w, "text": text, "raw": text, "shown": shown, "start": s, "end": e, "sentence_end": bool(re.search(r"[.?!]$", text)),
                     "comma": bool(re.search(r"[,;:]$", text))})
    if not toks:
        return []
    glue = _protected_pairs(toks, terms)
    groups = _groups(toks, glue)

    # ---- pack groups into cards
    cards: list[list[int]] = []
    for gi, grp in enumerate(groups):
        if not cards:
            cards.append(list(grp))
            continue
        cur = cards[-1]
        last, first = toks[cur[-1]], toks[grp[0]]
        gap = first["start"] - last["end"]
        brk = (len(cur) + len(grp) > max_words and len(cur) >= 1) \
            or gap >= PAUSE_BREAK_S or last["sentence_end"] or last["comma"] \
            or (_norm(first["raw"]) in CONJUNCTIONS and len(cur) >= 1)
        if brk:
            cards.append(list(grp))
        else:
            cur.extend(grp)

    def tiny(card):
        if len(card) != 1:
            return False
        core = toks[card[0]]["shown"].strip("?!")
        return len(core) <= 2 or (len(core) <= 3 and not toks[card[0]]["sentence_end"])

    changed = True
    while changed:
        changed = False
        for ci, card in enumerate(cards):
            if not tiny(card):
                continue
            nxt = cards[ci + 1] if ci + 1 < len(cards) else None
            prv = cards[ci - 1] if ci > 0 else None
            if nxt and len(card) + len(nxt) <= max_words and toks[nxt[0]]["start"] - toks[card[-1]]["end"] < PAUSE_BREAK_S \
                    and not toks[card[-1]]["sentence_end"]:
                cards[ci + 1] = card + nxt
                del cards[ci]
                changed = True
                break
            if prv and len(prv) + len(card) <= max_words and toks[card[0]]["start"] - toks[prv[-1]]["end"] < PAUSE_BREAK_S \
                    and not toks[prv[-1]]["sentence_end"]:
                prv.extend(card)
                del cards[ci]
                changed = True
                break

    meas = _Measure(font)

    # ---- width control: lay out, split a too-wide card at an allowed boundary
    laid: list[tuple[list[int], int, list[list[int]]]] = []
    queue = list(cards)
    while queue:
        card = queue.pop(0)
        shown = [toks[i]["shown"] for i in card]
        glue_inner = [bool(glue[i]) if i < len(glue) else False for i in card[:-1]]
        sz, lines, fits = _best_layout(shown, glue_inner, meas, size, min_size, safe_w, max_lines)
        if not fits and len(card) > 1:
            cuts = [k for k in range(1, len(card)) if not glue_inner[k - 1]]
            if cuts:
                k = min(cuts, key=lambda c: abs(c - len(card) / 2))
                queue[0:0] = [card[:k], card[k:]]
                continue
        if not fits:      # a protected group / single word that cannot fit above min_size: shrink down to 64
            sz, lines, fits = _best_layout(shown, glue_inner, meas, min(size, min_size), 64, safe_w, max_lines)
        laid.append((card, sz, lines))

    # ---- timing: no overlap, no early appearance
    out: list[dict] = []
    for ci, (card, sz, lines) in enumerate(laid):
        ws = [dict(toks[i]) for i in card]
        first, last = ws[0], ws[-1]
        start = max(first["start"] - lead, first["start"] - MAX_LEAD_S)
        end = last["end"] + hold
        if ci + 1 < len(laid):
            nstart = toks[laid[ci + 1][0][0]]["start"] - lead
            end = min(end, nstart - frame)
        if end < start + frame:
            end = start + frame
        card_d = {"words": ws, "keyword": None, "start": round(start, 3), "end": round(end, 3), "lines": lines, "size": sz,
                  "ragu": any(bool(w.get("ragu")) for w in ws), "ts_src": sorted({str(w.get("ts_src", "")) for w in ws if w.get("ts_src")})}
        if keyword_fn is not None:
            try:
                card_d["keyword"] = keyword_fn(ws)
            except Exception:  # noqa: BLE001
                card_d["keyword"] = None
        out.append(card_d)

    # resolve any residual overlap (e.g. a word that ends after the next one starts)
    for i in range(len(out) - 1):
        a, b = out[i], out[i + 1]
        if a["end"] > b["start"] - frame * 0.999:
            a["end"] = round(max(a["start"] + frame, b["start"] - frame), 3)
            if a["end"] > b["start"] - frame * 0.999:      # still overlapping: push the next card's start instead (never before its word)
                b["start"] = round(min(a["end"] + frame, b["words"][0]["start"]), 3)
    return out


def validate_cards(cards: list[dict], *, safe_w: float = 960, font: str | None = None, fps: float = 25.0, max_lines: int = 2) -> list[str]:
    """Self-check used by tests and by the review sheet: returns a list of problems (empty = fine)."""
    probs: list[str] = []
    frame = 1.0 / fps
    meas = _Measure(font)
    for i, c in enumerate(cards):
        ws = c["words"]
        if len(c.get("lines", [[0]])) > max_lines:
            probs.append(f"card {i}: more than {max_lines} lines")
        shown = [w["shown"] for w in ws]
        for ln in c.get("lines", []):
            if meas.width(" ".join(shown[k] for k in ln), c.get("size", 96)) > safe_w + 1 and c.get("size", 96) > 64:
                probs.append(f"card {i}: line wider than {safe_w}")
        if c["start"] < ws[0]["start"] - MAX_LEAD_S - 1e-6:
            probs.append(f"card {i}: appears > {MAX_LEAD_S}s before its first word")
        if i + 1 < len(cards) and c["end"] > cards[i + 1]["start"] - frame * 0.99:
            probs.append(f"card {i}: overlaps next card")
    # forbidden boundaries between cards
    for i in range(len(cards) - 1):
        a = cards[i]["words"][-1]
        na = _norm(a["raw"])
        if na in NEGATIONS or na == "yang":
            probs.append(f"card {i}: ends with '{a['raw']}' (negation/yang split from its next word)")
    return probs
