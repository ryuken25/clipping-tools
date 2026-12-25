"""Per-source glossary (names, places, brands, terms) for caption ASR and spelling validation.  WP1 / Kualitas.

Files: data\\glossary\\<source_id>.json
    {"source_id", "version", "updated", "entries": [{"term", "kind", "aliases", "verified", "from", "heard"?}],
     "corrections": [{"ts", "clip_id", "t_src", "wrong", "right", "by"}], "house_spelling": {"gak": "nggak", ...}}

Rules
  * Entries taken from the owner's own metadata (title, tags, channel) are `verified`.  Description n-grams only count when they were also
    HEARD in the transcript >= 2 times (so sponsor brands such as shop names do not leak in).
  * Talent labels like "name-spk_3" are ignored.  Sentence-initial words ("Kan", "Akhirnya") are never names (BAD_NAMES, see names.json F9).
  * `unverified` entries (kind from ASR) are never put in the prompt / hotwords.  They only flag words for review.
  * A correction made by the user (editor) becomes a verified entry and the wrong spelling becomes an alias.

Public API (all functions take the glossary dict `g`, except load/build/add_*, which take a source_id)
    load(source_id) -> g          save(g)                      build(source_id, info, talents=None, transcript_words=None) -> g
    prompt(g) -> str (<= 200 chars, verified person/brand/place only)       hotwords(g) -> str
    lookup(g, token) -> entry | None      is_verified_name(g, token) -> bool      is_unverified_name(g, token) -> bool
    add_correction(source_id, wrong, right, clip_id=None, t_src=None, by="user") -> g
    add_unverified(source_id, heard, by="asr") -> g or None (None when the token is rejected as a non-name)
    multiword_terms(g) -> [[word, ...], ...]      house_spelling(g) -> dict
"""
from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GLOSSARY_DIR = HERE / "data" / "glossary"
PROMPT_MAX_CHARS = 200

# Sentence-initial / filler words that capital letters make look like names (F9: names.json learned "Kan" and "Akhirnya").
BAD_NAMES = {
    "kan", "akhirnya", "jadi", "terus", "trus", "nah", "ya", "yaudah", "iya", "tapi", "karena", "soalnya", "makanya", "kalau", "kalo", "pas",
    "ini", "itu", "dia", "gue", "gua", "lu", "lo", "kita", "kami", "kamu", "aku", "saya", "dan", "atau", "yang", "oke", "ok", "wah", "gila",
    "anjir", "eh", "oh", "hmm", "apa", "siapa", "kenapa", "gimana", "bagaimana", "dulu", "tadi", "nanti", "udah", "sudah", "belum", "emang",
    "memang", "sebenernya", "sebenarnya", "cuma", "cuman", "tapi", "tetep", "tetap", "lagi", "juga", "masih", "pernah", "bisa", "mau", "ada",
}
# Common Indonesian words that appear as single-word tags ("Mobil", "Warna") and must not become glossary names.
COMMON_WORDS = {
    "podcast", "modif", "modifikasi", "mobil", "otomotif", "zombie", "alien", "serangan", "senjata", "persediaan", "perang", "warna", "fungsi",
    "velg", "ban", "bumper", "motor", "rumah", "video", "tips", "review", "tutorial", "vlog", "lucu", "viral", "berita", "musik", "lagu",
    "film", "game", "makanan", "wisata", "bisnis", "uang", "cerita", "kisah", "horor", "komedi", "olahraga", "sepeda", "pintu", "sekut",
    "apocalypse", "gaya", "hidup", "kesehatan", "teknologi", "politik", "agama", "pendidikan", "anak", "keluarga", "cinta", "kerja",
}
BRAND_WORDS = {"suzuki", "toyota", "honda", "yamaha", "kawasaki", "mitsubishi", "daihatsu", "nissan", "mazda", "bmw", "mercedes", "ford", "apple",
               "samsung", "xiaomi", "oppo", "vivo", "google", "tesla", "nike", "adidas", "gopro", "sony", "canon", "nikon"}
PLACE_WORDS = {"jakarta", "bandung", "surabaya", "bali", "jogja", "yogyakarta", "medan", "semarang", "makassar", "new", "york", "tokyo", "jepang",
               "korea", "amerika", "indonesia", "singapura", "malaysia", "london", "paris"}
DEFAULT_HOUSE_SPELLING = {"gak": "nggak", "ga": "nggak", "enggak": "nggak", "ngga": "nggak", "gw": "gue", "gua": "gue"}
_SUFFIXES = ("nya", "lah", "kah", "ku", "mu", "pun")
_TALENT_LABEL = re.compile(r"-spk_\d+$", re.I)


# --------------------------------------------------------------------------- helpers
def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s).lower())


def _strip_suffix(n: str) -> str:
    for suf in _SUFFIXES:
        if n.endswith(suf) and len(n) - len(suf) >= 3:
            return n[: -len(suf)]
    return n


def _path(source_id: str) -> Path:
    sid = re.sub(r"[^\w\-]", "_", str(source_id))
    return GLOSSARY_DIR / f"{sid}.json"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z") or time.strftime("%Y-%m-%dT%H:%M:%S")


def _empty(source_id: str) -> dict:
    return {"source_id": source_id, "version": 0, "updated": _now(), "entries": [], "corrections": [],
            "house_spelling": dict(DEFAULT_HOUSE_SPELLING)}


def _is_junk_term(term: str) -> bool:
    words = [w for w in re.split(r"\s+", term.strip()) if w]
    if not words:
        return True
    if _TALENT_LABEL.search(term):
        return True
    if len(words) == 1 and (_norm(words[0]) in BAD_NAMES or len(_norm(words[0])) < 3):
        return True
    return False


def _find_entry(g: dict, term: str) -> dict | None:
    n = _norm(term)
    for e in g.get("entries", []):
        if _norm(e.get("term", "")) == n or n in {_norm(a) for a in e.get("aliases", [])}:
            return e
    return None


def _kind_of(term: str, in_title: bool, is_channel: bool = False) -> str:
    words = [_norm(w) for w in term.split()]
    if any(re.search(r"\d", w) for w in words):
        return "brand" if len(words) == 1 and re.search(r"[a-z]", words[0]) else "term"
    if any(w in PLACE_WORDS for w in words):
        return "place"
    if any(w in BRAND_WORDS for w in words):
        return "brand"
    if len(words) >= 2 and not any(w in COMMON_WORDS for w in words):
        return "person"
    if is_channel and len(words) >= 2:
        return "person"
    if len(words) == 1 and words[0] not in COMMON_WORDS and (in_title or re.search(r"[A-Z0-9]", term[1:])):
        return "brand"
    return "term"


def _add_entry(g: dict, term: str, kind: str, verified: bool, origin: str, aliases=None, heard=None) -> dict | None:
    term = term.strip()
    if _is_junk_term(term):
        return None
    e = _find_entry(g, term)
    if e is None:
        e = {"term": term, "kind": kind, "aliases": [], "verified": bool(verified), "from": []}
        g["entries"].append(e)
    elif verified and not e.get("verified"):
        e["verified"] = True
        e["kind"] = kind if e.get("kind") in (None, "term", "person") else e["kind"]
    if origin not in e["from"]:
        e["from"].append(origin)
    for a in aliases or []:
        if a and _norm(a) != _norm(e["term"]) and a not in e["aliases"]:
            e["aliases"].append(a)
    if heard:
        hs = e.setdefault("heard", [])
        for h in heard:
            if h not in hs:
                hs.append(h)
    return e


# --------------------------------------------------------------------------- persistence
def load(source_id: str) -> dict:
    p = _path(source_id)
    try:
        g = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(g, dict) and isinstance(g.get("entries"), list):
            g.setdefault("corrections", [])
            g.setdefault("house_spelling", dict(DEFAULT_HOUSE_SPELLING))
            g.setdefault("source_id", source_id)
            g.setdefault("version", 0)
            return g
    except (OSError, ValueError):
        pass
    return _empty(source_id)


def save(g: dict) -> dict:
    """Atomic write (tmp + replace); bumps `version`."""
    g["version"] = int(g.get("version", 0)) + 1
    g["updated"] = _now()
    p = _path(g["source_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.stem + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(g, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return g


# --------------------------------------------------------------------------- build
def _caps_ngrams(text: str) -> list[str]:
    """Capitalised word runs in running text (not at sentence start), e.g. 'Gofar Hilman'.  All-caps text yields nothing."""
    letters = re.sub(r"[^A-Za-z]", "", text)
    if letters and letters.isupper():
        return []
    toks_all = re.findall(r"[A-Za-z][\w'\-]*", text)
    if len(toks_all) >= 4 and sum(t[0].isupper() for t in toks_all) / len(toks_all) >= 0.6 and chr(10) not in text:
        return []                      # Title Case headline: capitals carry no information
    out = []
    for sent in re.split(r"(?<=[.!?\n])\s+", text):
        toks = re.findall(r"[A-Za-z0-9][\w'\-]*", sent)
        run: list[str] = []
        for i, t in enumerate(toks + [""]):
            if t and t[0].isupper() and not (i == 0 and len(toks) > 1 and _norm(t) in BAD_NAMES):
                run.append(t)
            else:
                if run and not (len(run) == 1 and sent.lstrip().startswith(run[0]) and _norm(run[0]) in BAD_NAMES):
                    out.append(" ".join(run))
                run = []
    return out


def learn_names(words, min_count: int = 2) -> list[dict]:
    """Names learned from capitalisation in a full transcript (replaces the old sentence-initial learner of F9): a stem counts when it is
    capitalised in the MIDDLE of a sentence >= min_count times and (almost) never appears in lower case.
    words: flat list of tokens, or a list of segments (list of tokens; the first token of a segment is a sentence start).
    -> [{"term","heard","count"}] most frequent first"""
    segs = words if (words and isinstance(words[0], (list, tuple))) else [words]
    mid: dict[str, int] = {}
    low: dict[str, int] = {}
    total: dict[str, int] = {}
    surf: dict[str, dict[str, int]] = {}
    laugh = re.compile(r"^(ha|he|hi|hu|wk|wkw|kw|xi)+h?$", re.I)
    for seg in segs:
        prev_end = True
        for raw in seg:
            tok = re.sub(r"[^\w'\-]", "", str(raw)).strip("-'")
            if not tok:
                continue
            stem = _strip_suffix(_norm(tok))
            total[stem] = total.get(stem, 0) + 1
            if tok[:1].isupper() and not tok.isupper() and not prev_end:
                mid[stem] = mid.get(stem, 0) + 1
                f = surf.setdefault(stem, {})
                f[tok] = f.get(tok, 0) + 1
            elif tok[:1].islower():
                low[stem] = low.get(stem, 0) + 1
            prev_end = bool(re.search(r"[.?!]$", str(raw).strip()))
    out = []
    for stem, c in mid.items():
        if c < min_count or len(stem) < 4 or stem in BAD_NAMES or stem in COMMON_WORDS or laugh.match(stem):
            continue
        if low.get(stem, 0) > 0.2 * total[stem]:
            continue
        forms = surf[stem]
        base = [f for f in forms if _norm(f) == stem]
        term = max(base or forms, key=lambda f: forms[f])
        term = term[:-3] if (not base and _norm(term).endswith("nya")) else term
        out.append({"term": term, "heard": sorted(forms), "count": c})
    return sorted(out, key=lambda d: -d["count"])


def build(source_id: str, info: dict | None, talents: list | None = None, transcript_words: list[str] | None = None) -> dict:
    """Merge (never overwrite corrections) the glossary of a source from info.json, the talent registry and heard counts.  Idempotent.
    info: {"title","tags","channel","description"}.  talents: list of names or dicts with "name".  transcript_words: all words of the
    full transcript (flat list or list of segments) - confirms description names and teaches capitalised names as UNVERIFIED entries."""
    g = load(source_id)
    info = info or {}
    title = str(info.get("title") or "")
    channel = str(info.get("channel") or info.get("uploader") or "")
    for tag in info.get("tags") or []:
        tag = str(tag).strip()
        if not tag or _is_junk_term(tag):
            continue
        words = tag.split()
        if len(words) == 1 and (_norm(tag) in COMMON_WORDS or _norm(tag) in BAD_NAMES):
            continue
        in_title = _norm(tag) in _norm(title)
        kind = _kind_of(tag, in_title)
        if len(words) == 1 and kind == "term" and not re.search(r"[A-Z0-9]", tag[1:]):
            kind = "term"
        _add_entry(g, tag, kind, True, "info.title" if in_title else "info.tags")
    if channel and not _is_junk_term(channel):
        _add_entry(g, channel, _kind_of(channel, False, True), True, "info.channel")
    for ng in _caps_ngrams(title):
        if len(ng.split()) >= 2 or len(_norm(ng)) >= 4:
            _add_entry(g, ng, _kind_of(ng, True), True, "info.title")
    if transcript_words:
        for nm in learn_names(list(transcript_words)):
            if _find_entry(g, nm["term"]) is None and lookup(g, nm["term"], 0.85, verified=True) is None:
                _add_entry(g, nm["term"], "person", False, "asr_caps", heard=nm["heard"])
        heard = {}
        flat = [x for seg in transcript_words for x in seg] if isinstance(transcript_words[0], (list, tuple)) else transcript_words
        for w in flat:
            n = _norm(w)
            if n:
                heard[n] = heard.get(n, 0) + 1
        desc = "\n".join(ln for ln in str(info.get("description") or "").splitlines()
                         if ln.strip() and not re.search(r"https?://|\bIG\b|@|toko|produk|download|join", ln, re.I))
        for ng in _caps_ngrams(desc):
            parts = [_norm(p) for p in ng.split()]
            if all(heard.get(p, 0) >= 2 for p in parts) and all(p not in COMMON_WORDS for p in parts):
                _add_entry(g, ng, _kind_of(ng, False), True, "info.description")
    for tl in talents or []:
        name = str(tl.get("name") if isinstance(tl, dict) else tl).strip()
        if name and not _TALENT_LABEL.search(name):
            _add_entry(g, name, "person", True, "talents")
    # corrections win over everything built from metadata
    for c in g.get("corrections", []):
        _add_entry(g, c.get("right", ""), "person", True, "user", aliases=[c.get("wrong")])
    return g


# --------------------------------------------------------------------------- prompt / lookup
_PROMPT_KINDS = ("person", "brand", "place")


def _prompt_terms(g: dict) -> list[str]:
    out, seen = [], set()
    for kind in _PROMPT_KINDS:
        for e in g.get("entries", []):
            if e.get("verified") and e.get("kind") == kind and e["term"] not in seen:
                out.append(e["term"])
                seen.add(e["term"])
    return out


def prompt(g: dict) -> str:
    """initial_prompt for Whisper: verified names only, <= 200 chars, order person > brand > place."""
    parts, size = [], 0
    for t in _prompt_terms(g):
        add = len(t) + 2
        if size + add > PROMPT_MAX_CHARS - 1:
            continue
        parts.append(t)
        size += add
    return (", ".join(parts) + ".") if parts else ""


def hotwords(g: dict) -> str:
    return " ".join(_prompt_terms(g)).strip()


def _score(token: str, cand: str) -> float:
    a, b = _norm(token), _norm(cand)
    if not a or not b:
        return 0.0
    best = difflib.SequenceMatcher(None, a, b).ratio()
    sa, sb = _strip_suffix(a), _strip_suffix(b)
    if (sa, sb) != (a, b):
        best = max(best, difflib.SequenceMatcher(None, sa, sb).ratio())
    return best


def lookup(g: dict, token: str, min_ratio: float = 0.8, *, verified: bool | None = None) -> dict | None:
    """Fuzzy match of one token to term / aliases / heard spellings (suffixes -nya/-lah/... ignored).  Multi-word terms match per word.
    verified=True/False restricts the search; None searches all (verified entries win ties)."""
    if not _norm(token) or _norm(token) in BAD_NAMES:
        return None
    best, best_s = None, 0.0
    for e in g.get("entries", []):
        if verified is not None and bool(e.get("verified")) != verified:
            continue
        cands = [e["term"], *e.get("aliases", []), *e.get("heard", [])]
        if " " in e["term"]:
            cands += e["term"].split()
        s = max((_score(token, c) for c in cands), default=0.0)
        s += 0.001 if e.get("verified") else 0.0
        if s > best_s:
            best, best_s = e, s
    return best if best is not None and best_s >= min_ratio else None


def is_verified_name(g: dict, token: str) -> bool:
    return lookup(g, token, verified=True) is not None


def is_unverified_name(g: dict, token: str) -> bool:
    return lookup(g, token, verified=False) is not None and not is_verified_name(g, token)


def multiword_terms(g: dict) -> list[list[str]]:
    return [e["term"].split() for e in g.get("entries", []) if " " in e["term"].strip()]


def house_spelling(g: dict) -> dict:
    return dict(g.get("house_spelling") or DEFAULT_HOUSE_SPELLING)


# --------------------------------------------------------------------------- mutations
def add_correction(source_id: str, wrong: str, right: str, clip_id=None, t_src=None, by: str = "user") -> dict:
    """User fixed a word in the editor: `right` becomes a verified entry, `wrong` an alias.  Saved atomically (version + 1)."""
    g = load(source_id)
    right, wrong = str(right).strip(), str(wrong).strip()
    if not right or _norm(right) == _norm(wrong):
        return g
    g["corrections"].append({"ts": _now(), "clip_id": clip_id, "t_src": t_src, "wrong": wrong, "right": right, "by": by})
    # a previous unverified entry for the wrong spelling is promoted when the right spelling is the same name
    old = lookup(g, wrong, 0.8, verified=False)
    e = _add_entry(g, right, "person", True, "user", aliases=[wrong])
    if old is not None and e is not None and old is not e and not old.get("verified"):
        e["heard"] = sorted(set(e.get("heard", [])) | set(old.get("heard", [])) | {old["term"]})
        g["entries"] = [x for x in g["entries"] if x is not old]
    elif old is e and e is not None:
        e["verified"] = True
    return save(g)


def add_unverified(source_id: str, heard: str, by: str = "asr") -> dict | None:
    """Remember a name-like token that ASR produced but nobody verified.  Never reaches prompt()/hotwords().
    Rejects sentence-initial junk ("Kan", "Akhirnya") and talent labels."""
    token = re.sub(r"[^\w'\-]", "", str(heard))
    token_s = _strip_suffix(_norm(token))
    if not token or _norm(token) in BAD_NAMES or token_s in BAD_NAMES or len(token_s) < 3 or _TALENT_LABEL.search(token):
        return None
    g = load(source_id)
    if is_verified_name(g, token):
        return g
    e = lookup(g, token, 0.8, verified=False)
    if e is None:
        stem = token[: -3] if _norm(token).endswith("nya") and len(token) > 6 else token
        e = _add_entry(g, stem.capitalize(), "person", False, by, heard=[token])
    else:
        hs = e.setdefault("heard", [])
        if token not in hs:
            hs.append(token)
    return save(g)
