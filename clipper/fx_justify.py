"""fx_justify: rule validator for SFX justifications (KUALITAS WP2, spec c.3 / c.4).

Contract (pure functions, no I/O, no model calls):

    validate_sfx(items, words_clip, beats, cuts_out=None, *, intent_rules=None, extra_blocks=None,
                 min_gap_s=None) -> (keep, dropped)

All times are ABSOLUTE SOURCE seconds (same clock as plan["sfx"][].t and plan["beats"]).

items       list of plan["sfx"] dicts:
            {"id","t","kind","src":"director"|"user","beat_id","pinned"?,"category"?,"rank"?,
             "justify": {"beat_role","intent","trigger":{"text","s","e","ts_src","ragu"},"offset_s","reason","sound_desc",
                         "laugh_after"?}}
words_clip  aligned words [{"w"|"word"|"text","s"|"start","e"|"end","ts_src"?,"ragu"?}]
beats       beat sheet [{"id"?,"t","end","role","intensity","intent"?,"laugh_after"?}]
cuts_out    source intervals removed by the jump-cut plan [(a, b), ...] (None = no cuts known)

Returns keep (items, each with "status":"keep" and "justify.trigger" filled from the located words) and dropped
(items with "status":"drop", "reject": CODE, "reject_detail": str).  User items (src == "user") are never judged
by the rules except they are kept as-is (they still show up in the review sheet).

Reject codes: tanpa_justifikasi, pemicu_tidak_ditemukan, pemicu_ragu, waktu_salah, di_tengah_kata,
di_potongan, intent_tidak_cocok, lebih_dari_satu_per_beat, jarak.
"""
from __future__ import annotations

import copy
import re
from typing import Iterable

# SFX must land this long after the END of the trigger word (K3.6)
OFFSET_MIN_S = 0.05
OFFSET_MAX_S = 0.20
# the sound body that must not touch the inside of a word
BODY_S = 0.08
# a hit this close to a cut boundary is unreliable (K0 case 4/6)
CUT_MARGIN_S = 0.15
EPS = 1e-3

# word timing sources that are NOT measured audio timing (interpolation is banned in final clips)
FORBIDDEN_TS_SRC = frozenset({"interpolated", "interpolate", "interp", "nearest", "gap_fill", "gapfill", "uniform", "even_split", "even", "guess", ""})

REJECT_CODES = ("tanpa_justifikasi", "pemicu_tidak_ditemukan", "pemicu_ragu", "waktu_salah", "di_tengah_kata", "di_potongan",
                "intent_tidak_cocok", "lebih_dari_satu_per_beat", "jarak")

# category -> allowed intents (None = anything).  DESIGN c.4.  `blocked_with_laugh` categories are refused when the beat has laugh_after.
COMEDY_INTENTS = frozenset({"bercanda", "ejekan", "gagal", "canggung", "kaget"})
INTENT_RULES = {
    "suspense": {"allow": frozenset({"tegang", "misteri"}), "block_if_laugh": True, "block": frozenset({"bercanda", "ejekan"})},
    "comedy_sting": {"allow": COMEDY_INTENTS, "block": frozenset({"haru", "serius"})},
    "whoosh": {"allow": None, "block": frozenset({"haru"})},
}
_COMEDY_KINDS = ("boing", "bonk", "vine_boom", "slide_whistle", "rimshot", "sad_trombone", "womp", "record_scratch", "cartoon", "honk", "squeak", "ba_dum")
_SUSPENSE_KINDS = ("suspense", "tense", "drone", "heartbeat", "horror", "creepy", "ominous", "cricket")
_WHOOSH_KINDS = ("whoosh", "swoosh", "swish", "riser", "transition")

# default min anchor-to-anchor gap (s) per category (mirrors sfx_vibes.DEFAULT_SFX_POLICY, copied so this module stays standalone)
DEFAULT_MIN_GAP_S = {"comedy_sting": 2.5, "whoosh": 0.8, "suspense": 4.0, "other": 1.0}

_TOK = re.compile(r"[a-z0-9']+")


# ----------------------------------------------------------------------------------------------------- small helpers
def _norm(s) -> list[str]:
    return _TOK.findall(str(s or "").lower().replace("’", "'"))


def _wtext(w: dict) -> str:
    return str(w.get("w") if w.get("w") is not None else w.get("word") if w.get("word") is not None else w.get("text") or "")


def _ws(w: dict) -> float:
    return float(w["s"] if "s" in w else w.get("start", 0.0))


def _we(w: dict) -> float:
    return float(w["e"] if "e" in w else w.get("end", 0.0))


def _truthy_ragu(v) -> bool:
    if isinstance(v, (list, tuple, set, dict)):
        return len(v) > 0
    return bool(v)


def category_of_item(item: dict) -> str:
    """suspense | comedy_sting | whoosh | other, from an explicit item category/kind (substring heuristics)."""
    cat = str(item.get("category") or "").lower()
    kind = str(item.get("kind") or "").lower()
    if cat in INTENT_RULES:
        return cat
    if cat in ("sting", "meme") or any(k in kind for k in _COMEDY_KINDS):
        if any(k in kind for k in _SUSPENSE_KINDS):
            return "suspense"
        return "comedy_sting"
    if cat == "ambient" or any(k in kind for k in _SUSPENSE_KINDS) or cat in ("tension", "suspense"):
        return "suspense"
    if cat == "whoosh" or any(k in kind for k in _WHOOSH_KINDS):
        return "whoosh"
    return "other"


def justify_complete(item: dict) -> tuple[bool, str]:
    """(True, "") when every required justification field is filled."""
    j = item.get("justify")
    if not isinstance(j, dict):
        return False, "justify hilang"
    for k in ("beat_role", "reason"):
        if not str(j.get(k) or "").strip():
            return False, f"justify.{k} kosong"
    trig = j.get("trigger")
    if not isinstance(trig, dict) or not str(trig.get("text") or "").strip():
        return False, "justify.trigger.text kosong"
    if item.get("beat_id") in (None, ""):
        return False, "beat_id kosong"
    return True, ""


def _canon_tokens(toks: list[str]) -> list[str]:
    from spoken_variants import canon
    return [canon(t) for t in toks]


def locate_trigger(text: str, words: list[dict], lo: float | None = None, hi: float | None = None, near: float | None = None, *, fuzzy: bool = False) -> list[dict] | None:
    """Find the contiguous words matching `text` (token-normalised) inside [lo, hi] (+- 0.3 s); the match nearest `near` wins.  fuzzy=True compares spelling variants of the same
    spoken word as equal (gak / nggak, gue / gua, lu / lo; spoken_variants): only a fallback after the exact match, the caller records it.
    Returns the matched word dicts or None."""
    toks = _norm(text)
    if not toks:
        return None
    if fuzzy:
        toks = _canon_tokens(toks)
    seq: list[tuple[str, dict]] = []
    for w in words:
        if lo is not None and _we(w) < lo - 0.3:
            continue
        if hi is not None and _ws(w) > hi + 0.3:
            continue
        for t in (_canon_tokens(_norm(_wtext(w))) if fuzzy else _norm(_wtext(w))) or [""]:
            seq.append((t, w))
    n = len(toks)
    found: list[list[dict]] = []
    for i in range(len(seq) - n + 1):
        if [x[0] for x in seq[i:i + n]] == toks:
            ws_, seen = [], set()
            for _, w in seq[i:i + n]:
                if id(w) not in seen:
                    seen.add(id(w)); ws_.append(w)
            found.append(ws_)
    if not found:
        return None
    if near is not None:
        found.sort(key=lambda m: abs(_ws(m[0]) - near))
    return found[0]


def make_justify(beat: dict, trigger_words: list[dict], *, reason: str, intent: str = "", sound_desc: str = "", offset_s: float = 0.10,
                 laugh_after: bool | None = None) -> dict:
    """Helper for the director/beat_fx side: build a `justify` dict from a beat and the located trigger words."""
    first, last = trigger_words[0], trigger_words[-1]
    ts_set = {str(w.get("ts_src") or "") for w in trigger_words}
    ts = "" if len(ts_set) != 1 else next(iter(ts_set))
    out = {"beat_role": beat.get("role"), "intent": intent or beat.get("intent") or "",
           "trigger": {"text": " ".join(_wtext(w) for w in trigger_words), "s": _ws(first), "e": _we(last), "ts_src": ts,
                       "ragu": [_wtext(w) for w in trigger_words if _truthy_ragu(w.get("ragu"))]},
           "offset_s": float(offset_s), "reason": reason, "sound_desc": sound_desc}
    la = laugh_after if laugh_after is not None else beat.get("laugh_after")
    if la is not None:
        out["laugh_after"] = bool(la)
    return out


def intent_compatible(category: str, intent: str, laugh_after: bool, *, rules: dict | None = None, extra_blocks: Iterable | None = None) -> tuple[bool, str]:
    """c.4 compatibility table.  extra_blocks = {(category, intent)} learned from user feedback (feedback_store.learned_blocks)."""
    rules = rules or INTENT_RULES
    intent = (intent or "").lower()
    if extra_blocks and (category, intent) in set(extra_blocks):
        return False, f"{category} + {intent} diblokir oleh aturan editorial (feedback user)"
    r = rules.get(category)
    if not r:
        return True, ""
    if r.get("block_if_laugh") and laugh_after:
        return False, f"{category} dilarang bila ada tawa setelahnya"
    if intent in (r.get("block") or ()):
        return False, f"{category} dilarang untuk intent '{intent}'"
    allow = r.get("allow")
    if allow is not None and intent and intent not in allow:
        return False, f"{category} hanya untuk intent {sorted(allow)}, bukan '{intent}'"
    if allow is not None and not intent:
        return False, f"{category} butuh intent beat"
    return True, ""


def _find_beat(item: dict, beats: list[dict]) -> dict | None:
    bid = item.get("beat_id")
    for b in beats or []:
        if bid is not None and b.get("id") == bid:
            return b
    t = float(item.get("t", 0.0))
    for b in beats or []:
        if float(b.get("t", 0)) - 0.05 <= t <= float(b.get("end", 0)) + 0.5:
            return b
    return None


def _drop(item: dict, code: str, detail: str) -> dict:
    d = copy.deepcopy(item)
    d["status"] = "drop"
    d["reject"] = code
    d["reject_detail"] = detail
    return d


def _check_one(item: dict, words: list[dict], beats: list[dict], cuts_out, rules, extra_blocks) -> tuple[dict | None, tuple[str, str] | None]:
    """Run the per-item rules.  Returns (patched_item, None) or (None, (code, detail))."""
    ok, why = justify_complete(item)
    if not ok:
        return None, ("tanpa_justifikasi", why)
    j = item["justify"]
    beat = _find_beat(item, beats)
    t = float(item["t"])
    lo = float(beat["t"]) if beat else None
    hi = float(beat["end"]) if beat else None
    trig = j["trigger"]
    near = float(trig["s"]) if trig.get("s") is not None else None
    m = locate_trigger(trig["text"], words, lo, hi, near)
    fuzzy_note = None
    if not m or (near is not None and abs(_ws(m[0]) - near) > 0.6):
        # P5 v4 (A): the quote is spelled the way the plan author read it ('gak'), the aligned words spell a variant of the same spoken word ('nggak'): accepted, and recorded
        m2 = locate_trigger(trig["text"], words, lo, hi, near, fuzzy=True)
        if m2 and (near is None or abs(_ws(m2[0]) - near) <= 0.6):
            m = m2
            fuzzy_note = f"'{trig['text']}' ~ '{' '.join(_wtext(w) for w in m2)}' (varian ejaan kata yang sama, waktu {_ws(m2[0]):.2f}-{_we(m2[-1]):.2f})"
        else:
            m = None
    if not m:
        return None, ("pemicu_tidak_ditemukan", f"'{trig['text']}' tidak ada di kata ter-align dalam beat")
    # the located words are authoritative, not the claimed s/e
    t_end = _we(m[-1])
    # tegas lucu 3: a doubtful trigger word (`ragu`) is a WARNING, not a rejection (the word must still exist, aligned, in the beat); the timing must still be measured
    ragu_warn = [w for w in m if _truthy_ragu(w.get("ragu"))] or ([trig] if _truthy_ragu(trig.get("ragu")) else [])
    bad = [w for w in m if str(w.get("ts_src") or "").lower() in FORBIDDEN_TS_SRC]
    if bad:
        what = ", ".join(f"{_wtext(w)}(ts_src={w.get('ts_src')!r})" for w in bad)
        return None, ("pemicu_ragu", f"waktu kata pemicu tidak terukur: {what}")
    # timing: [end + 0.05, end + 0.20]
    off_max = max(OFFSET_MAX_S, float(j.get("offset_max_s") or 0.0))       # tegas lucu 3: the comedy playbook's pause / next-word anchors sit further than 0.20 s after the word
    if not (t_end + OFFSET_MIN_S - EPS <= t <= t_end + off_max + EPS):
        nxt = [w for w in words if _ws(w) >= t_end - EPS and w not in m]
        gap = (min(_ws(w) for w in nxt) - t_end) if nxt else None
        extra = " (celah ke kata berikut < 0,05 dtk, tidak ada slot)" if gap is not None and gap < OFFSET_MIN_S else ""
        return None, ("waktu_salah", f"t={t:.2f} di luar [{t_end + OFFSET_MIN_S:.2f}, {t_end + off_max:.2f}]{extra}")
    for w in words:
        if w in m:
            continue
        if _ws(w) + EPS < t + BODY_S and t < _we(w) - EPS:        # [t, t+0.08] touches the interior of a word
            return None, ("di_tengah_kata", f"jatuh di dalam kata '{_wtext(w)}' ({_ws(w):.2f}-{_we(w):.2f})")
    if t < t_end - EPS:
        return None, ("di_tengah_kata", "sebelum akhir kata pemicu")
    for a, b in cuts_out or []:
        a, b = float(a), float(b)
        if a - EPS <= t <= b + EPS:
            return None, ("di_potongan", f"jatuh di segmen yang dibuang {a:.2f}-{b:.2f}")
        if min(abs(t - a), abs(t - b)) < CUT_MARGIN_S:
            return None, ("di_potongan", f"{min(abs(t - a), abs(t - b)):.2f} dtk dari batas potongan ({a:.2f}-{b:.2f})")
    cat = category_of_item(item)
    intent = str(j.get("intent") or (beat or {}).get("intent") or "")
    laugh = bool(j.get("laugh_after", (beat or {}).get("laugh_after", False)))
    ok, why = intent_compatible(cat, intent, laugh, rules=rules, extra_blocks=extra_blocks)
    if not ok:
        return None, ("intent_tidak_cocok", why)
    out = copy.deepcopy(item)
    out["status"] = "keep"
    out["category"] = cat
    out["justify"]["trigger"].update({"s": _ws(m[0]), "e": t_end, "ts_src": str(m[-1].get("ts_src") or trig.get("ts_src") or ""), "ragu": []})
    out["justify"]["offset_s"] = round(t - t_end, 3)
    if ragu_warn:
        out["justify"]["trigger"]["ragu_warn"] = True
        out["warn"] = list(out.get("warn") or []) + [f"kata pemicu '{out['justify']['trigger'].get('text')}' belum pasti terdengar (ragu): bunyi tetap dipasang"]
    if fuzzy_note:
        out["justify"]["trigger"]["fuzzy"] = fuzzy_note
    if beat is not None and not out.get("beat_id"):
        out["beat_id"] = beat.get("id")
    return out, None


def _rank_key(it: dict):
    """Higher = more worth keeping: pinned, explicit rank, beat intensity, then earlier time."""
    return (1 if it.get("pinned") else 0, float(it.get("rank", 0) or 0), -float(it.get("t", 0)))


def validate_sfx(items: list[dict], words_clip: list[dict], beats: list[dict], cuts_out=None, *, intent_rules: dict | None = None,
                 extra_blocks: Iterable | None = None, min_gap_s: dict | float | None = None) -> tuple[list[dict], list[dict]]:
    """Apply the c.3 rules.  Pure.  Returns (keep, dropped)."""
    keep: list[dict] = []
    dropped: list[dict] = []
    passed: list[dict] = []
    for it in items or []:
        if str(it.get("src") or "director") == "user":
            u = copy.deepcopy(it); u["status"] = "keep"; u["judged"] = False
            keep.append(u)
            continue
        out, err = _check_one(it, words_clip, beats, cuts_out, intent_rules, extra_blocks)
        if err:
            dropped.append(_drop(it, *err))
        else:
            passed.append(out)
    # at most one SFX per beat
    by_beat: dict = {}
    for it in passed:
        by_beat.setdefault(it.get("beat_id"), []).append(it)
    survivors: list[dict] = []
    for bid, grp in by_beat.items():
        grp.sort(key=_rank_key, reverse=True)
        survivors.append(grp[0])
        for lose in grp[1:]:
            dropped.append(_drop(lose, "lebih_dari_satu_per_beat", f"beat {bid} sudah punya SFX {grp[0].get('id') or grp[0].get('kind')}"))
    # min gap between non-pinned SFX (same category family, anchor to anchor)
    survivors.sort(key=lambda x: float(x["t"]))
    placed: list[dict] = list(keep)               # user SFX count as neighbours
    for it in survivors:
        gap_need = _gap_for(it, min_gap_s)
        clash = None
        if not it.get("pinned"):
            for p in placed:
                if abs(float(p["t"]) - float(it["t"])) < gap_need and _same_family(p, it):
                    clash = p
                    break
        if clash is not None:
            dropped.append(_drop(it, "jarak", f"{abs(float(clash['t']) - float(it['t'])):.2f} dtk dari {clash.get('kind')} (min {gap_need:g})"))
        else:
            placed.append(it)
    keep = sorted([p for p in placed], key=lambda x: float(x["t"]))
    dropped.sort(key=lambda x: float(x.get("t", 0)))
    return keep, dropped


def _same_family(a: dict, b: dict) -> bool:
    ca, cb = category_of_item(a), category_of_item(b)
    return ca == cb or {ca, cb} <= {"comedy_sting", "suspense"}


def _gap_for(item: dict, min_gap_s) -> float:
    if isinstance(min_gap_s, (int, float)):
        return float(min_gap_s)
    tbl = dict(DEFAULT_MIN_GAP_S)
    if isinstance(min_gap_s, dict):
        tbl.update(min_gap_s)
    return float(tbl.get(category_of_item(item), tbl["other"]))
