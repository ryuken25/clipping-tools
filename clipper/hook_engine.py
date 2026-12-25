"""Hook engine v2: pure rules around the director's opening decision and beat sheet (no network, no ffmpeg, no model calls).

The LLM only SCORES opening-line candidates (rubric 0-5 with verbatim evidence) and LABELS beats.  Everything else is decided here, so it can be
tested without a model and so the same document can be written by the LLM director or by an external brain (P5 `--director-json`).

Public API
    timing_quality(words, transcript_meta)      -> "whisper" | "vtt" | "interpolated" | "none"
    build_units(words, cs, ce, ...)             -> sentence units around the clip   (+ units_prompt, cap_units)
    length_score(dur) / total(scores)           -> rubric helpers
    validate_opening_raw(raw, units, words, ..) -> (openers, drops)
    validate_hooks_v2(raw_hooks, cw, openers, ..) -> (hooks, drops)
    is_fragment / title_consistency / title_audio_verdict
    teaser_span(opener, words)                  -> (from_s, to_s) | None
    decide_opening(openers, ...)                -> decision dict ("none" | "move_start" | "teaser")
    recompute_decision(director, new_start, new_end, ...)   (user changed the range, no LLM)
    validate_beats(raw, words, s, e, ...)       -> (beats, drops)
    load_examples / examples_block / examples_version / add_example   (few-shot data/hook_examples.json)
    validate_director(doc, words, cand)         -> list of error strings (JSON Schema draft-07 + semantic rules)
    compact(director)                           -> small dict for plan["director"] / the Review page

All times are SOURCE seconds.  Comments are English, user-facing strings (`reason`, drops) are Indonesian.
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLES_PATH = HERE / "data" / "hook_examples.json"
SCHEMA_PATH = HERE / "schema" / "director_v2.schema.json"
LOG = logging.getLogger("hook_engine")

RUBRIC_ITEMS = ("kejutan", "konflik", "pertanyaan", "detail", "mandiri", "nama")            # scored by the model
COMPUTED_ITEMS = ("reaksi", "tawa", "payoff")                                               # measured here from speakers / laughs, never asked from the model
SCORE_KEYS = RUBRIC_ITEMS + ("panjang",) + COMPUTED_ITEMS                                   # panjang is computed here too
# hook study: second voice <= 3 s, audible laugh, a named person and a quick payoff are what the strong openers share
WEIGHTS = {"kejutan": 0.18, "konflik": 0.14, "pertanyaan": 0.10, "detail": 0.08, "mandiri": 0.14, "panjang": 0.06,
           "reaksi": 0.12, "tawa": 0.08, "nama": 0.05, "payoff": 0.05}
WEIGHTS_V1 = {"kejutan": 0.25, "konflik": 0.15, "pertanyaan": 0.15, "detail": 0.15, "mandiri": 0.20, "panjang": 0.10}   # documents written before the study
# a first word that leans on earlier talk: mandiri is cut in code (not only by the prompt); CONTEXT words need a little less cutting
CONNECTIVE_START = frozenset("jadi harusnya soalnya tapi nah terus oke kemudian makanya ceritanya melanjutkan dan karena".split())
CONTEXT_START = frozenset("dia itu mereka tadi".split())
REPLY_START = re.compile(r"^(hah|haa+h?|hmm+|enggak|nggak|ngga|gak|iya|ya|gatau|nggak tau|gak tau|apa|ha|lah|loh)\b", re.I)
ROLES = ("hook", "setup", "build", "reveal", "punchline", "final_punchline", "kaget", "canggung", "fail", "emosional", "transisi")
ROLE_PRIORITY = ("final_punchline", "kaget", "reveal", "punchline", "canggung", "fail", "emosional", "hook", "build", "setup", "transisi")
ANGLES = ("kutipan_kuat", "penasaran", "konflik", "konteks")
FX_MODES = ("auto", "sfx_only", "vfx_only", "none")
LONG_BEAT_ROLES = ("setup", "build", "emosional")        # may last up to 12 s, the others up to 8 s
SENTENCE_END = re.compile(r"[.?!…][\"'”’)\]]*$")
NONSPEECH = re.compile(r"^\[[^\]]*\]$")                  # [tertawa] [berdehem] ...: never part of a unit

# every tunable number lives here so a test (or P5 calibration) can read it
THRESHOLDS = {
    "title_match_min": 0.5,          # share of content title tokens the viewer must hear in the first seconds
    "consistent_min": 0.5,           # hook.consistency >= this -> consistent_with_opener
    "fuzzy_ratio": 0.75,             # difflib ratio of two tokens that are both >= fuzzy_min_len chars
    "fuzzy_min_len": 4,
    "interpolated_ratio": 0.80,      # share of touching word pairs above which timings count as interpolated
    "evidence_thr": 0.85,
    "max_opener_dur": 6.0,
    "min_beat_s": 0.2,
    "overlap_tol": 0.05,
    "monolog_max_s": 5.0,            # an opener longer than this with no second voice is not eligible (unless a clash + a named person)
    "reaksi_fast_s": 3.0,            # a second voice within this many seconds of the opener start = full marks
    "reaksi_slow_s": 5.0,
    "tawa_window_s": 15.0,           # laughs searched after the opener start
    "payoff_max_s": 8.0,             # the first payoff (laugh / punchline / reveal) should land within this
}

_ad_mod = None


def _ad():
    """ai_director is imported lazily: it will import this module, and the pure rules must stay importable on their own."""
    global _ad_mod
    if _ad_mod is None:
        import ai_director
        _ad_mod = ai_director
    return _ad_mod


def _norm(t) -> str:
    return re.sub(r"[^\w]", "", str(t).lower(), flags=re.UNICODE)


def _ntokens(text) -> list[str]:
    return [x for x in (_norm(w) for w in re.findall(r"\S+", str(text))) if x]


def _filler() -> set[str]:
    """Words that never count as content of a title (grammar + framing words)."""
    out = set(_ad().ALLOWED_FILLER)
    try:
        import teaser as _TZ
        out |= set(_TZ.FILLER_OK)
    except Exception:  # noqa: BLE001
        pass
    return out


def _n(x, nd: int = 2) -> str:
    """Indonesian decimal comma, trailing zeros trimmed (3.35 -> '3,35', 0.8 -> '0,8', 1.0 -> '1,0')."""
    s = f"{float(x):.{nd}f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s.replace(".", ",")


def _qt(text, n: int = 70) -> str:
    """Display form of a sentence inside a reason: no trailing punctuation, capped."""
    s = " ".join(str(text or "").split()).rstrip(" .?!…,")
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _spk_label(raw) -> str | None:
    """spk_1 / SPEAKER_01 / p1 -> p1; anything without a number -> None."""
    if raw is None:
        return None
    m = re.search(r"(\d+)\s*$", str(raw))
    return f"p{int(m.group(1))}" if m else None


def _speaker_at(segs, t: float) -> str | None:
    for x in segs or ():
        try:
            if float(x["s"]) <= t < float(x["e"]):
                return _spk_label(x.get("speaker"))
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _idx(words: list[dict]) -> dict[int, dict]:
    """word index -> word.  Words from ai_director.load_words carry `i`; plain lists fall back to the list position."""
    return {int(w.get("i", k)): w for k, w in enumerate(words)}


# ============================================================================================================================ timing quality
def transcript_meta(segments, cs: float = 0.0, ce: float = 1e9, *, window_s: float = 20.0) -> dict:
    """Pure helper for callers that hold the raw transcript-segments list: {"timed": False, "source": "vtt"} when words around the clip are
    caption-derived (`timed: false`, YouTube rolling captions), else {"timed": True}.  load_words drops that flag, hence this."""
    try:
        for seg in segments or ():
            if not isinstance(seg, dict) or float(seg.get("end", 0)) < cs - window_s or float(seg.get("start", 0)) > ce + window_s:
                continue
            for w in seg.get("words") or ():
                if isinstance(w, dict) and w.get("timed") is False:
                    return {"timed": False, "source": "vtt"}
    except (TypeError, ValueError):
        pass
    return {"timed": True}


_MEASURED_TS = frozenset({"aligned_w2v", "whisper_dtw", "user_aligned"})


def timing_quality(words: list[dict], transcript_meta: dict | list | None = None) -> str:
    """"none" without words | "vtt" when the transcript is caption-derived (meta says so) | "interpolated" when > 80 % of consecutive word pairs
    touch (each word got its time by spreading a segment) | else "whisper"."""
    if not words:
        return "none"
    meta = transcript_meta
    if isinstance(meta, dict):
        if meta.get("timed") is False or meta.get("vtt") or str(meta.get("source", "")).lower() in ("youtube", "vtt", "caption", "captions"):
            return "vtt"
    elif isinstance(meta, list):
        for seg in meta:
            for w in (seg.get("words") or ()) if isinstance(seg, dict) else ():
                if isinstance(w, dict) and w.get("timed") is False:
                    return "vtt"
    ts_known = sum(1 for w in words if w.get("ts_src") in _MEASURED_TS)
    if ts_known and ts_known / len(words) >= 0.9:        # words that carry a measured ts_src (caption_asr) are never "interpolated", touching or not
        return "whisper"
    pairs = list(zip(words, words[1:]))
    if len(pairs) >= 6:
        touching = sum(1 for a, b in pairs if b["s"] - a["e"] < 0.01)
        if touching / len(pairs) > THRESHOLDS["interpolated_ratio"]:
            return "interpolated"
    return "whisper"


# ============================================================================================================================ units
def _split_long(ws: list[dict], max_s: float) -> list[list[dict]]:
    """A unit longer than max_s is cut at its largest internal gap (ties: closest to the middle), recursively."""
    if len(ws) < 2 or ws[-1]["e"] - ws[0]["s"] <= max_s:
        return [ws]
    mid = len(ws) / 2.0
    k = max(range(len(ws) - 1), key=lambda j: (round(ws[j + 1]["s"] - ws[j]["e"], 3), -abs(j + 1 - mid)))
    return _split_long(ws[:k + 1], max_s) + _split_long(ws[k + 1:], max_s)


def build_units(words: list[dict], cs: float, ce: float, *, window_s: float = 20.0, gap_s: float = 0.30, max_unit_s: float = 6.0,
                speakers=None) -> list[dict]:
    """Sentence units over [cs - window_s, ce + window_s].  A unit ends after a word closing with . ? ! ..., at a silence >= gap_s, at a speaker
    change (diarization) and ALWAYS at cs and ce (a word belongs to the side where its start lies).  A unit longer than max_unit_s is split at its
    largest internal gap.  Non-speech tokens ([tertawa]) are not part of any unit.
    Returns [{id:'U<n>', a, b, s, e, dur, text, speaker, pos}]; pos: PRE (starts before cs - 0.05), FIRST (first unit starting at/after it),
    IN (later and ends <= ce + 0.3), POST (the rest, context only)."""
    sel = [(int(w.get("i", k)), w) for k, w in enumerate(words)
           if w["s"] >= cs - window_s and w["e"] <= ce + window_s and not NONSPEECH.match(str(w["t"]).strip())]
    first_cut = cs - 0.05
    groups: list[list[tuple[int, dict]]] = []
    cur: list[tuple[int, dict]] = []
    prev_spk = None
    for k, (i, w) in enumerate(sel):
        spk = _speaker_at(speakers, (w["s"] + w["e"]) / 2.0) if speakers else None
        if cur:
            p = cur[-1][1]
            cut = (SENTENCE_END.search(str(p["t"]).strip()) is not None
                   or w["s"] - p["e"] >= gap_s - 1e-9
                   or (spk is not None and prev_spk is not None and spk != prev_spk)
                   or (p["s"] < first_cut <= w["s"])           # the clip start
                   or (p["s"] < ce <= w["s"]))                 # the clip end
            if cut:
                groups.append(cur)
                cur = []
        cur.append((i, w))
        if spk is not None:
            prev_spk = spk
    if cur:
        groups.append(cur)
    units: list[dict] = []
    first_done = False
    for g in groups:
        for part in _split_long([w for _, w in g], max_unit_s):
            ids = [i for i, w in g if any(w is x for x in part)]
            s, e = part[0]["s"], part[-1]["e"]
            spks = [_speaker_at(speakers, (w["s"] + w["e"]) / 2.0) for w in part] if speakers else []
            spks = [x for x in spks if x]
            spk = max(set(spks), key=spks.count) if spks else None
            if s < first_cut:
                pos = "PRE"
            elif not first_done:
                pos, first_done = "FIRST", True
            elif e <= ce + 0.3:
                pos = "IN"
            else:
                pos = "POST"
            units.append({"id": f"U{len(units) + 1}", "a": ids[0], "b": ids[-1], "s": round(s, 3), "e": round(e, 3), "dur": round(e - s, 3),
                          "text": " ".join(str(w["t"]).strip() for w in part), "speaker": spk, "pos": pos})
    return units


def cap_units(units: list[dict], max_n: int = 60) -> list[dict]:
    """More than max_n units: drop POST first, then the PRE units farthest from the clip."""
    if len(units) <= max_n:
        return units
    keep = [u for u in units]
    for u in [u for u in reversed(keep) if u["pos"] == "POST"]:
        if len(keep) <= max_n:
            break
        keep.remove(u)
    for u in [u for u in keep if u["pos"] == "PRE"]:          # oldest (farthest) first
        if len(keep) <= max_n:
            break
        keep.remove(u)
    return keep[:max_n] if len(keep) > max_n else keep


def units_prompt(units: list[dict]) -> str:
    """One line per unit for the opening prompt: U12 [w4366-4373 1573.85-1576.12s 2.28s FIRST] text."""
    return "\n".join(f"{u['id']} [w{u['a']}-{u['b']} {u['s']:.2f}-{u['e']:.2f}s {u['dur']:.2f}s {u['pos']}] {u['text']}" for u in cap_units(units))


# ============================================================================================================================ rubric
def length_score(dur: float) -> int:
    """Rubric item `panjang` (computed here, never asked from the model): <= 2.5 s (and >= 0.6 s) = 5, then 4 / 3 / 2 / 1 / 0 as it gets longer.
    A line shorter than 0.6 s is a fragment: 3."""
    d = float(dur)
    if d < 0.6:
        return 3
    if d <= 2.5:
        return 5
    if d <= 3.0:
        return 4
    if d <= 3.5:
        return 3
    if d <= 4.0:
        return 2
    if d <= 5.0:
        return 1
    return 0


def total(scores: dict) -> float:
    """Weighted mean on the 0-5 scale of the items (so 1 point = one rubric point on average).  Items flagged `na` (a signal that could not be measured,
    e.g. no diarization or no audio) are left out and the other weights are re-normalised, so a missing signal never lowers a score.
    A score dict where none of the study items is present / measurable (old plans, no signals) keeps the old weights."""
    if not any(k in scores and not (scores[k] or {}).get("na") for k in ("nama",) + COMPUTED_ITEMS):
        return round(sum(WEIGHTS_V1[k] * float((scores.get(k) or {}).get("score", 0)) for k in WEIGHTS_V1), 2)
    use = {k: w for k, w in WEIGHTS.items() if k in scores and not (scores[k] or {}).get("na")}
    tw = sum(use.values()) or 1.0
    return round(sum(w * float((scores.get(k) or {}).get("score", 0)) for k, w in use.items()) / tw, 2)


def _na(why: str = "") -> dict:
    return {"score": 0, "evidence": why[:120], "na": True}


def _laugh_starts(laughs, words=()) -> list[float] | None:
    """Start seconds of audible laughs: from laugh_signal tuples / {s,e} dicts / plain numbers, plus [tertawa] tokens in the words.
    None when nothing could be measured (laughs is None and the words carry no laugh token)."""
    out: list[float] = []
    known = laughs is not None
    for x in laughs or ():
        try:
            out.append(float(x["s"]) if isinstance(x, dict) else float(x[0]) if isinstance(x, (list, tuple)) else float(x))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    for w in words or ():
        t = str(w.get("t", "")).strip().lower()
        if NONSPEECH.match(t) and ("tawa" in t or "laugh" in t):
            out.append(float(w["s"]))
            known = True
    return sorted(out) if known else None


def reaksi_score(op: dict, units: list[dict] | None) -> dict:
    """Second voice after the opener: a different speaker (or a short "hah / enggak / iya / apa?" line) starting <= 3 s after the opener start = 5,
    <= 5 s = 3, none = 0.  Without diarization a short unit (<= 1.2 s) right after is the proxy, capped at 3, and otherwise the item is not measurable (na)."""
    if not units:
        return _na("no units")
    ids = [u["id"] for u in units]
    last = op["units"][-1] if op.get("units") else None
    if last not in ids:
        return _na("unit missing")
    own = next((u for u in units if u["id"] == op["units"][0]), None)
    nxt = next((u for u in units[ids.index(last) + 1:] if u["pos"] != "POST"), None)
    if nxt is None:
        return {"score": 0, "evidence": "no later unit"}
    gap = nxt["s"] - op["s"]
    short = len(str(nxt["text"]).split()) <= 4 and bool(REPLY_START.match(str(nxt["text"]).strip()))
    sp_a, sp_b = (own or {}).get("speaker"), nxt.get("speaker")
    ev = f"{gap:.1f}s: {_qt(nxt['text'], 40)}"
    if sp_a is not None and sp_b is not None:
        voice = sp_a != sp_b or short
        if voice and gap <= THRESHOLDS["reaksi_fast_s"]:
            return {"score": 5, "evidence": ev}
        if voice and gap <= THRESHOLDS["reaksi_slow_s"]:
            return {"score": 3, "evidence": ev}
        return {"score": 0, "evidence": ev}
    if (short or nxt["dur"] <= 1.2) and gap <= THRESHOLDS["reaksi_fast_s"]:
        return {"score": 3, "evidence": ev + " (no diarization)"}
    return _na("no diarization, " + ev)          # without speaker labels "no second voice" cannot be claimed: neither reward nor penalty


def tawa_score(op: dict, laughs: list[float] | None) -> dict:
    """Audible laugh after the opener start: <= 6 s = 5, <= 10 s = 4, <= 15 s = 3, none = 0 (laughs None = not measurable)."""
    if laughs is None:
        return _na("no laugh signal")
    ds = [t - op["s"] for t in laughs if op["s"] - 0.2 <= t <= op["s"] + THRESHOLDS["tawa_window_s"]]
    if not ds:
        return {"score": 0, "evidence": "no laugh"}
    d = max(0.0, min(ds))
    return {"score": 5 if d <= 6.0 else 4 if d <= 10.0 else 3, "evidence": f"laugh at +{d:.1f}s"}


def payoff_score(op: dict, laughs: list[float] | None, beats=None) -> dict:
    """Distance from the opener start to the first payoff: a beat with role punchline / reveal / kaget / canggung / fail (when a beat sheet exists) or,
    at the opening stage, the first laugh (a laugh follows the punchline).  <= 6 s = 5, <= 8 = 4, <= 10 = 3, <= 15 = 1, more = 0."""
    roles = ("punchline", "final_punchline", "reveal", "kaget", "canggung", "fail")
    ts = [float(b["t"]) for b in beats or () if b.get("role") in roles and float(b["t"]) >= op["s"] - 0.1]
    ts += [t for t in laughs or () if t >= op["s"] - 0.2]
    if not ts:
        return _na("no payoff signal") if laughs is None and not beats else {"score": 0, "evidence": "no payoff found"}
    d = max(0.0, min(ts) - op["s"])
    return {"score": 5 if d <= 6 else 4 if d <= THRESHOLDS["payoff_max_s"] else 3 if d <= 10 else 1 if d <= 15 else 0, "evidence": f"{d:.1f}s"}


def _span_overlap(s: float, e: float, spans) -> float:
    ov = 0.0
    for sp in spans or ():
        a, b = (sp.get("s"), sp.get("e")) if isinstance(sp, dict) else (sp[0], sp[1])
        ov += max(0.0, min(e, float(b)) - max(s, float(a)))
    return ov


def _evidence_ok(evidence: str, ws: list[dict]) -> bool:
    if not str(evidence or "").strip():
        return False
    ad = _ad()
    if not ad.quote_in(evidence, ws, thr=THRESHOLDS["evidence_thr"]):
        return False
    try:                                               # a number in the evidence must really be spoken in the candidate
        import templates as _T
        if _T.numbers_in(str(evidence)):
            return _T.numbers_traceable(str(evidence), [w["t"] for w in ws])[0]
    except Exception:  # noqa: BLE001
        pass
    return True


def validate_opening_raw(raw: dict, units: list[dict], words: list[dict], *, timing: str, singing_spans=(), range_locked: bool = False,
                         laughs=None) -> tuple[list[dict], list[dict]]:
    """Model output of `opening_v2` -> validated openers (schema 1.1 `opener`, sorted by rank) + drops.
    Text is re-built from the words (the model's text is ignored), evidence is checked against the candidate's own words (score >= 3 without valid
    evidence is cut to 2 and flagged `capped`), `panjang` comes from the clock, `total` and `rank` from here.  The FIRST unit is always an opener:
    when the model skipped it, it is added unscored (`ineligible_reason: "unscored"`) so the decision can say `first_unscored`.
    `laughs` (laugh_signal tuples / starts, source seconds; None = unknown) feeds the code-measured items tawa / payoff; reaksi comes from the units."""
    drops: list[dict] = []
    laugh_t = _laugh_starts(laughs, words)
    by_id = {u["id"]: u for u in units}
    order = [u["id"] for u in units]
    widx = _idx(words)
    first_u = next((u for u in units if u["pos"] == "FIRST"), None)
    raw_list = raw.get("openers") if isinstance(raw, dict) else None
    openers: list[dict] = []
    seen_keys: set = set()
    used_ids: set[str] = set()
    for r in raw_list if isinstance(raw_list, list) else []:
        if not isinstance(r, dict):
            continue
        uids = [str(x) for x in r.get("units", [])] if isinstance(r.get("units"), list) else []
        label = ",".join(uids) or "?"
        if not 1 <= len(uids) <= 2 or any(x not in by_id for x in uids):
            drops.append({"what": f"opener {label}", "why": "units_invalid: unit tidak ada atau jumlahnya bukan 1-2", "raw": r}); continue
        if len(uids) == 2 and order.index(uids[1]) != order.index(uids[0]) + 1:
            drops.append({"what": f"opener {label}", "why": "units_not_consecutive: dua unit harus berurutan", "raw": r}); continue
        us = [by_id[x] for x in uids]
        if any(u["pos"] == "POST" for u in us):
            drops.append({"what": f"opener {label}", "why": "post_unit: kalimat setelah klip tidak boleh jadi pembuka", "raw": r}); continue
        a, b = us[0]["a"], us[-1]["b"]
        starts_mid = False
        tw = r.get("trim_start_w")
        if tw is not None:
            try:
                tw = int(tw)
            except (TypeError, ValueError):
                tw = None
        if tw is not None and tw != a:
            prev = widx.get(tw - 1)
            cur_w = widx.get(tw)
            ok = us[0]["a"] <= tw <= us[0]["b"] and cur_w is not None
            if ok:
                gap = (cur_w["s"] - prev["e"]) if prev else 1.0
                punct = bool(prev and SENTENCE_END.search(str(prev["t"]).strip()))
                ok = timing == "interpolated" or punct or gap >= 0.12
            if not ok:
                txt = " ".join(widx[k]["t"] for k in range(tw, b + 1) if k in widx)
                drops.append({"what": f"opener {_qt(txt, 40)} (w{tw}-{b})", "why": "not_unit_start: mulai di tengah kalimat", "raw": r}); continue
            a, starts_mid = tw, True
        ws = [widx[k] for k in range(a, b + 1) if k in widx and not NONSPEECH.match(str(widx[k]["t"]).strip())]
        if not ws:
            drops.append({"what": f"opener {label}", "why": "no_words", "raw": r}); continue
        key = (a, b)
        if key in seen_keys:
            drops.append({"what": f"opener {label}", "why": "duplicate", "raw": r}); continue
        seen_keys.add(key)
        s, e = ws[0]["s"], ws[-1]["e"]
        dur = round(e - s, 3)
        pos_u = us[0]["pos"]
        position = {"PRE": "pre", "FIRST": "first", "IN": "inside"}.get(pos_u, "inside")
        sung = _span_overlap(s, e, singing_spans) >= min(0.4, 0.25 * max(dur, 0.01) + 0.01) if singing_spans else False
        rs = r.get("scores") if isinstance(r.get("scores"), dict) else {}
        scores: dict = {}
        bad_ev = 0
        for k in RUBRIC_ITEMS:
            it = rs.get(k) if isinstance(rs.get(k), dict) else {}
            if k == "nama" and not it:                     # an older prompt / cached reply that never scored names: not measured, not zero
                scores[k] = _na("not scored")
                continue
            try:
                sc = int(round(float(it.get("score", 0))))
            except (TypeError, ValueError):
                sc = 0
            sc = max(0, min(5, sc))
            ev = " ".join(str(it.get("evidence", "") or "").split())[:120]
            entry = {"score": sc, "evidence": ev}
            if sc >= 3 and not _evidence_ok(ev, ws):
                entry = {"score": 2, "evidence": ev, "capped": True}
                bad_ev += 1
                drops.append({"what": f"{r.get('id', '?')}.{k} skor {sc}", "why": "evidence_invalid: bukti tidak diucapkan di kalimat ini, skor dipotong ke 2"})
            scores[k] = entry
        scores["panjang"] = {"score": length_score(dur), "evidence": f"{dur:.2f}s"}
        text_o = " ".join(str(w["t"]).strip() for w in ws)
        scores["reaksi"] = reaksi_score({"units": uids, "s": s}, units)
        scores["tawa"] = tawa_score({"s": s}, laugh_t)
        scores["payoff"] = payoff_score({"s": s}, laugh_t)
        # a first word that leans on earlier talk (jadi, tapi, soalnya, ...) cannot be a self-contained opener: cut in code, whatever the model said
        fw = re.sub(r"[^\w]", "", text_o.split()[0].lower()) if text_o.split() else ""
        if fw in CONNECTIVE_START and scores["mandiri"]["score"] > 2:
            scores["mandiri"] = {"score": 2, "evidence": scores["mandiri"]["evidence"], "capped": True}
            drops.append({"what": f"{r.get('id', '?')}.mandiri", "why": f"connective_start: kalimat diawali \"{fw}\", skor mandiri dipotong ke 2"})
        elif fw in CONTEXT_START and scores["mandiri"]["score"] > 3:
            scores["mandiri"] = {"score": 3, "evidence": scores["mandiri"]["evidence"], "capped": True}
        reason = None
        if sung:
            scores = {k: {"score": 0, "evidence": ""} for k in SCORE_KEYS}
            reason = "sung: bagian nyanyi tidak dinilai dari teks"
        elif (dur > THRESHOLDS["monolog_max_s"] and not scores["reaksi"].get("na") and scores["reaksi"]["score"] < 3
              and not (scores["konflik"]["score"] >= 4 and scores["nama"]["score"] >= 3)):
            reason = "monolog: lebih dari 5 dtk tanpa suara kedua"
        elif scores["mandiri"]["score"] < 2:
            reason = "mandiri_low: butuh konteks sebelumnya"
        elif bad_ev >= 3:
            reason = "evidence_invalid: bukti tidak valid di 3 butir atau lebih"
        elif position == "pre" and range_locked:
            reason = "locked_range_pre: rentang dikunci, kalimat ada sebelum klip"
        elif dur > THRESHOLDS["max_opener_dur"] and position != "first":
            reason = "too_long: lebih dari 6 dtk"
        oid = str(r.get("id", ""))
        if not re.fullmatch(r"o[0-9]+", oid) or oid in used_ids:
            oid = f"o{len(used_ids) + 1}"
            while oid in used_ids:
                oid = f"o{int(oid[1:]) + 1}"
        used_ids.add(oid)
        op = {"id": oid, "units": uids, "a": a, "b": b, "s": round(s, 3), "e": round(e, 3), "dur": dur, "text": " ".join(str(w["t"]).strip() for w in ws),
              "position": position, "eligible": reason is None, "ineligible_reason": reason, "sung": bool(sung), "starts_mid_unit": starts_mid,
              "scores": scores, "total": total(scores), "rank": 0}
        note = " ".join(str(r.get("note", "") or "").split())[:200]
        if note:
            op["note"] = note
        openers.append(op)
    # the FIRST unit is always a candidate (the baseline every other line must beat)
    has_first = any(o["position"] == "first" and o["units"] == [first_u["id"]] for o in openers) if first_u else True
    if first_u and not has_first:
        ws = [w for w in (widx.get(k) for k in range(first_u["a"], first_u["b"] + 1)) if w is not None and not NONSPEECH.match(str(w["t"]).strip())]
        if ws:
            oid = "o1"
            while oid in used_ids:
                oid = f"o{int(oid[1:]) + 1}"
            used_ids.add(oid)
            scores = {k: {"score": 0, "evidence": ""} for k in RUBRIC_ITEMS}
            scores["panjang"] = {"score": length_score(first_u["dur"]), "evidence": f"{first_u['dur']:.2f}s"}
            scores.update({k: _na("unscored") for k in ("nama",) + COMPUTED_ITEMS})
            openers.append({"id": oid, "units": [first_u["id"]], "a": first_u["a"], "b": first_u["b"], "s": round(ws[0]["s"], 3), "e": round(ws[-1]["e"], 3),
                            "dur": round(ws[-1]["e"] - ws[0]["s"], 3), "text": " ".join(str(w["t"]).strip() for w in ws), "position": "first",
                            "eligible": False, "ineligible_reason": "unscored", "sung": False, "starts_mid_unit": False, "scores": scores,
                            "total": total(scores), "rank": 0})
            drops.append({"what": "opener pertama", "why": "first_unscored: model tidak menilai kalimat pertama klip"})
    openers = _rank(openers)[:8]
    return openers, drops


def _first_of(openers: list[dict]) -> dict | None:
    """The reference opener: the FIRST sentence on its own (fewest units; ties: earliest)."""
    firsts = [o for o in openers if o.get("position") == "first"]
    return min(firsts, key=lambda o: (len(o.get("units", [])), o.get("s", 0.0))) if firsts else None


def _rank(openers: list[dict]) -> list[dict]:
    """Sort by total desc; ties: the first sentence wins, then the earlier one.  Sets `rank` (1-based)."""
    first = _first_of(openers)
    out = sorted(openers, key=lambda o: (-o["total"], 0 if o is first else 1, o["s"]))
    for r, o in enumerate(out, 1):
        o["rank"] = r
    return out


# ============================================================================================================================ titles / hooks
def fuzzy_match(a: str, b: str) -> bool:
    """Same normalised token, or both >= 4 chars and difflib ratio >= 0.75 ('janda' ~ 'jandaa').  A 3-char token never matches a longer one
    ('tur' is NOT 'tour': a title that says TOUR while the viewer hears 'tur' is the cut-word case the QA gate must catch)."""
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < THRESHOLDS["fuzzy_min_len"]:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= THRESHOLDS["fuzzy_ratio"]


def _content_tokens(text: str) -> list[str]:
    fill = _filler()
    out = []
    for t in _ntokens(text):
        if (len(t) >= 3 and t not in fill) or (t.isdigit() and len(t) >= 2):
            out.append(t)
    return out


def title_consistency(title: str, opener_text: str) -> float:
    """Share of the title's content tokens that the opening sentence really says (fuzzy).  0.0 when there is nothing to compare."""
    toks = _content_tokens(title)
    heard = _ntokens(opener_text)
    if not toks or not heard:
        return 0.0
    return round(sum(1 for t in toks if any(fuzzy_match(t, h) for h in heard)) / len(toks), 2)


def is_fragment(token: str, vocab: set[str]) -> bool:
    """True for a cut-off word fragment: >= 2 letters, not a word of the clip, but a strict prefix of one ('TOU' of 'tour').  Grammar fillers
    and numbers never count."""
    t = _norm(token)
    if len(t) < 2 or t.isdigit() or t in vocab or t in _ad().ALLOWED_FILLER:
        return False
    return any(v.startswith(t) and len(v) > len(t) for v in vocab)


def title_audio_verdict(title: str, heard: list[str], pre_cut: list[str]) -> dict:
    """QA gate logic (no audio): `heard` = tokens the re-ASR found in the first seconds, `pre_cut` = tokens of the source words just before/around
    the cut.  match = share of content title tokens that are heard, cut = content title tokens that sit in pre_cut but are NOT heard (the title says
    a word the viewer only partly hears).  ok = match >= 0.5 and cut == []."""
    toks = _content_tokens(title)
    heard_t = [_norm(h) for h in heard if _norm(h)]
    pre_t = [_norm(p) for p in pre_cut if _norm(p)]
    if not toks:
        return {"match": 1.0, "cut": [], "ok": True}
    got = [t for t in toks if any(fuzzy_match(t, h) for h in heard_t)]
    cut = [t for t in toks if t not in got and any(fuzzy_match(t, p) for p in pre_t)]
    match = round(len(got) / len(toks), 2)
    return {"match": match, "cut": cut, "ok": bool(match >= THRESHOLDS["title_match_min"] and not cut)}


# ============================================================================================================================ title clarity (Kualitas WP4)
# A title must be understood by someone who has NOT watched the clip.  Pure rules live here; the second-LLM judge
# call lives in ai_director (judge_title / check_title) and uses the prompt + reply rules below.
AWAL_MENGGANTUNG = frozenset("yang terus trus karena soalnya jadi makanya tapi dan atau kalau kalo sama buat biar sampai pas".split())
_MOODS = ("ngakak", "canggung", "kaget", "roasting", "absurd", "sok_serius", "gagal", "wholesome")      # comedy_playbook.MOODS
AKHIR_MENGGANTUNG = frozenset("yang di ke dari sama dan karena kalau buat untuk dengan tapi atau".split())
_PRONOUN_START = frozenset("dia itu ini mereka dong sih".split())
INTENTS = ("bercanda", "ejekan", "kaget", "canggung", "gagal", "tegang", "misteri", "haru", "serius", "pamer")
TITLE_RULES_VERSION = "tr1"
JUDGE_SCHEMA_PATH = HERE / "schema" / "title_judge.schema.json"
_JUDGE_SCHEMA_FALLBACK = {
    "type": "object", "required": ["jelas", "lengkap", "subjek", "predikat", "fragmen", "alasan"], "additionalProperties": False,
    "properties": {"jelas": {"enum": ["ya", "tidak"]}, "lengkap": {"type": "boolean"}, "subjek": {"type": ["string", "null"], "maxLength": 40},
                   "predikat": {"type": ["string", "null"], "maxLength": 40}, "objek_atau_keterangan": {"type": ["string", "null"], "maxLength": 60},
                   "fragmen": {"type": "boolean"}, "alasan": {"type": "string", "maxLength": 200}}}

TITLE_JUDGE_PROMPT = """Kamu orang yang sedang scroll TikTok dan BELUM menonton videonya. Kamu cuma melihat teks judul di layar:

"{TITLE}"

Pertanyaan: Tanpa menonton, apakah judul ini jelas maksudnya?
Nilai dengan jujur. Judul yang cuma potongan kalimat (mulai dengan "yang", "terus", "karena", "jadi", "makanya" tanpa kalimat lengkap),
atau yang subjek/objeknya tidak jelas, artinya TIDAK jelas.
Jawab HANYA JSON sesuai skema:
{"jelas":"ya"|"tidak","lengkap":true|false,"subjek":string|null,"predikat":string|null,
 "objek_atau_keterangan":string|null,"fragmen":true|false,"alasan":"maks 25 kata, bahasa Indonesia"}"""


def title_judge_prompt(title: str) -> str:
    """The single user message of the second-LLM title judge (no transcript, no examples: the judge must stay 'someone who has not watched')."""
    return TITLE_JUDGE_PROMPT.replace("{TITLE}", " ".join(str(title or "").split()).replace('"', "'"))


def load_judge_schema(path=None) -> dict:
    try:
        return json.loads(Path(path or JUDGE_SCHEMA_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _JUDGE_SCHEMA_FALLBACK


def judge_reply_errors(reply) -> list[str]:
    """Schema errors of a judge reply (schema/title_judge.schema.json, owned by WP2).  [] = valid."""
    if not isinstance(reply, dict):
        return ["$: bukan objek"]
    return schema_errors(reply, load_judge_schema())


def judge_verdict(reply, *, t1: bool = False) -> dict:
    """{"ok", "why"}.  Pass = jelas == ya and fragmen == false; a T1 title (dangling opening word) also needs lengkap and a subject and a predicate."""
    errs = judge_reply_errors(reply)
    if errs:
        return {"ok": False, "why": "juri_skema_salah: " + errs[0][:120]}
    if reply["jelas"] != "ya":
        return {"ok": False, "why": "juri_tidak_jelas: " + str(reply.get("alasan", ""))[:140]}
    if reply["fragmen"]:
        return {"ok": False, "why": "juri_fragmen: " + str(reply.get("alasan", ""))[:140]}
    if t1 and not (reply["lengkap"] and reply.get("subjek") and reply.get("predikat")):
        return {"ok": False, "why": "juri_t1_tidak_lengkap: judul diawali kata sambung tanpa subjek dan predikat"}
    return {"ok": True, "why": "juri_ya"}


def heuristic_judge(title: str, words_clip: list[dict] | None = None) -> dict:
    """Rule-only stand-in for the LLM judge (used when the judge call fails).  Returns a title_judge.schema reply.  Conservative: a dangling start or
    end, a bare pronoun start in a short title, or fewer than two content words is 'tidak'; a dangling start is never 'lengkap' (no parser here)."""
    toks = _ntokens(title)
    content = _content_tokens(title)
    why, jelas, lengkap, fragmen = "", "ya", True, False
    if not toks:
        why, jelas, lengkap, fragmen = "judul kosong", "tidak", False, True
    elif toks[0] in AWAL_MENGGANTUNG:
        why, jelas, lengkap, fragmen = f"diawali kata sambung '{toks[0]}', tanpa subjek dan predikat yang jelas", "tidak", False, True
    elif toks[-1] in AKHIR_MENGGANTUNG:
        why, jelas, lengkap, fragmen = f"berakhir menggantung di '{toks[-1]}'", "tidak", False, True
    elif toks[0] in _PRONOUN_START and len(toks) < 4:
        why, jelas, lengkap, fragmen = f"subjek '{toks[0]}' tidak jelas tanpa menonton", "tidak", False, False
    elif len(content) < 2:
        why, jelas, lengkap, fragmen = "kurang dari dua kata isi, subjek dan objek tidak jelas", "tidak", False, False
    else:
        why = "dua kata isi atau lebih dan tidak menggantung (penilaian aturan, bukan model)"
    ok = jelas == "ya"
    return {"jelas": jelas, "lengkap": lengkap, "subjek": content[0][:40] if ok and content else None,
            "predikat": content[1][:40] if ok and len(content) > 1 else None,
            "objek_atau_keterangan": " ".join(content[2:])[:60] if ok and len(content) > 2 else None,
            "fragmen": fragmen, "alasan": why[:200]}


def _name_eq(a: str, b: str) -> bool:
    """Name tokens match exactly, or fuzzily only from 6 chars up (a 4-letter fuzzy match turns ALOY into HALO)."""
    return a == b or (min(len(a), len(b)) >= 6 and fuzzy_match(a, b))


def spoken_person_names(glossary: dict | None, words_clip: list[dict] | None) -> list[str]:
    """Verified person names of the source glossary (term + aliases) whose name tokens are spoken inside the clip: the names a title could use.
    Empty without a glossary or when nobody named is heard (a title cannot carry a name nobody says; titles are traced to the clip words)."""
    if not glossary:
        return []
    vocab = {_norm(w["t"]) for w in words_clip or () if _norm(w.get("t", ""))}
    out: list[str] = []
    for e in glossary.get("entries") or ():
        if not isinstance(e, dict) or e.get("kind") != "person" or not e.get("verified"):
            continue
        for term in [e.get("term")] + list(e.get("aliases") or []):
            toks = [t for t in _ntokens(str(term or "")) if len(t) >= 3]
            if toks and any(any(_name_eq(t, v) for v in vocab) for t in toks):
                out.append(str(term))
                break
    return out


def title_has_name(title: str, names) -> bool:
    """True when any name token (>= 3 chars) of `names` appears in the title (fuzzy, so ASR spellings still match)."""
    tt = _ntokens(title)
    return any(any(_name_eq(t, x) for x in tt) for n in names or () for t in _ntokens(str(n)) if len(t) >= 3)


def validate_title(title: str, words_clip: list[dict] | None, *, glossary: dict | None = None, ragu_tokens=(), source: str = "ai", pre_cut=()) -> dict:
    """Deterministic title rules T1-T4 (no model).  words_clip = the words the viewer hears ({t, s, e}, optional `ragu`), ragu_tokens = extra tokens
    that are `ragu` (uncertain ASR), glossary = glossary.load(source_id) dict or None, pre_cut = tokens of source words just BEFORE the cut.
    Returns {"ok", "level", "codes", "hard", "t1", "needs_judge", "detail"} (+ "warnings" only when there is one):
      codes   awal_menggantung (T1) | akhir_menggantung (T2) | ragu_di_judul, nama_belum_verifikasi (T3) | tidak_terlacak, fragmen_kata,
              kata_terpotong (T4) | kosong
      hard    codes no judge can rescue (everything except T1)
      t1      the title opens with a dangling connective: it passes ONLY when the judge says lengkap + subjek + predikat (judge_verdict(t1=True))
      ok      no code at all (a T1 title is not ok here; it needs the judge)
    warnings  soft hints that never reject a title: `tanpa_nama` = a verified person is named in the clip (glossary) but the title names nobody
              (hook study: NAME + action titles hold; nameless ones do not).
    source "owner": the owner's own title is never rejected: level "warn" and ok True; any other source: level "fail" / "ok"."""
    toks = _ntokens(title)
    codes: list[str] = []
    detail: dict[str, str] = {}
    cw = [w for w in words_clip or () if not NONSPEECH.match(str(w.get("t", "")).strip())]
    if not toks:
        codes.append("kosong")
        detail["kosong"] = "judul kosong"
    else:
        if toks[0] in AWAL_MENGGANTUNG:
            codes.append("awal_menggantung")
            detail["awal_menggantung"] = f"diawali '{toks[0]}': potongan kalimat kecuali juri menyatakan lengkap"
        if toks[-1] in AKHIR_MENGGANTUNG:
            codes.append("akhir_menggantung")
            detail["akhir_menggantung"] = f"berakhir di '{toks[-1]}'"
        # T3: uncertain words and names nobody verified
        ragu = {_norm(t) for t in ragu_tokens or () if _norm(t)} | {_norm(w["t"]) for w in cw if w.get("ragu") and _norm(w.get("t", ""))}
        hit = [t for t in toks if len(t) >= 3 and any(fuzzy_match(t, r) for r in ragu)]
        if hit:
            codes.append("ragu_di_judul")
            detail["ragu_di_judul"] = f"kata ragu di judul: {', '.join(x.upper() for x in hit[:3])}"
        if glossary:
            try:
                import glossary as _G
                un = [t for t in toks if len(t) >= 3 and _G.is_unverified_name(glossary, t)]
            except Exception:  # noqa: BLE001 - a glossary problem must never reject a title
                un = []
            if un:
                codes.append("nama_belum_verifikasi")
                detail["nama_belum_verifikasi"] = f"nama belum diverifikasi: {', '.join(x.upper() for x in un[:3])}"
        # T4: traceable, whole words, heard whole inside the clip
        if cw:
            vocab = {_norm(w["t"]) for w in cw if _norm(w["t"])}
            pre = [_norm(p) for p in pre_cut or () if _norm(p)]
            cut = [t for t in _content_tokens(title) if not any(fuzzy_match(t, v) for v in vocab) and any(fuzzy_match(t, p) for p in pre)]
            if cut:
                codes.append("kata_terpotong")
                detail["kata_terpotong"] = f"kata judul terpotong dari audio: {', '.join(x.upper() for x in cut[:3])}"
            elif not _ad().hook_traceable(title, vocab):
                codes.append("tidak_terlacak")
                detail["tidak_terlacak"] = "ada kata judul yang tidak diucapkan di klip"
            frag = [t for t in toks if is_fragment(t, vocab)]
            if frag:
                codes.append("fragmen_kata")
                detail["fragmen_kata"] = f"potongan kata {frag[0].upper()}"
    hard = [c for c in codes if c != "awal_menggantung"]
    owner = str(source or "").lower() == "owner"
    warnings: list[str] = []
    if toks:                                           # soft: a title without any name while the clip names a known person (never a rejection)
        known = spoken_person_names(glossary, cw)
        if known and not title_has_name(title, known):
            warnings.append("tanpa_nama")
            detail["tanpa_nama"] = f"judul tanpa nama; nama yang terdengar di klip: {', '.join(x.upper() for x in known[:3])}"
    res = {"ok": (not codes) or owner, "level": "warn" if (owner and codes) else ("fail" if codes else "ok"), "codes": codes, "hard": hard,
           "t1": "awal_menggantung" in codes, "needs_judge": not hard, "detail": detail}
    if warnings:
        res["warnings"] = warnings
    return res


# ============================================================================================================================ first sentence
def first_sentence_end(words: list[dict], start: float, *, max_s: float = 8.0, pause_s: float = 0.6) -> float | None:
    """End time of the first spoken sentence from `start`: the first word that ends in . ? ! … (or is followed by a pause >= pause_s after at least
    two words), at most max_s later.  None when no end is found (the opening runs on, or there are no words)."""
    ws = [w for w in words or () if w["s"] >= start - 0.03 and not NONSPEECH.match(str(w["t"]).strip())]      # a word cut in half at `start` is not the sentence
    ws.sort(key=lambda w: w["s"])
    for k, w in enumerate(ws):
        if w["s"] - start > max_s:
            break
        nxt = ws[k + 1] if k + 1 < len(ws) else None
        if SENTENCE_END.search(str(w["t"]).strip()) or (nxt is not None and nxt["s"] - w["e"] >= pause_s and k >= 1):
            return float(w["e"])
    return None


def last_sentence_complete(words: list[dict], end_s: float, *, pause_s: float = 0.8, tol: float = 0.12) -> dict:
    """Analogue of first_sentence_end for the END of a clip (tegas lucu 3): does the last sentence the viewer hears finish before `end_s`?
    The last speech word that starts before end_s is complete when it ends in . ? ! ... or the next speech word starts >= pause_s later (or there is none), and it is not a
    dangling connector (AKHIR_MENGGANTUNG: 'yang', 'dan', 'karena' ...).  A word still running at end_s (cut in half) is never complete.
    Returns {"ok", "reason", "last_word", "last_end_s", "gap_after_s"}; reason: no_words | cut_inside_word | dangling_word | no_sentence_end | None."""
    ws = sorted((w for w in words or () if not NONSPEECH.match(str(w.get("t", "")).strip()) and float(w["s"]) < float(end_s) - 0.02), key=lambda w: w["s"])
    res = {"ok": False, "reason": None, "last_word": None, "last_end_s": None, "gap_after_s": None}
    if not ws:
        res["reason"] = "no_words"
        return res
    last = ws[-1]
    res.update(last_word=str(last["t"]), last_end_s=round(float(last["e"]), 3))
    if float(last["e"]) > float(end_s) + tol:
        res["reason"] = "cut_inside_word"
        return res
    later = sorted((w for w in words or () if not NONSPEECH.match(str(w.get("t", "")).strip()) and float(w["s"]) >= float(last["e"]) - 0.01 and w is not last), key=lambda w: w["s"])
    gap = (float(later[0]["s"]) - float(last["e"])) if later else None
    res["gap_after_s"] = None if gap is None else round(gap, 3)
    tok = _norm(str(last["t"]))
    if tok in AKHIR_MENGGANTUNG:
        res["reason"] = "dangling_word"
        return res
    if SENTENCE_END.search(str(last["t"]).strip()) or gap is None or gap >= pause_s:
        res.update(ok=True)
        return res
    res["reason"] = "no_sentence_end"
    return res


def _cut_times(cuts_out) -> list[float]:
    out: list[float] = []
    for c in cuts_out or ():
        try:
            if isinstance(c, dict):
                v = c.get("t", c.get("s", c.get("from_s", c.get("out_s"))))
            elif isinstance(c, (list, tuple)):
                v = c[0]
            else:
                v = c
            out.append(float(v))
        except (TypeError, ValueError, IndexError):
            continue
    return sorted(out)


def sentence_complete(first_sentence_end_s, cuts_out, clip_range, *, start_s: float | None = None, tol: float = 0.05) -> dict:
    """Gate logic for `hook.sentence_complete` (hard): the sentence the viewer hears FIRST must finish inside the clip, with no cut in its middle.
    first_sentence_end_s  end of that first sentence (None = unknown -> fail);   cuts_out  every cut / jump-cut / teaser boundary as a time (float,
    {"t": ..} or (from, to) pairs: the first value counts), in the SAME time base as the other arguments (output seconds, or source seconds);
    clip_range  (start, end) of the clip in that base;  start_s  where the sentence starts (default: clip start).
    A cut at the very edges (within tol of the sentence start or end) is a clean boundary, not a cut in the middle.
    Returns {"ok", "reason", "detail", "first_sentence_end_s", "cuts_inside"}; reason: sentence_end_unknown | sentence_end_invalid |
    sentence_end_outside_clip | cut_inside | None."""
    cs, ce = float(clip_range[0]), float(clip_range[1])
    st = cs if start_s is None else float(start_s)
    res = {"ok": False, "reason": None, "detail": "", "first_sentence_end_s": None, "cuts_inside": []}
    try:
        end = float(first_sentence_end_s)
    except (TypeError, ValueError):
        res.update(reason="sentence_end_unknown", detail="akhir kalimat pertama tidak diketahui")
        return res
    res["first_sentence_end_s"] = round(end, 3)
    if end <= st + tol:
        res.update(reason="sentence_end_invalid", detail=f"akhir kalimat {end:.2f} dtk tidak setelah awalnya {st:.2f} dtk")
        return res
    if end > ce + tol:
        res.update(reason="sentence_end_outside_clip", detail=f"kalimat pertama berakhir di {end:.2f} dtk, klip berakhir di {ce:.2f} dtk")
        return res
    inside = [round(t, 3) for t in _cut_times(cuts_out) if st + tol < t < end - tol]
    if inside:
        res.update(reason="cut_inside", detail=f"ada potongan di tengah kalimat pertama: {', '.join(f'{t:.2f}' for t in inside[:4])} dtk", cuts_inside=inside)
        return res
    res.update(ok=True, detail="kalimat pertama utuh sampai akhir, tanpa potongan di tengah")
    return res


def _locate(quote: str, ws: list[dict]) -> tuple[dict, dict] | None:
    """First/last word of the best contiguous run of ws that matches the quote (>= 85 %), or None.  Falls back to spelling variants of the same spoken word
    (gak / nggak; spoken_variants) when the exact spelling does not reach the threshold (P5 v4)."""
    return _locate_tokens(quote, ws, False) or _locate_tokens(quote, ws, True)


def _locate_tokens(quote: str, ws: list[dict], canon_tokens: bool) -> tuple[dict, dict] | None:
    q = _ntokens(quote)
    toks = [(_norm(w["t"]), w) for w in ws if _norm(w["t"])]
    if canon_tokens:
        from spoken_variants import canon
        q = [canon(t) for t in q]
        toks = [(canon(t), w) for t, w in toks]
    n = len(q)
    if not n or not toks:
        return None
    best, best_i = 0.0, -1
    for i in range(0, max(1, len(toks) - n + 1)):
        seg = [t for t, _ in toks[i:i + n]]
        r = difflib.SequenceMatcher(None, q, seg, autojunk=False).ratio() if seg else 0.0
        if r > best + 1e-9:
            best, best_i = r, i
        if best >= 0.999:
            break
    if best_i < 0 or best < THRESHOLDS["evidence_thr"] - 0.1:
        return None
    seg = toks[best_i:best_i + n]
    return seg[0][1], seg[-1][1]


def clean_title_text(text: str) -> str:
    """Title text without the artefacts of building it from caption words (P5 v3: 'LU LU BIKIN ANTI -ZOMBIE'): a hyphen that hangs on one side of a space (' -zombie', 'anti- ')
    goes, a hyphen between letters stays ('ANTI-ZOMBIE' is fine), immediate repeats of the same word go ('LU LU' -> 'LU', compared without case / punctuation / spelling
    variant), stray spaces collapse.  Pure; never reorders or invents words."""
    from spoken_variants import canon
    t = " ".join(str(text or "").replace("–", "-").replace("—", "-").split())
    t = re.sub(r"(?<=\s)-+(?=\w)", "", t)              # ' -zombie'
    t = re.sub(r"(?<=\w)-+(?=\s|$)", "", t)            # 'anti- ' / 'anti-'
    t = re.sub(r"(?:(?<=\s)|^)-+(?=\s|$)", "", t)      # a lone ' - '
    out: list[str] = []
    for tok in t.split():
        n = canon(re.sub(r"[^\w]", "", tok))
        if out and n and canon(re.sub(r"[^\w]", "", out[-1])) == n:
            if re.search(r"[?!.,]$", tok) and not re.search(r"[?!.,]$", out[-1]):
                out[-1] = tok                                  # keep the punctuation of the repeat ('LU LU?' -> 'LU?')
            continue
        out.append(tok)
    return " ".join(out).strip()


def validate_hooks_v2(raw_hooks: list, cw: list[dict], openers: list[dict], *, tpl: dict | None, banned=(), emoji_rx=None, units: list[dict] | None = None,
                      glossary: dict | None = None, ragu_tokens=(), pre_cut=()) -> tuple[list[dict], list[dict]]:
    """Model hooks -> validated hooks (schema 1.1 `hook`, max one per angle, canonical angle order) + drops.
    Same checks as ai_director.hook_options (max words, spoken quote, traceable words, no emoji, no banned phrase, finance numbers) plus: no cut-off
    fragments ('TOU'), `consistency` = share of the title's content tokens the hook's own opener says, `consistent_with_opener` = consistency >= 0.5.
    Kualitas WP4: validate_title T2-T4 (dangling end, `ragu` word, unverified name, cut-off word) drops a hook (`title_unclear: <codes>`); a T1 hook
    (dangling opening 'yang/terus/...') is KEPT with `title_check.t1 = True` and the second-LLM judge decides (ai_director.check_title).
    `span` comes from the cited units when `units` is given, else from where the quote sits in the clip words.
    default = the kutipan_kuat hook when consistent, else the first consistent hook, else the first hook."""
    ad = _ad()
    drops: list[dict] = []
    d = (tpl or {}).get("director") or {}
    hook_max = max(1, min(6, int(d.get("hook_max_words", 6) or 6)))
    headline_max = int(d.get("headline_max_words", 9) or 9)
    need_nums = bool(((tpl or {}).get("hook") or {}).get("numbers_must_be_in_transcript"))
    vocab = {_norm(w["t"]) for w in cw if _norm(w["t"])}
    by_op = {o["id"]: o for o in openers}
    by_unit = {u["id"]: u for u in units or ()}
    banned_l = [str(b).lower() for b in banned or ()]
    out: dict[str, dict] = {}
    seen_text: set[str] = set()
    for h in raw_hooks if isinstance(raw_hooks, list) else []:
        if not isinstance(h, dict):
            continue
        raw = " ".join(str(h.get("text", "")).split())
        angle = str(h.get("angle", "")).strip().lower()
        what = f"hook {raw[:40]}"
        if angle not in ANGLES:
            drops.append({"what": what, "why": "angle_invalid"}); continue
        if angle in out:
            drops.append({"what": what, "why": f"angle_duplicate: sudah ada hook {angle}"}); continue
        if emoji_rx is not None and emoji_rx.search(raw):
            drops.append({"what": what, "why": "emoji"}); continue
        text = clean_title_text(re.sub(r"[^\w\s?!'’-]", "", raw, flags=re.UNICODE).strip())
        if not text or len(text.split()) > hook_max:
            drops.append({"what": what, "why": f"too_long: lebih dari {hook_max} kata"}); continue
        if any(b in text.lower() for b in banned_l):
            drops.append({"what": what, "why": "banned: frasa terlarang template"}); continue
        quote = str(h.get("quote", ""))
        if not quote_ok(quote, cw):
            drops.append({"what": what, "why": "bad_cite: kutipan tidak diucapkan di klip"}); continue
        lines = [str(x) for x in h.get("lines", [])] if isinstance(h.get("lines"), list) else []
        if units is not None and lines and not any(x in by_unit for x in lines):
            drops.append({"what": what, "why": "bad_cite: unit rujukan tidak ada"}); continue
        if not ad.hook_traceable(text, vocab):
            drops.append({"what": what, "why": "untraceable: ada kata yang tidak diucapkan"}); continue
        frag = [t for t in _ntokens(text) if is_fragment(t, vocab)]
        if frag:
            drops.append({"what": what, "why": f"fragment: potongan kata {frag[0].upper()}"}); continue
        tc = validate_title(text, cw, glossary=glossary, ragu_tokens=ragu_tokens, pre_cut=pre_cut)
        if tc["hard"]:
            drops.append({"what": what, "why": "title_unclear: " + ", ".join(tc["hard"]) + " (" + "; ".join(tc["detail"][c] for c in tc["hard"][:2]) + ")"}); continue
        if need_nums:
            try:
                import templates as _T
                if not _T.numbers_traceable(text, [w["t"] for w in cw])[0]:
                    drops.append({"what": what, "why": "numbers: angka tidak diucapkan"}); continue
            except Exception:  # noqa: BLE001
                pass
        up = text.upper()
        if up in seen_text:
            drops.append({"what": what, "why": "duplicate"}); continue
        seen_text.add(up)
        oid = h.get("opener_id")
        op = by_op.get(str(oid)) if oid is not None else None
        head, emph = None, []
        try:
            import teaser as _TZ
            hl = re.sub(r"[^\w\s?!'’-]", "", " ".join(str(h.get("headline", "") or "").split()), flags=re.UNICODE).strip()
            if hl and not any(b in hl.lower() for b in banned_l) and (emoji_rx is None or not emoji_rx.search(hl)) and _TZ.headline_ok(hl, vocab, headline_max):
                head = hl.upper()[:90]
                emph = [str(x) for x in _TZ.pick_emph(hl, h.get("emph") if isinstance(h.get("emph"), list) else None)][:2]
        except Exception:  # noqa: BLE001
            head, emph = None, []
        # span: cited units, else where the quote sits (inside the opener first), else the opener / the whole clip
        span = None
        if units is not None and lines:
            us = [by_unit[x] for x in lines if x in by_unit]
            span = [min(u["s"] for u in us), max(u["e"] for u in us)]
        if span is None:
            pool = [w for w in cw if op and op["s"] - 0.05 <= w["s"] and w["e"] <= op["e"] + 0.05] if op else []
            loc = _locate(quote, pool) or _locate(quote, cw)
            if loc:
                span = [loc[0]["s"], loc[1]["e"]]
            elif op:
                span = [op["s"], op["e"]]
            else:
                span = [cw[0]["s"], cw[-1]["e"]] if cw else [0.0, 0.0]
        cons = title_consistency(text, op["text"]) if op else 0.0
        out[angle] = {"angle": angle, "text": up, "headline": head, "emph": emph, "quote": quote, "span": [round(float(span[0]), 3), round(float(span[1]), 3)],
                      "opener_id": op["id"] if op else None, "consistency": cons, "consistent_with_opener": bool(op and cons >= THRESHOLDS["consistent_min"]),
                      "default": False, "title_check": {"codes": tc["codes"], "t1": tc["t1"], "judged": False, **({"warnings": list(tc["warnings"])} if tc.get("warnings") else {})}}
    hooks = [out[a] for a in ANGLES if a in out]
    if hooks:
        pick = next((x for x in hooks if x["angle"] == "kutipan_kuat" and x["consistent_with_opener"]), None) \
            or next((x for x in hooks if x["consistent_with_opener"]), None) or hooks[0]
        pick["default"] = True
        if "tanpa_nama" in pick["title_check"].get("warnings", ()):              # same promise, but the one that names the person wins when there is one
            alt = next((x for x in hooks if x is not pick and x["consistent_with_opener"] and "tanpa_nama" not in x["title_check"].get("warnings", ())), None)
            if alt is not None:
                pick["default"], alt["default"] = False, True
    return hooks, drops


def quote_ok(quote: str, cw: list[dict]) -> bool:
    return bool(quote and cw and _ad().quote_in(quote, cw))


# ============================================================================================================================ teaser span
def teaser_span(opener: dict, words: list[dict], *, lead: float = 0.08, min_s: float = 1.5, max_s: float = 4.0) -> tuple[float, float] | None:
    """The sentence itself as a teaser: from = s - lead, to = e + min(0.25, gap to the next word - 0.05).  Shorter than min_s: extend into the silence
    after it, then back into the silence before it.  Longer than max_s, still too short, or a word would be cut in half -> None."""
    s, e = float(opener["s"]), float(opener["e"])
    ws = [w for w in words or () if not NONSPEECH.match(str(w["t"]).strip())]
    prev = None
    nxt = None
    for w in ws:
        if w["s"] < s - 0.01:
            prev = w
        elif w["s"] >= e - 0.02 and nxt is None:
            nxt = w
    frm = s - lead
    if prev is not None and prev["e"] > frm:
        frm = min(prev["e"], s)                            # words touch: the lead shrinks to the available silence
    gap = (nxt["s"] - e) if nxt is not None else 0.30
    to = e + max(0.0, min(0.25, gap - 0.05))
    limit = (nxt["s"] - 0.05) if nxt is not None else e + 0.30
    if to - frm < min_s - 1e-9:
        to = max(to, min(frm + min_s, limit))
    if to - frm < min_s - 1e-9 and prev is not None:
        frm = max(prev["e"] + 0.05, to - min_s)
    if to - frm < min_s - 1e-9 and prev is None:
        frm = max(0.0, to - min_s)
    if to - frm < min_s - 1e-9 or to - frm > max_s + 1e-9:
        return None
    for w in ws:                                           # never cut a word in half
        if w["s"] + 0.04 < frm < w["e"] - 0.04 or w["s"] + 0.04 < to < w["e"] - 0.04:
            return None
    return round(frm, 3), round(to, 3)


# ============================================================================================================================ decision
def _cfg(tpl: dict | None) -> dict:
    d = (tpl or {}).get("director") or {}
    intro = (tpl or {}).get("intro") or {}
    return {"margin": float(d.get("teaser_margin", 1.0)), "payoff": float(d.get("teaser_payoff_max_s", 10.0)),
            "window": float(d.get("move_start_window_s", 6.0)),
            "mode": str(intro.get("mode", "teaser")) if tpl else "teaser",
            "min_clip": float(((intro.get("teaser") or {}).get("min_clip_s", 9.0)))}


def _decision(mode, rule, reason, *, first=None, best=None, margin=0.0, start_s=0.0, teaser=None, confidence="low", model_hint=None) -> dict:
    d = {"mode": mode, "rule": rule, "first_id": first["id"] if first else None, "best_id": best["id"] if best else None, "margin": round(float(margin), 2),
         "start_s": round(float(start_s), 3), "teaser": teaser, "reason": " ".join(reason.split())[:300], "confidence": confidence, "source": "director"}
    if model_hint:
        d["model_hint"] = " ".join(str(model_hint).split())[:300]
    return d


def decide_opening(openers: list[dict], *, clip_start: float, clip_end: float, range_locked: bool, tpl: dict | None, singing_spans=(), timing: str = "whisper",
                   words=(), punch_s: float | None = None, margin_min: float | None = None, payoff_max_s: float | None = None,
                   move_window_s: float | None = None, min_dur: float = 15.0, max_dur: float = 120.0, teaser_min: float = 1.5, teaser_max: float = 4.0,
                   verified_ids=None, model_hint: str | None = None) -> dict:
    """Model scores, code decides.  Returns the `decision` object of the director document:
    mode none (start on the first sentence) | move_start (a clearly stronger line is at/just before the start) | teaser (a clearly stronger line
    later in the clip is played first).  A teaser needs: margin >= teaser_margin, template teaser mode, the stronger line within payoff_max_s of the
    first one, and a whole-sentence span of 1.5-4 s.  Ties go to the first sentence.  `verified_ids`: render-time set of opener ids whose first word
    start_trim confirmed in the audio; given + timing not whisper -> an unverified teaser falls back to none (low_confidence).  `punch_s` is accepted
    for the interface and not used."""
    c = _cfg(tpl)
    mmin = c["margin"] if margin_min is None else float(margin_min)
    pmax = c["payoff"] if payoff_max_s is None else float(payoff_max_s)
    win = c["window"] if move_window_s is None else float(move_window_s)
    conf = "high" if timing == "whisper" else "low"
    dur_clip = clip_end - clip_start
    base = dict(start_s=clip_start, confidence=conf, model_hint=model_hint)
    first = _first_of(openers)
    if timing == "none" or not openers:
        return _decision("none", "no_transcript", "Tanpa teaser: transkrip tidak cukup untuk menilai pembuka.", first=first, **base)
    if first is None:
        return _decision("none", "first_unscored", "Tanpa teaser: kalimat pertama klip tidak punya skor.", **base)
    if first.get("ineligible_reason") == "unscored":
        return _decision("none", "first_unscored", "Tanpa teaser: kalimat pertama klip tidak punya skor.", first=first, **base)
    can_teaser = c["mode"] == "teaser"
    too_short = dur_clip < c["min_clip"]
    spans = [sp for sp in (singing_spans or ()) if (_span_overlap(clip_start, clip_end, [sp]) > 0)]
    if spans:
        return _decide_singing(openers, first, spans, base, clip_start=clip_start, clip_end=clip_end, range_locked=range_locked, can_teaser=can_teaser,
                               too_short=too_short, pmax=pmax, win=win, min_dur=min_dur, words=words, teaser_max=teaser_max)
    pool = [o for o in openers if o.get("eligible") and (o.get("position") != "first" or o is first)]
    if not pool:
        return _decision("none", "first_is_best", f"Tanpa teaser: tidak ada kalimat lain yang layak jadi pembuka selain \"{_qt(first['text'])}\".", first=first, best=first, **base)
    best = max(pool, key=lambda o: (o["total"], o is first, -o["s"]))
    others = [o for o in pool if o is not first]
    # a FIRST sentence that opens with a connective ("jadi", "soalnya", ...) leans on talk the viewer never heard: when a clean question / clash line with a
    # second voice follows within the window, the clip starts there instead (never a teaser, never in a locked range)
    fw = re.sub(r"[^\w]", "", str(first.get("text", "")).split()[0].lower()) if str(first.get("text", "")).split() else ""
    if fw in CONNECTIVE_START and not range_locked:
        def _sc(o, k):
            return int((o.get("scores", {}).get(k) or {}).get("score", 0))
        cands = [o for o in others if o.get("position") == "inside" and 0 < o["s"] - first["s"] <= win and _sc(o, "reaksi") >= 3
                 and (_sc(o, "pertanyaan") >= 3 or _sc(o, "konflik") >= 3)]
        if cands:
            alt = max(cands, key=lambda o: (o["total"], -o["s"]))
            ns = alt["s"] - 0.08
            if min_dur <= clip_end - ns <= max_dur:
                return _decision("move_start", "move_past_connective",
                                 f"Awal klip digeser ke \"{_qt(alt['text'])}\": kalimat pertama \"{_qt(first['text'])}\" diawali kata sambung dan butuh konteks.",
                                 first=first, best=alt, margin=round(alt["total"] - first["total"], 2), start_s=ns, confidence=conf, model_hint=model_hint)
    if best is first:
        top = max(others, key=lambda o: (o["total"], -o["s"])) if others else None
        t2 = top["total"] if top else 0.0
        reason = (f"Tanpa teaser: kalimat pembuka asli \"{_qt(first['text'])}\" sudah yang terkuat ({_n(first['total'])}); kandidat lain paling tinggi {_n(t2)}."
                  if top else f"Tanpa teaser: kalimat pembuka asli \"{_qt(first['text'])}\" sudah yang terkuat ({_n(first['total'])}); tidak ada kandidat lain.")
        return _decision("none", "first_is_best", reason, first=first, best=first, margin=(t2 - first["total"]) if top else 0.0, **base)
    margin = round(best["total"] - first["total"], 2)
    if margin < mmin - 1e-9:
        return _decision("none", "margin_below_threshold",
                         f"Tanpa teaser: \"{_qt(best['text'])}\" ({_n(best['total'])}) hanya unggul {_n(margin)} dari pembuka asli ({_n(first['total'])}), kurang dari {_n(mmin)} poin.",
                         first=first, best=best, margin=margin, **base)
    near = best["position"] == "pre" or (best["position"] == "inside" and best["s"] - first["s"] <= win)
    if near and not range_locked:
        ns = best["s"] - 0.08
        if min_dur <= clip_end - ns <= max_dur:
            return _decision("move_start", "move_to_stronger_opener",
                             f"Awal klip digeser ke \"{_qt(best['text'])}\" ({_n(best['total'])} vs {_n(first['total'])}): kalimat ini jelas lebih kuat dan dekat dengan awal.",
                             first=first, best=best, margin=margin, start_s=ns, confidence=conf, model_hint=model_hint)
    if best["position"] == "pre":
        why = "ada sebelum rentang yang kamu kunci" if range_locked else "menggesernya membuat durasi klip di luar batas"
        return _decision("none", "locked_range_pre", f"Tanpa teaser: kalimat terkuat \"{_qt(best['text'])}\" {why}.", first=first, best=best, margin=margin, **base)
    if not can_teaser:
        return _decision("none", "template_no_teaser", "Tanpa teaser: template ini tidak memakai teaser.", first=first, best=best, margin=margin, **base)
    if too_short:
        return _decision("none", "clip_too_short", f"Tanpa teaser: klip terlalu pendek untuk teaser ({_n(dur_clip, 1)} dtk).", first=first, best=best, margin=margin, **base)
    if timing != "whisper" and verified_ids is not None and best["id"] not in set(verified_ids):
        return _decision("none", "low_confidence", f"Tanpa teaser: waktu kata \"{_qt(best['text'])}\" belum terverifikasi di audio.", first=first, best=best, margin=margin, **base)
    d = best["s"] - first["s"]
    if d > pmax:
        return _decision("none", "payoff_too_far",
                         f"Tanpa teaser: \"{_qt(best['text'])}\" lebih kuat tapi baru muncul {_n(d, 1)} dtk setelah awal (maks {_n(pmax, 1)}); janji teaser telat ditepati.",
                         first=first, best=best, margin=margin, **base)
    span = teaser_span(best, words, min_s=teaser_min, max_s=teaser_max)
    if span is None:
        return _decision("none", "teaser_span_invalid", f"Tanpa teaser: \"{_qt(best['text'])}\" tidak bisa dijadikan potongan {_n(teaser_min, 1)}-{_n(teaser_max, 1)} dtk yang utuh.",
                         first=first, best=best, margin=margin, **base)
    return _decision("teaser", "teaser_stronger_sentence",
                     f"Teaser memutar \"{_qt(best['text'])}\" ({_n(best['total'])} vs {_n(first['total'])}, selisih {_n(margin)}); kalimat ini muncul lagi {_n(d, 1)} dtk setelah swipe.",
                     first=first, best=best, margin=margin, teaser={"from_s": span[0], "to_s": span[1], "opener_id": best["id"], "kind": "sentence"}, **base)


def _decide_singing(openers, first, spans, base, *, clip_start, clip_end, range_locked, can_teaser, too_short, pmax, win, min_dur, words, teaser_max) -> dict:
    """Singing clip: sung lines are not scored from text.  Tease the first 3 s of the song when it starts soon enough, else say so."""
    first_sing = min(float(sp.get("s") if isinstance(sp, dict) else sp[0]) for sp in spans)
    first_sing = max(first_sing, clip_start)
    d = first_sing - first["s"]
    if d <= 1.0 or first.get("sung"):
        return _decision("none", "first_is_best", "Tanpa teaser: klip langsung dibuka dengan nyanyian.", first=first, best=first, **base)
    if d <= pmax:
        if not can_teaser:
            return _decision("none", "template_no_teaser", "Tanpa teaser: template ini tidak memakai teaser.", first=first, **base)
        if too_short:
            return _decision("none", "clip_too_short", "Tanpa teaser: klip terlalu pendek untuk teaser.", first=first, **base)
        frm = first_sing - 0.08
        to = frm + 3.0
        ws = [w for w in words or () if not NONSPEECH.match(str(w["t"]).strip())]
        for w in ws:                                       # never cut a word in half: end the snippet on a word boundary
            if w["s"] + 0.04 < to < w["e"] - 0.04:
                to = w["e"] if w["e"] - frm <= teaser_max else w["s"] - 0.02
                break
        for w in ws:
            if w["s"] + 0.04 < frm < w["e"] - 0.04:
                frm = w["s"] if w["s"] > first["s"] else w["e"]
                break
        if to - frm < 1.5:
            return _decision("none", "teaser_span_invalid", "Tanpa teaser: potongan nyanyian terlalu pendek untuk teaser.", first=first, **base)
        return _decision("teaser", "singing_teaser", f"Teaser memutar nyanyian pertama ({_n(d, 1)} dtk setelah awal).", first=first,
                         teaser={"from_s": round(frm, 3), "to_s": round(to, 3), "opener_id": first["id"], "kind": "sung"}, **base)
    # singing starts too late for a teaser: move the start closer when the range is free and the clip is long
    if not range_locked and clip_end - clip_start >= 40.0:
        cand = [o for o in openers if not o.get("sung") and o.get("eligible") and first_sing - win <= o["s"] < first_sing - 0.5 and o["s"] > first["s"]]
        if cand:
            pick = min(cand, key=lambda o: o["s"])
            ns = pick["s"] - 0.08
            if clip_end - ns >= min_dur:
                return _decision("move_start", "move_to_stronger_opener", f"Awal klip digeser ke \"{_qt(pick['text'])}\", dekat dengan nyanyian pertama.",
                                 first=first, best=pick, start_s=ns, confidence=base["confidence"], model_hint=base.get("model_hint"))
    return _decision("none", "singing_payoff_too_far", f"Tanpa teaser: nyanyian baru mulai {_n(d, 1)} dtk setelah awal (maks {_n(pmax, 1)}).", first=first, **base)


def recompute_decision(director: dict, new_start: float, new_end: float, *, range_locked: bool, tpl: dict | None, words) -> dict:
    """The user changed the range in Review: redo the decision from the STORED openers (no LLM).  Positions are recomputed against the new start.
    When no stored opener starts within 1 s of the new start, the new first sentence was never scored -> none / user_range_changed."""
    ops = [copy.deepcopy(o) for o in director.get("openers", [])]
    timing = (director.get("meta") or {}).get("timing_quality", "vtt")
    old_dec = director.get("decision") or {}
    hint = old_dec.get("model_hint")
    conf = "high" if timing == "whisper" else "low"
    new_first = None
    close = [o for o in ops if abs(o["s"] - new_start) <= 1.0 and o.get("ineligible_reason") != "unscored"]
    if close:
        new_first = min(close, key=lambda o: (abs(o["s"] - new_start), len(o.get("units", []))))
    if new_first is None:
        d = _decision("none", "user_range_changed", "Tanpa teaser: rentang klip diubah, penilaian pembuka sebelumnya tidak berlaku lagi.", start_s=new_start,
                      confidence=conf, model_hint=hint)
        d["source"] = "recomputed"
        return d
    keep = []
    for o in ops:
        if o is new_first:
            o["position"] = "first"
        elif o["s"] < new_first["s"] - 0.05:
            o["position"] = "pre"
        elif o["e"] <= new_end + 0.3:
            o["position"] = "inside"
        else:
            continue                                       # now after the clip: no longer a candidate
        if o["position"] == "pre" and range_locked and o.get("eligible"):
            o["eligible"], o["ineligible_reason"] = False, "locked_range_pre: rentang dikunci, kalimat ada sebelum klip"
        keep.append(o)
    sp = (director.get("clip") or {}).get("singing_spans") or ()
    dec = decide_opening(keep, clip_start=new_start, clip_end=new_end, range_locked=range_locked, tpl=tpl, singing_spans=sp, timing=timing, words=words,
                         model_hint=hint)
    dec["source"] = "recomputed"
    return dec


# ============================================================================================================================ beats
def _snap_word_bounds(ws: list[dict], t: float, end: float) -> tuple[float, float]:
    """t -> start of the word it falls in / nearest word start within 0.35 s, end -> end of the nearest word end within 0.35 s."""
    t2, e2 = t, end
    best = None
    for w in ws:
        if w["s"] - 0.001 <= t < w["e"] - 0.001:
            best = (0.0, w["s"]); break
        d = abs(w["s"] - t)
        if d <= 0.35 and (best is None or d < best[0]):
            best = (d, w["s"])
    if best:
        t2 = best[1]
    bo = None
    for w in ws:
        d = abs(w["e"] - end)
        if d <= 0.35 and (bo is None or d < bo[0]):
            bo = (d, w["e"])
    if bo:
        e2 = bo[1]
    return t2, e2


def _beat_prio(b: dict) -> tuple:
    return (1 if b.get("_lock") else 0, b["intensity"], -ROLE_PRIORITY.index(b["role"]) if b["role"] in ROLE_PRIORITY else -99)


def validate_beats(raw: list, words: list[dict], s: float, e: float, *, speakers=None, opener: dict | None = None, ragu_words=(), laughs=()
                   ) -> tuple[list[dict], list[dict]]:
    """Model beats -> validated beat sheet (schema `beat`) + drops.
    Role in the 11 roles, intensity clamped 1-3, clipped to [s, e] (< 0.2 s left -> dropped), `words` must be spoken near the beat (a beat the model
    placed away from its phrase moves onto the phrase), t/end snap to word boundaries, no overlaps (the higher intensity wins and trims the other),
    exactly one final_punchline (the last one wins, else the last punchline is promoted), exactly one `hook` starting within 1.5 s of s (made from the
    opener when missing, `source: "code"`), at most ceil(dur/3)+2 beats, duration 0.2-8 s (setup/build/emosional 12 s), speaker from diarization.
    Kualitas WP4: `ragu_words` = words ({t, s, e}, source seconds) the ASR is unsure about: a beat whose phrase covers one is DROPPED (`ragu_word`; a
    hook beat stays but gets `ragu: True`), so no role/SFX/VFX is built on a mis-heard word ('Nabrak sepeda' that was 'Naik sepeda').  The beat carries the
    MEANING fields the model gives: `intent` (INTENTS), `laugh_after`, `trigger_quote` (verbatim from the beat words), `sfx_reason`; `laughs` ([(s, e)])
    lets the code overrule `laugh_after` with the measured laughter, and `pause_after_s` is the measured silence after the beat's last word."""
    ad = _ad()
    drops: list[dict] = []
    cw = [w for w in words if w["e"] > s - 0.3 and w["s"] < e + 0.3 and not NONSPEECH.match(str(w["t"]).strip())]
    mb = THRESHOLDS["min_beat_s"]
    beats: list[dict] = []
    for r in raw if isinstance(raw, list) else []:
        if not isinstance(r, dict):
            continue
        role = str(r.get("role", "")).strip().lower()
        try:
            t, end = float(r.get("t")), float(r.get("end"))
        except (TypeError, ValueError):
            drops.append({"what": f"beat {role or '?'}", "why": "time_invalid", "raw": r}); continue
        what = f"beat {role} {t:.2f}"
        if role not in ROLES:
            drops.append({"what": what, "why": "role_invalid: peran tidak dikenal", "raw": r}); continue
        if end <= t:
            drops.append({"what": what, "why": "time_invalid: end <= t", "raw": r}); continue
        try:
            inten = max(1, min(3, int(round(float(r.get("intensity", 1))))))
        except (TypeError, ValueError):
            inten = 1
        t0, e0 = t, end
        t, end = max(t, s), min(end, e)
        if end - t < mb:
            drops.append({"what": what, "why": "outside_range: di luar rentang klip", "raw": r}); continue
        phrase = " ".join(str(r.get("words", "")).split())
        if not phrase:
            drops.append({"what": what, "why": "words_missing", "raw": r}); continue
        near = [w for w in cw if w["e"] > t - 2.5 and w["s"] < end + 2.5]
        loc = _locate(phrase, near) if ad.quote_in(phrase, near) else None
        if loc is None:
            drops.append({"what": what, "why": "words_not_spoken: kata beat tidak diucapkan di dekat waktunya", "raw": r}); continue
        p0, p1 = loc[0]["s"], loc[1]["e"]
        rg = [w for w in ragu_words or () if w.get("s") is not None and float(w["s"]) < p1 - 0.01 and float(w["e"]) > p0 + 0.01]
        if rg and role != "hook":       # tegas lucu 3: a doubtful word is a WARNING (the beat keeps `ragu: True`), never a reason to lose the beat and its effects
            drops.append({"what": what, "why": "ragu_peringatan: beat dibangun dari kata ragu (" + ", ".join(str(w.get("t", "")).strip() for w in rg[:3]) + "), beat tetap dipakai", "raw": r, "warn": True})
        inside = [w for w in cw if w["e"] > t - 0.3 and w["s"] < end + 0.3]
        if not (p0 >= t - 0.3 and p1 <= end + 0.3) or not ad.quote_in(phrase, inside):
            t, end = max(p0, s), min(p1, e)                # the model misplaced the beat: it moves onto its phrase
        t, end = _snap_word_bounds(cw, t, end)
        t, end = max(t, s), min(end, e)
        if end - t < mb:
            drops.append({"what": what, "why": "too_short: kurang dari 0,2 dtk", "raw": r}); continue
        fx = str(r.get("fx", "auto")).strip().lower()
        intent = str(r.get("intent", "") or "").strip().lower()
        meaning = {"intent": intent if intent in INTENTS else None,
                   "laugh_after": r["laugh_after"] if isinstance(r.get("laugh_after"), bool) else None,
                   "trigger_quote": " ".join(str(r.get("trigger_quote", "") or "").split())[:80] or None,
                   "sfx_reason": " ".join(str(r.get("sfx_reason", "") or "").split())[:200] or None,
                   "mood": str(r.get("mood", "") or "").strip().lower() or None,
                   "combo_id": str(r.get("combo_id", "") or "").strip()[:40] or None}
        beats.append({"t": t, "end": end, "role": role, "intensity": inten, "words": phrase[:120], "fx": fx if fx in FX_MODES else "auto",
                      "source": "user" if r.get("source") == "user" else "director", **({"pinned": True} if r.get("pinned") else {}),
                      **({"ragu": True} if rg else {}), "_meaning": meaning})
    # hook: exactly one, starting within 1.5 s of the clip start
    hooks = sorted([b for b in beats if b["role"] == "hook"], key=lambda b: b["t"])
    keep_hook = next((b for b in hooks if b["t"] <= s + 1.5), None)
    for b in hooks:
        if b is not keep_hook:
            drops.append({"what": f"beat hook {b['t']:.2f}", "why": "hook_extra: hanya satu hook di awal klip, jadi setup"})
            b["role"] = "setup"
    if keep_hook is None:
        ow = [w for w in cw if w["s"] >= s - 0.05]
        if opener:
            ht, he = max(float(opener["s"]), s), float(opener["e"])
            ph = " ".join(str(opener["text"]).split()[:8])
        elif ow:
            ht = ow[0]["s"]
            take = []
            for w in ow:
                take.append(w)
                if SENTENCE_END.search(str(w["t"]).strip()) or len(take) >= 8:
                    break
            he, ph = take[-1]["e"], " ".join(str(w["t"]).strip() for w in take)
        else:
            ht = he = 0.0
            ph = ""
        if ph and he - ht >= mb:
            nxt = min((b["t"] for b in beats if b["t"] > ht + mb), default=None)
            if nxt is not None:
                he = min(he, nxt)
            beats.append({"t": ht, "end": he, "role": "hook", "intensity": 1, "words": ph[:120], "fx": "auto", "source": "code", "_lock": True})
            drops.append({"what": "beat hook", "why": "hook_made: model tidak memberi hook, dibuat dari kalimat pembuka"})
    # overlaps: the higher intensity wins and trims the other
    beats.sort(key=lambda b: b["t"])
    tol = THRESHOLDS["overlap_tol"]
    changed = True
    while changed:
        changed = False
        beats.sort(key=lambda b: (b["t"], b["end"]))
        for k in range(len(beats) - 1):
            a, b = beats[k], beats[k + 1]
            if b["t"] < a["end"] - tol:
                win, lose = (a, b) if _beat_prio(a) >= _beat_prio(b) else (b, a)
                if lose is b:
                    lose["t"] = win["end"]
                else:
                    lose["end"] = win["t"]
                drops.append({"what": f"beat {lose['role']} {lose['t']:.2f}", "why": f"overlap: dipotong oleh beat {win['role']}"})
                if lose["end"] - lose["t"] < mb:
                    beats.remove(lose)
                changed = True
                break
    # durations
    for b in list(beats):
        mx = 12.0 if b["role"] in LONG_BEAT_ROLES else 8.0
        if b["end"] - b["t"] > mx:
            b["end"] = b["t"] + mx
    # final punchline: exactly one
    fps = [b for b in beats if b["role"] == "final_punchline"]
    if len(fps) > 1:
        for b in fps[:-1]:
            b["role"] = "punchline"
            drops.append({"what": f"beat final_punchline {b['t']:.2f}", "why": "final_extra: hanya satu final_punchline, yang terakhir menang"})
    elif not fps:
        pls = [b for b in beats if b["role"] == "punchline"]
        if pls:
            pls[-1]["role"] = "final_punchline"
            drops.append({"what": f"beat punchline {pls[-1]['t']:.2f}", "why": "final_promoted: punchline terakhir dijadikan final_punchline"})
    # cap
    cap = int(math.ceil(max(0.0, e - s) / 3.0)) + 2
    while len(beats) > cap:
        pool = [b for b in beats if b["role"] not in ("hook", "final_punchline")]
        if not pool:
            break
        victim = min(pool, key=lambda b: (b["intensity"], b["t"]))
        beats.remove(victim)
        drops.append({"what": f"beat {victim['role']} {victim['t']:.2f}", "why": f"cap: lebih dari {cap} beat, yang paling lemah dibuang"})
    beats.sort(key=lambda b: b["t"])
    out = []
    for k, b in enumerate(beats, 1):
        spk = _speaker_at(speakers, (b["t"] + b["end"]) / 2.0) if speakers else None
        nb = {"id": f"b{k}", "t": round(b["t"], 3), "end": round(b["end"], 3), "role": b["role"], "intensity": b["intensity"], "words": b["words"],
              "speaker": spk, "fx": b["fx"], "source": b["source"]}
        if b.get("pinned"):
            nb["pinned"] = True
        if b.get("ragu"):
            nb["ragu"] = True
        mg = b.get("_meaning") or {}
        if mg.get("intent"):
            nb["intent"] = mg["intent"]
        la = mg.get("laugh_after")
        if laughs:                                         # measured laughter beats the model's claim (both directions)
            la = any(b["end"] - 0.2 <= float(x[0]) <= b["end"] + 1.5 for x in laughs if x)
        if la is not None:
            nb["laugh_after"] = bool(la)
        tq = mg.get("trigger_quote")
        if tq:
            near_b = [w for w in cw if w["e"] > b["t"] - 0.3 and w["s"] < b["end"] + 0.3]
            loc = _locate(tq, near_b) if ad.quote_in(tq, near_b) else None
            if loc is None:
                drops.append({"what": f"beat {b['role']} {b['t']:.2f}", "why": "trigger_not_spoken: trigger_quote tidak ada di kata klip pada beat ini"})
            else:
                nb["trigger_quote"] = tq
                if any(w.get("s") is not None and float(w["s"]) < loc[1]["e"] - 0.01 and float(w["e"]) > loc[0]["s"] + 0.01 for w in ragu_words or ()):
                    nb["trigger_ragu"] = True          # tegas lucu 3: kept, the review sheet shows a warning
        if mg.get("sfx_reason"):
            nb["sfx_reason"] = mg["sfx_reason"]
        if mg.get("combo_id"):
            nb["combo_id"] = mg["combo_id"]
        mood = mg.get("mood")                              # tegas lucu 3: the mood comes from the MEANING of the sentence and the reaction; a missing / unknown one is inferred from role + intent
        if mood in _MOODS:
            nb["mood"], nb["mood_source"] = mood, "model"
        else:
            import comedy_playbook as _CP
            im = _CP.infer_mood(b["role"], nb.get("intent"), nb.get("laugh_after"))
            if im:
                nb["mood"], nb["mood_source"] = im, "code"
        nxt_w = next((w for w in cw if w["s"] >= b["end"] - 0.02), None)
        if nxt_w is not None:
            nb["pause_after_s"] = round(max(0.0, float(nxt_w["s"]) - float(b["end"])), 2)
        out.append(nb)
    return out, drops


# ============================================================================================================================ few-shot examples
_LABELS = ("bagus", "buruk", "campuran")


def _example_ok(x) -> str | None:
    """None when valid, else the reason."""
    if not isinstance(x, dict):
        return "bukan objek"
    for k in ("id", "label", "clip", "what", "why", "lesson", "use_in_prompt"):
        if k not in x or x[k] in (None, ""):
            if k == "use_in_prompt" and isinstance(x.get(k), bool):
                continue
            return f"kolom {k} kosong"
    if x["label"] not in _LABELS:
        return "label bukan bagus/buruk/campuran"
    if not isinstance(x["use_in_prompt"], bool):
        return "use_in_prompt bukan boolean"
    if x.get("title") is not None and (not isinstance(x["title"], str) or len(x["title"]) > 90):
        return "title lebih dari 90 karakter"
    if len(str(x["lesson"])) > 160:
        return "lesson lebih dari 160 karakter"
    return None


def load_examples(path=None) -> list[dict]:
    """Valid few-shot entries of data/hook_examples.json (a broken entry is skipped and logged, a missing file gives [])."""
    p = Path(path) if path else EXAMPLES_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out, ids = [], set()
    for x in data.get("examples", []) if isinstance(data, dict) else []:
        why = _example_ok(x)
        if why is None and x["id"] in ids:
            why = "id ganda"
        if why:
            LOG.warning("hook example skipped (%s): %s", why, (x.get("id") if isinstance(x, dict) else x))
            continue
        ids.add(x["id"])
        out.append(x)
    return out


def _example_line(x: dict) -> str:
    tag = {"bagus": "GOOD", "buruk": "BAD", "campuran": "MIXED"}[x["label"]]
    parts = []
    if x.get("title"):
        parts.append(f"title '{x['title']}'")
    if x.get("opener_text"):
        parts.append(f"opening '{_qt(x['opener_text'], 90)}'")
    if x.get("result"):
        parts.append(f"result: {x['result']}")
    return f"- [{tag}] {x['clip']}: " + "; ".join(parts) + f". Lesson: {x['lesson']}"


def examples_block(exclude_source=None, max_n: int = 14, max_chars: int = 5200, path=None) -> str:
    """Prompt block of real results: use_in_prompt entries only, bad / good / mixed taken in turns (so the TIKUS pair sits side by side), entries of
    `exclude_source` skipped (blind tests must not see their own source), cut at max_n entries / max_chars (the last entry is dropped whole)."""
    pools = {k: [x for x in load_examples(path) if x["use_in_prompt"] and x["label"] == k and not (exclude_source and x.get("source_id") == exclude_source)]
             for k in ("buruk", "bagus", "campuran")}
    seq = []
    while any(pools.values()):
        for k in ("buruk", "bagus", "campuran"):
            if pools[k]:
                seq.append(pools[k].pop(0))
    lines: list[str] = []
    for x in seq[:max_n]:
        line = _example_line(x)
        if len("\n".join(lines + [line])) > max_chars:
            break
        lines.append(line)
    return "\n".join(lines)


def examples_version(exclude_source=None, path=None) -> str:
    """hx-<sha1 of the block, 8 hex>: goes to meta.examples_version so a result can be traced to the examples it saw."""
    return "hx-" + hashlib.sha1(examples_block(exclude_source, path=path).encode("utf-8")).hexdigest()[:8]


def add_example(entry: dict, path=None) -> None:
    """Add or replace (by id) one example; atomic write.  ValueError for an invalid entry.  P5 uses this with origin 'blind_test'."""
    why = _example_ok(entry)
    if why:
        raise ValueError(f"contoh tidak valid: {why}")
    p = Path(path) if path else EXAMPLES_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {"version": 1, "examples": []}
    entry = dict(entry)
    entry.setdefault("origin", "blind_test")
    entry.setdefault("added", date.today().isoformat())
    exs = [x for x in data.get("examples", []) if not (isinstance(x, dict) and x.get("id") == entry["id"])]
    exs.append(entry)
    data["examples"] = exs
    data.setdefault("version", 1)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ============================================================================================================================ director document
try:                                                           # the project has jsonschema 4.x, a small validator covers the case it is missing
    import jsonschema as _jsonschema
except Exception:  # noqa: BLE001
    _jsonschema = None


def load_schema(path=None) -> dict:
    return json.loads(Path(path or SCHEMA_PATH).read_text(encoding="utf-8"))


def _is_type(v, t: str) -> bool:
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "null":
        return v is None
    if t == "integer":
        return (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer())
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return False


def _mini_validate(inst, schema: dict, root: dict, path: str, errs: list[str]) -> None:
    """Small draft-07 subset (type enum const required properties additionalProperties items min/max* pattern oneOf $ref) used when jsonschema is absent."""
    if "$ref" in schema:
        node = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        _mini_validate(inst, node, root, path, errs)
        return
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(inst, t) for t in types):
            errs.append(f"{path}: harus bertipe {'/'.join(types)}")
            return
    if "const" in schema and inst != schema["const"]:
        errs.append(f"{path}: harus {schema['const']!r}")
    if "enum" in schema and inst not in schema["enum"]:
        errs.append(f"{path}: {inst!r} bukan salah satu dari {schema['enum']}")
    if "oneOf" in schema:
        ok = 0
        for sub in schema["oneOf"]:
            e2: list[str] = []
            _mini_validate(inst, sub, root, path, e2)
            ok += 0 if e2 else 1
        if ok != 1:
            errs.append(f"{path}: harus cocok dengan tepat satu bentuk (cocok {ok})")
    if isinstance(inst, str):
        if "minLength" in schema and len(inst) < schema["minLength"]:
            errs.append(f"{path}: terlalu pendek")
        if "maxLength" in schema and len(inst) > schema["maxLength"]:
            errs.append(f"{path}: terlalu panjang ({len(inst)} > {schema['maxLength']})")
        if "pattern" in schema and not re.search(schema["pattern"], inst):
            errs.append(f"{path}: tidak cocok pola {schema['pattern']}")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            errs.append(f"{path}: {inst} < {schema['minimum']}")
        if "maximum" in schema and inst > schema["maximum"]:
            errs.append(f"{path}: {inst} > {schema['maximum']}")
    if isinstance(inst, list):
        if "minItems" in schema and len(inst) < schema["minItems"]:
            errs.append(f"{path}: kurang dari {schema['minItems']} item")
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            errs.append(f"{path}: lebih dari {schema['maxItems']} item")
        if isinstance(schema.get("items"), dict):
            for k, x in enumerate(inst):
                _mini_validate(x, schema["items"], root, f"{path}[{k}]", errs)
    if isinstance(inst, dict):
        for k in schema.get("required", []):
            if k not in inst:
                errs.append(f"{path}: kolom {k} wajib ada")
        props = schema.get("properties", {})
        for k, v in inst.items():
            if k in props:
                _mini_validate(v, props[k], root, f"{path}.{k}", errs)
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: kolom {k} tidak dikenal")
            elif isinstance(schema.get("additionalProperties"), dict):
                _mini_validate(v, schema["additionalProperties"], root, f"{path}.{k}", errs)


def schema_errors(doc, schema: dict | None = None, *, use_jsonschema: bool = True) -> list[str]:
    """JSON Schema draft-07 errors of the director document (jsonschema package when available, else the small validator)."""
    schema = schema or load_schema()
    if _jsonschema is not None and use_jsonschema:
        errs = sorted(_jsonschema.Draft7Validator(schema).iter_errors(doc), key=lambda er: list(er.absolute_path))
        return [f"${''.join(f'[{p}]' if isinstance(p, int) else f'.{p}' for p in er.absolute_path)}: {er.message[:200]}" for er in errs[:30]]
    errs: list[str] = []
    _mini_validate(doc, schema, schema, "$", errs)
    return errs[:30]


def validate_director(doc: dict, words: list[dict], cand: dict | None = None) -> list[str]:
    """Errors of a director document: JSON Schema + semantic rules (times inside the clip, spoken quotes, ordered non-overlapping beats, one hook and
    one final_punchline, totals equal to the rubric, ids that exist).  Empty list = valid.  The decision is recomputed from the stored openers: when it
    differs from the stored one it is REPLACED in `doc` (source "recomputed", a warning in meta.warnings) and that is not an error.
    cand may carry `tpl` (template dict) or `template`, and `singing_spans`."""
    cand = cand or {}
    errs = schema_errors(doc)
    if errs:
        return errs
    ad = _ad()
    clip = doc["clip"]
    cs, ce = float(clip["start_s"]), float(clip["end_s"])
    if ce <= cs:
        return ["clip: end_s harus lebih besar dari start_s"]
    cw = [w for w in words or () if w["e"] > cs - 0.05 and w["s"] < ce + 0.05]
    oids = [o["id"] for o in doc["openers"]]
    if len(set(oids)) != len(oids):
        errs.append("openers: id ganda")
    for o in doc["openers"]:
        if abs(total(o["scores"]) - o["total"]) > 0.011:
            errs.append(f"openers.{o['id']}: total {o['total']} tidak sama dengan hitungan rubrik {total(o['scores'])}")
        if o["e"] < o["s"]:
            errs.append(f"openers.{o['id']}: e < s")
    dec = doc["decision"]
    for key in ("first_id", "best_id"):
        if dec.get(key) is not None and dec[key] not in oids:
            errs.append(f"decision.{key}: {dec[key]} bukan id opener")
    if dec["teaser"] and not (0 <= dec["teaser"]["from_s"] < dec["teaser"]["to_s"]):
        errs.append("decision.teaser: from_s harus lebih kecil dari to_s")
    for k, h in enumerate(doc["hooks"]):
        if h["opener_id"] is not None and h["opener_id"] not in oids:
            errs.append(f"hooks[{k}]: opener_id {h['opener_id']} tidak ada")
        if cw and not ad.quote_in(h["quote"], cw):
            errs.append(f"hooks[{k}]: kutipan tidak diucapkan di klip")
        if len([x for x in doc["hooks"] if x["default"]]) > 1:
            errs.append("hooks: lebih dari satu hook default")
    if doc["hooks"] and not any(h["default"] for h in doc["hooks"]):
        errs.append("hooks: tidak ada hook default")
    beats = doc["beats"]
    prev_end = None
    for b in beats:
        if b["t"] < cs - 0.05 or b["end"] > ce + 0.05 or b["end"] <= b["t"]:
            errs.append(f"beats.{b['id']}: waktu di luar rentang klip")
        if prev_end is not None and b["t"] < prev_end - THRESHOLDS["overlap_tol"]:
            errs.append(f"beats.{b['id']}: tumpang tindih atau tidak berurutan")
        prev_end = b["end"]
        if cw and not ad.quote_in(b["words"], [w for w in cw if w["e"] > b["t"] - 0.3 and w["s"] < b["end"] + 0.3]):
            errs.append(f"beats.{b['id']}: kata beat tidak diucapkan di waktunya")
    if sum(1 for b in beats if b["role"] == "final_punchline") > 1:
        errs.append("beats: lebih dari satu final_punchline")
    if sum(1 for b in beats if b["role"] == "hook") > 1:
        errs.append("beats: lebih dari satu hook")
    if beats and len(beats) > int(math.ceil((ce - cs) / 3.0)) + 2:
        errs.append("beats: terlalu banyak untuk durasi klip")
    for kind in ("sfx", "vfx"):
        for x in doc["fx"][kind]:
            if x["t"] < cs - 0.1 or x["t"] > ce + 0.5:
                errs.append(f"fx.{kind}: waktu {x['t']} di luar klip")
    if errs:
        return errs
    if dec.get("rule") == "story4":                        # Story4: the decision is the composer's teaser of the story (checked by ai_director.story_check), not the rubric's
        return []
    # the decision is code's job: recompute it from the stored openers and replace a different one
    tpl = cand.get("tpl")
    if tpl is None:
        try:
            import templates as _T
            tpl = _T.load_template(cand.get("template") or clip.get("template") or "podcast")
        except Exception:  # noqa: BLE001
            tpl = None
    timing = doc["meta"].get("timing_quality", "vtt")
    new = decide_opening(doc["openers"], clip_start=cs, clip_end=ce, range_locked=bool(clip.get("range_locked")), tpl=tpl,
                         singing_spans=cand.get("singing_spans") or (), timing=timing, words=cw, model_hint=dec.get("model_hint"))
    same = all(new.get(k) == dec.get(k) for k in ("mode", "rule", "first_id", "best_id", "start_s")) and abs(new["margin"] - dec["margin"]) < 0.011 \
        and (new["teaser"] or None) == (dec["teaser"] or None)
    if not same:
        new["source"] = "recomputed"
        doc["decision"] = new
        doc["meta"].setdefault("warnings", []).append("decision dihitung ulang dari skor opener (berbeda dari dokumen)")
    return []


def compact(director: dict | None) -> dict | None:
    """Small form for plan["director"] and the Review page: decision, the top 5 openers (with their rubric), the hooks and the timing quality."""
    if not director:
        return None
    ops = []
    for o in sorted(director.get("openers", []), key=lambda o: o.get("rank", 99))[:5]:
        ops.append({"id": o["id"], "text": o["text"], "total": o["total"], "rank": o.get("rank"), "position": o["position"], "eligible": o["eligible"],
                    "ineligible_reason": o.get("ineligible_reason"), "s": o["s"], "e": o["e"],
                    "scores": {k: {"score": v["score"], "evidence": v.get("evidence", "")} for k, v in (o.get("scores") or {}).items()}})
    return {"version": director.get("version", 2), "decision": director.get("decision"), "openers": ops,
            "hooks": [{"text": h["text"], "angle": h["angle"], "consistent": h.get("consistent_with_opener"), "default": h.get("default", False)}
                      for h in director.get("hooks", [])],
            "timing_quality": (director.get("meta") or {}).get("timing_quality"), "n_beats": len(director.get("beats", []))}
