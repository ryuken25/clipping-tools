"""start_trim: where a clip may START (and how much tail room a locked range keeps at its END).

Pure core: pick_start() / pick_end_room() work on word lists + an energy envelope, no I/O, no model.
I/O wrappers: refine_start() / refine_end() cut a 7 s window of the source, run Whisper on it (cached) and build the envelope.
Times are SOURCE seconds unless named *_rel.  Timing authority: energy onset > Whisper word start > VTT word start (VTT only locates a word).
Never returns a start inside a word.  Locked ranges (P5 v4 rule): the range the plan hashed is used AS GIVEN unless the cut falls inside a sound.  Cut inside a word: back to the onset
of THAT word (<= 1.5 s back; when none, forward to the next whole word's onset), reported.  Cut in silence right before an onset (< the usual lead): back into the silence for the lead
(<= 0.15 s, never into the previous sound).  Cut on the tail of the previous word: forward (silence only).  Never forward over a word onset.
The wrappers never raise: any failure returns a "fallback" pick (start unchanged unless it sits inside a sound).
"""
from __future__ import annotations

import difflib
import json
import math
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

PAD_S = 0.08              # audio kept before the first word's energy onset
PAD_MIN_S = 0.03          # tight gap: never less than this unless the gap itself is smaller
HOP_S = 0.005             # envelope hop
FRAME_S = 0.010           # envelope frame (RMS window)
WIN_BEFORE_S, WIN_AFTER_S = 4.0, 3.0   # refine window = [t-4, t+3] = 7 s (pre-roll for Whisper context + back search)
SENT_GAP_S = 0.35         # previous word closer than this and no . ? ! = same sentence
BACK_MAX_S = 2.5          # unlocked: how far before t the sentence start may be
FWD_MAX_S = 1.5           # unlocked: how far after t the next onset may be (warn beyond)
LOCK_BACK_MAX_S = 1.5     # locked: mid-word start may extend back at most this much (P5 v3 used 0.6 and left m1 mid-word)
LOCK_PAD_BACK_S = 0.15    # locked: silence right before an onset may be used for the lead pad, this far back at most
ONSET_SEARCH = {"whisper": (0.35, 0.45), "vtt": (0.40, 0.90), "energy": (0.0, 0.0)}   # (before, after) the word start
SPEECH_REL_DB = -25.0     # speech threshold relative to the speech reference level
MIDWORD_REL_DB = -12.0    # energy at the cut point this close to speech level = inside a sound
TAIL_NEED_S = 0.45        # locked end: last word end -> range end (0.25 end guard + 0.1 sting offset + 0.1 margin)
TAIL_MIN_STING_S = 0.37   # the least room that still fits the end sting
TAIL_EXT_MAX_S = 0.6      # locked end: silence-only extension cap
MIDWORD_EXT_MAX_S = 0.9   # locked end inside a word: finishing the word may need more than the silence cap
CLEAN_HEAD_REL_DB = -19.0  # clean_start: the 40 ms after the cut stay this far under the speech reference (source level)
STING_MIN_ROOM_S = 0.25   # the renderer keeps >= 0.25 s after the last word (end_min_after_word_s): room for the end sting


@dataclass
class Envelope:
    t0: float              # source time of db[0]
    hop: float             # = HOP_S
    db: list               # 10*log10(mean square) per hop (10 ms frames)
    ref_db: float          # speech reference (p70 of frames within 30 dB of max)
    floor_db: float        # p20 of the window


@dataclass
class StartPick:
    start_s: float                       # the cut (source s), floored to the source frame grid
    first_word: str | None = None
    word_start_s: float | None = None    # Whisper/VTT start of that word
    onset_s: float | None = None         # refined energy onset
    onset_src: str = "none"              # "energy" | "whisper" | "vtt" | "none"
    pad_s: float = 0.0                   # onset_s - start_s
    prev_end_s: float | None = None      # end of the previous sound's energy
    case: str = "fallback"               # in_word | in_gap | near_onset | sentence_back | tight_gap | locked_silence | locked_backext | fallback
    moved_s: float = 0.0                 # start_s - t
    warnings: list = field(default_factory=list)   # Indonesian, shown in rec / Review

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class EndRoom:
    end_s: float
    last_word_end_s: float | None = None
    next_onset_s: float | None = None
    extended_s: float = 0.0
    sting_room: bool = False
    case: str = "fallback"               # ok | extended | midword_extended | no_room | fallback
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------------------------ pure helpers
def _norm_words(ws) -> list[dict]:
    out = []
    for w in ws or []:
        try:
            s = float(w["s"] if "s" in w else w["start"])
            e = float(w["e"] if "e" in w else w["end"])
            tx = str(w["t"] if "t" in w else w.get("text", ""))
        except (KeyError, TypeError, ValueError):
            continue
        if tx.startswith("["):
            continue
        out.append({"s": s, "e": e, "t": tx})
    out.sort(key=lambda w: w["s"])
    return out


def _wnorm(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", str(s).lower())


def _fuzzy(a: str, b: str) -> float:
    a, b = _wnorm(a), _wnorm(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def same_first_word(a: str, b: str) -> bool:
    """The FIRST word of an opener, spelled by two sources ('tur' = how the VTT writes it, 'Tour' = how it is spoken / titled).  Same normalised token, or the same first
    letter and a difflib ratio >= 0.8 (the 3-letter 'tur' ~ 'tour' = 0.857 passes; 'tur' ~ 'tikus' = 0.5 does not).  Looser than hook_engine.fuzzy_match on purpose: that
    one guards a TITLE word against a cut word, this one decides which word may stand first when the energy onset has already proven that a sound starts there."""
    a, b = _wnorm(a), _wnorm(b)
    if not a or not b:
        return False
    if a == b:
        return True
    return a[0] == b[0] and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def envelope_from_samples(x, sr: int, t0: float, hop: float = HOP_S) -> Envelope:
    """10 ms RMS frames every `hop` seconds (power in dB), plus the speech reference and noise floor."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    win, step = max(1, int(round(FRAME_S * sr))), max(1, int(round(hop * sr)))
    if len(x) < win + step:
        return Envelope(t0, hop, [], -30.0, -60.0)
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, len(x) - win + 1, step)
    p = (cs[starts + win] - cs[starts]) / win
    db = 10.0 * np.log10(p + 1e-12)
    mx = float(db.max())
    near = db[db > mx - 30.0]
    ref = float(np.percentile(near, 70)) if near.size else mx
    return Envelope(float(t0), float(hop), [round(float(v), 2) for v in db], ref, float(np.percentile(db, 20)))


def _thr(env: Envelope) -> float:
    """Speech threshold: 10 dB over the noise floor, but always inside [ref - 25, ref - 15] (a window full of laughter / fast speech has a high p20 floor)."""
    return max(min(env.floor_db + 10.0, env.ref_db - 15.0), env.ref_db + SPEECH_REL_DB)


def _i(env: Envelope, t: float) -> int:
    return int(round((t - env.t0) / env.hop))


def _t(env: Envelope, i: int) -> float:
    return env.t0 + i * env.hop


def _onsets(env: Envelope, lo: float, hi: float, thr: float | None = None) -> list[float]:
    """Energy onsets in [lo, hi]: 3 hops >= thr right after >= 20 ms below thr (a decaying tail is NOT an onset), walked back over a rising plosive (<= 20 ms)."""
    thr = _thr(env) if thr is None else thr
    n = len(env.db)
    res = []
    for i in range(max(4, _i(env, lo)), min(n - 3, _i(env, hi)) + 1):
        d = env.db
        if d[i] >= thr and d[i + 1] >= thr and d[i + 2] >= thr and max(d[i - 4:i]) < thr:
            j = i
            for _ in range(4):
                if j > 0 and d[j - 1] < d[j] - 1.0 and d[j - 1] >= env.floor_db + 6.0:
                    j -= 1
                else:
                    break
            res.append(_t(env, j) + FRAME_S / 2)       # centre of the 10 ms frame
    return res


def energy_onset(env: Envelope, approx: float, before: float, after: float, thr: float | None = None) -> float | None:
    """The energy onset nearest to `approx` within [approx - before, approx + after], or None."""
    if env is None or len(env.db) < 40:
        return None
    c = _onsets(env, approx - before, approx + after, thr)
    return min(c, key=lambda o: abs(o - approx)) if c else None


def prev_sound_end(env: Envelope, onset: float, back: float = BACK_MAX_S) -> float | None:
    """End of the last sound (hop >= speech threshold) before `onset` - 0.03, None if none within `back` seconds."""
    thr = _thr(env)
    hi, lo = _i(env, onset - 0.03), max(0, _i(env, onset - back))
    for i in range(min(hi, len(env.db) - 1), lo - 1, -1):
        if env.db[i] >= thr:
            return _t(env, i + 1)
    return None


def _sound_end(env: Envelope, t: float, limit: float = 2.0) -> float | None:
    """First time >= t where 3 consecutive hops fall below the speech threshold (the sound that is going on at t has ended)."""
    thr = _thr(env)
    for i in range(max(0, _i(env, t)), min(len(env.db) - 3, _i(env, t + limit))):
        if env.db[i] < thr and env.db[i + 1] < thr and env.db[i + 2] < thr:
            return _t(env, i)
    return None


def is_midword(env: Envelope, t: float) -> bool:
    """Energy right after the cut point is within 12 dB of the speech level: the cut falls inside a sound."""
    if env is None or len(env.db) < 40:
        return False
    i = _i(env, t)
    if i < 0 or i >= len(env.db):
        return False
    seg = env.db[i:i + 3]
    return bool(seg) and max(seg) >= env.ref_db + MIDWORD_REL_DB


def inside_sound(env: Envelope, t: float) -> bool:
    """The cut falls INSIDE a sound: speech-level energy right after t (is_midword) AND sound already going on in the 25 ms before t.  A cut in a quiet dip a few ms before an
    onset is NOT inside a sound (P5 v3 m1: the plan start sat 15 ms before the onset of 'Rumah', is_midword looked 30 ms ahead, saw the onset, and the start was thrown back 1.4 s
    to an earlier word)."""
    if not is_midword(env, t):
        return False
    i = _i(env, t)
    thr = _thr(env)
    before = env.db[max(0, i - 5):i + 1]
    return bool(before) and max(before) >= thr


def _decaying(env: Envelope, t: float, drop_db: float = 4.0) -> bool:
    """The energy 40-70 ms after t is >= drop_db below the energy at t: t sits on the DECAYING TAIL of a sound, not inside a word that goes on."""
    i = _i(env, t)
    if i < 0 or i + 14 > len(env.db):
        return False
    head = max(env.db[i:i + 3])
    later = sum(env.db[i + 8:i + 14]) / 6.0
    return later <= head - drop_db


def _silent_between(env: Envelope, a: float, b: float, min_len: float) -> bool:
    """True when [a, b] holds a quiet run (below the speech threshold) of >= min_len s: two words with such a pause are not one sentence (VTT times have no gaps)."""
    thr, run, need = _thr(env), 0, int(round(min_len / env.hop))
    for i in range(max(0, _i(env, a)), min(len(env.db), _i(env, b) + 1)):
        run = run + 1 if env.db[i] < thr else 0
        if run >= need:
            return True
    return False


def _floor_grid(t: float, fps: float) -> float:
    return max(0.0, math.floor(t * fps + 1e-6) / fps)


def _grid_cut(cut: float, prev_e: float | None, onset: float, fps: float) -> float:
    """Floor to the frame grid (the pipeline ceils to it), but never into the previous sound's tail: then the next grid point is used when it still leaves PAD_MIN."""
    g = _floor_grid(cut, fps)
    if prev_e is not None and g < prev_e + 0.005:
        up = math.ceil(cut * fps - 1e-6) / fps
        if up <= onset - 0.02:
            return up
    return g


def clean_start(env: Envelope, cut: float, onset: float, fps: float) -> float:
    """P5 gate fix: the first 40 ms after the cut must be QUIET (every hop below the speech threshold).  A cut that lands on the decaying tail of the previous sound
    or on a click (P5 m1: the cut sat 40 ms into a tail at -3 dB under speech, m2: a 10 ms tick, both with a clean word onset 0.08 s later) moves forward on the frame
    grid to the first point whose 40 ms are quiet, never closer than 0.02 s to the onset (the word keeps >= 20 ms of lead).  No quiet point: the quietest one
    when it is clearly quieter than the original, else the cut is left alone.  Moves forward only."""
    if env is None or len(env.db) < 40:
        return cut
    thr = min(_thr(env), env.ref_db + CLEAN_HEAD_REL_DB)       # the render lifts quiet material by ~6 dB (loudness gain + dialogue chain): keep a margin to the gate's -12 dB

    def head_max(c: float) -> float:
        a = _i(env, c)
        b = max(a + 1, min(_i(env, c + 0.04), _i(env, onset - 0.005)))
        seg = env.db[max(0, a):b]
        return max(seg) if seg else -200.0

    base = head_max(cut)
    if base < thr:
        return cut
    best, best_v = cut, base
    k = 0
    while True:
        g = math.ceil((cut + 1e-6) * fps - 1e-6) / fps + k / fps
        if g > onset - 0.02 + 1e-9:
            break
        v = head_max(g)
        if v < thr:
            return round(g, 3)
        if v < best_v - 6.0:
            best, best_v = g, v
        k += 1
    return round(best, 3)


def shift_words(words_rel: list[dict], pre: float) -> list[dict]:
    """Pre-roll ASR -> clip-relative words: keep words that end >= 0.10 s after the clip start and do not start before it (-0.05), then t -= pre."""
    out = []
    for w in words_rel or []:
        s, e = float(w["start"]) - pre, float(w["end"]) - pre
        if e < 0.10 or s < -0.05:
            continue
        out.append(dict(w, start=round(max(0.0, s), 3), end=round(e, 3)))
    return out


def clamp_tail_words(words_rel: list[dict], sound_end_rel: float, slack: float = 0.05) -> tuple[list[dict], int]:
    """Whisper stretches the last word into the silence / laugh after it (TIKUS: 'naturnya' ended 0.6 s late) and invents words in a quiet tail, so the renderer
    thinks the speech runs to the end of the clip and drops the end sting.  Energy rules: words that start after the last sound are dropped, later ends are
    clamped to the last sound end.  Returns (words, n_changed)."""
    out, n = [], 0
    for w in words_rel or []:
        s_, e_ = float(w["start"]), float(w["end"])
        if str(w.get("text", "")).startswith("["):
            out.append(w)
        elif s_ >= sound_end_rel + slack:
            n += 1
        elif e_ > sound_end_rel + slack:
            out.append(dict(w, end=round(max(s_ + 0.05, sound_end_rel), 3)))
            n += 1
        else:
            out.append(w)
    return out, n


def ensure_first_word(words_rel: list[dict], first_word: str | None, onset_rel: float, dur: float = 0.22) -> tuple[list[dict], bool]:
    """The clip ASR sometimes drops (or mis-times before the cut) the short first word the energy onset proves is there (TIKUS: 'Tur' sat 0.8 s early in the
    silence before the cut and was discarded, so the first caption read 'TIKUS ...').  When no clip word matches `first_word` near the onset, insert it at the
    onset and push the words that overlap it.  Returns (words, inserted)."""
    fw = re.sub(r"[^\w]+$", "", str(first_word or "")).strip()
    if not fw or onset_rel < 0:
        return list(words_rel or []), False
    ws = sorted((dict(w) for w in words_rel or []), key=lambda w: float(w["start"]))
    near = [w for w in ws if float(w["start"]) < onset_rel + 0.5]
    if any(_fuzzy(w.get("text", ""), fw) >= 0.6 for w in near):
        return ws, False
    end = onset_rel + dur
    for w in ws:
        if float(w["start"]) < end + 0.02:
            shift = end + 0.02 - float(w["start"])
            w["start"] = round(float(w["start"]) + shift, 3)
            w["end"] = round(max(float(w["end"]), float(w["start"]) + 0.08), 3)
    ws.insert(0, {"start": round(onset_rel, 3), "end": round(end, 3), "text": fw, "nsp": 0.0, "source": "start_trim"})
    return ws, True


def enforce_first_word(words_rel: list[dict], raw_rel: list[dict] | None, required: str | None, onset_rel: float, *, spellings: Sequence[str] = (),
                       dur: float = 0.22) -> tuple[list[dict], dict]:
    """The opener the director chose decides the FIRST caption: the word `required` must be the first clip word, timed at the energy onset (`onset_rel`, clip seconds).
    TIKUS v4: the opener was 'tur tikus kota New York' (spoken 'Tour'), Whisper timed 'Tur,' 0.8 s early (before the cut, so shift_words dropped it) and the first caption
    read 'TIKUS'.  Steps: (1) a clip word near the onset that is `required` stays (it only has to be first), (2) else a mis-timed word of the RAW pre-roll ASR
    (`raw_rel`, clip seconds, nothing filtered) that is `required` within [-1.2, +0.3] s of the onset is moved to the onset, (3) else it is inserted.  Words that start
    before the onset - 0.12 s and are not `required` sound like ASR ghosts in the silence before the first sound: dropped.  `spellings` (title / VTT words) choose the
    spelling of a moved / inserted word ('Tour' over 'Tur').  Returns (words, {"action": "ok"|"moved"|"inserted"|"skip", "text", "dropped": n})."""
    fw = re.sub(r"[^\w]+$", "", str(required or "")).strip()
    info = {"action": "skip", "text": None, "dropped": 0}
    if not fw or onset_rel is None or onset_rel < 0:
        return list(words_rel or []), info
    spell = next((x for x in spellings if same_first_word(x, fw) and _wnorm(x)), None) or fw
    spell = re.sub(r"[^\w]+$", "", spell)
    ws = sorted((dict(w) for w in words_rel or []), key=lambda w: float(w["start"]))
    def _is(w):
        return same_first_word(w.get("text", ""), fw) and not str(w.get("text", "")).startswith("[")
    hit = next((w for w in ws if _is(w) and float(w["start"]) < onset_rel + 0.5 and float(w["end"]) > onset_rel - 0.35), None)
    if hit is None:
        raw = [dict(w) for w in raw_rel or [] if _is(w) and onset_rel - 1.2 <= float(w["start"]) <= onset_rel + 0.3]
        if raw:
            r = min(raw, key=lambda w: abs(float(w["start"]) - onset_rel))
            d = min(0.45, max(dur, float(r["end"]) - float(r["start"])))
            hit = dict(r, start=round(onset_rel, 3), end=round(onset_rel + d, 3), source="start_trim")
            hit["text"] = spell if _wnorm(spell) != _wnorm(hit.get("text", "")) and len(_wnorm(spell)) >= len(_wnorm(hit.get("text", ""))) else hit["text"]
            ws.append(hit)
            info["action"] = "moved"
        else:
            hit = {"start": round(onset_rel, 3), "end": round(onset_rel + dur, 3), "text": spell, "nsp": 0.0, "source": "start_trim"}
            ws.append(hit)
            info["action"] = "inserted"
    else:
        info["action"] = "ok"
        if hit.get("text") and len(_wnorm(spell)) > len(_wnorm(hit["text"])) and _wnorm(hit["text"]) != _wnorm(spell):
            hit["text"] = spell                      # same word, the longer (title / VTT) spelling wins: 'tur' -> 'tour'
    info["text"] = hit["text"]
    ws = sorted(ws, key=lambda w: (float(w["start"]), 0 if w is hit else 1))
    out = []
    for w in ws:
        if w is hit or float(w["start"]) >= float(hit["start"]) - 1e-9:
            out.append(w)
        elif float(w["start"]) < onset_rel - 0.12 and not _is(w):
            info["dropped"] += 1                     # a ghost before the first sound
        else:
            out.append(w)
    hs, he = float(hit["start"]), float(hit["end"])
    for w in out:                                    # the words after the first one never overlap it
        if w is not hit and float(w["start"]) >= hs - 1e-9 and float(w["start"]) < he + 0.02:
            shift = he + 0.02 - float(w["start"])
            w["start"] = round(float(w["start"]) + shift, 3)
            w["end"] = round(max(float(w["end"]), float(w["start"]) + 0.08), 3)
    return out, info


def check_lead(words_rel: list[dict], begin_rel: float, pad: float = PAD_S) -> tuple[float, list[str]]:
    """A clip word that straddles `begin_rel` means the plan's begin falls inside it: move begin back to its start - pad."""
    for w in sorted(words_rel or [], key=lambda w: float(w["start"])):
        s, e = float(w["start"]), float(w["end"])
        if s < begin_rel - 0.01 and e > begin_rel + 0.03 and not str(w.get("text", "")).startswith("["):
            nb = max(0.0, s - pad)
            return round(nb, 3), [f"awal klip jatuh di tengah kata '{w.get('text')}': dimundurkan {begin_rel - nb:.2f} dtk"]
    return begin_rel, []


# ------------------------------------------------------------------------------------------ pick_start
def _fallback(t: float, words: list[dict], env, fps: float, pad: float, why: str, locked: bool) -> StartPick:
    warns = [why]
    tgt = next((w for w in words if abs(w["s"] - t) <= 0.6), None)
    if tgt is not None and not locked and (env is None or is_midword(env, t)):
        cut = _floor_grid(max(0.0, tgt["s"] - pad), fps)
        return StartPick(round(cut, 3), tgt["t"], tgt["s"], None, "whisper", tgt["s"] - cut, None, "fallback", cut - t, warns)
    return StartPick(round(t, 3), None, None, None, "none", 0.0, None, "fallback", 0.0, warns)


def pick_start(words_abs, t: float, *, env: Envelope | None, hint: str | None = None, words_src: str = "whisper",
               locked: bool = False, range_start: float | None = None, range_end: float | None = None,
               fps: float = 25.0, pad: float = PAD_S, pinned_t: Sequence[float] = ()) -> StartPick:
    W = _norm_words(words_abs)
    t = float(t)
    if env is None or len(env.db) < 40:
        return _fallback(t, W, env, fps, pad, "tanpa envelope energi: awal disesuaikan ke kata terdekat saja", locked)
    warns: list[str] = []
    thr = _thr(env)
    before, after = ONSET_SEARCH.get(words_src, ONSET_SEARCH["whisper"])
    rs = float(range_start if range_start is not None else t)

    if locked:
        return _pick_locked(W, t, rs, range_end, env, thr, words_src, fps, pad, pinned_t, warns, hint)

    # 1. target word
    target, case = None, "in_gap"
    if hint:
        cand = [w for w in W if abs(w["s"] - t) <= 1.0 and _fuzzy(w["t"], hint) >= 0.75]
        if cand:
            target = min(cand, key=lambda w: abs(w["s"] - t))
            case = "near_onset" if abs(target["s"] - t) <= 0.15 else "in_gap"
    if target is None:
        w_in = next((w for w in W if w["s"] < t < w["e"]), None)
        w_near = next((w for w in W if abs(t - w["s"]) <= 0.15), None)
        if w_in is not None:
            target, case = w_in, "in_word"
        elif w_near is not None:
            target, case = w_near, "near_onset"
        else:
            target = next((w for w in W if w["s"] >= t - 0.05), None)
            case = "in_gap"
    if target is None:
        return _fallback(t, W, env, fps, pad, "tidak ada kata di sekitar titik awal", locked)

    # 2. the whole first sentence
    while True:
        k = W.index(target)
        p = W[k - 1] if k > 0 else None
        if (p is not None and (target["s"] - p["e"]) < SENT_GAP_S and not p["t"].rstrip().endswith((".", "?", "!"))
                and t - p["s"] <= BACK_MAX_S and not _silent_between(env, p["s"], target["s"] + after, SENT_GAP_S)):
            target, case = p, "sentence_back"
        else:
            if p is not None and (target["s"] - p["e"]) < SENT_GAP_S and not p["t"].rstrip().endswith((".", "?", "!")):
                warns.append(f"kalimat pertama dimulai lebih dari {BACK_MAX_S:.1f} dtk sebelum titik awal: dipotong di kata '{target['t']}'")
            break
    if target["s"] - t > FWD_MAX_S:
        warns.append(f"kata pertama '{target['t']}' {target['s'] - t:.1f} dtk setelah titik awal director")

    # 3. timing: the energy onset wins over the word start
    onset = energy_onset(env, target["s"], before, after)
    onset_src = "energy" if onset is not None else words_src
    if onset is None:
        onset = target["s"]
        warns.append("onset energi tidak ketemu: waktu awal kata dari transkrip dipakai")
    prev_e = prev_sound_end(env, onset)

    # 4. the cut
    cut = onset - pad
    tight = prev_e is not None and cut < prev_e + 0.02
    if tight:
        lo, hi = prev_e, max(prev_e + env.hop, onset - PAD_MIN_S)
        seg = env.db[max(0, _i(env, lo)):_i(env, hi) + 1]
        cut = lo + (min(range(len(seg)), key=lambda k: seg[k]) * env.hop if seg else 0.0)
        cut = min(cut, onset - 0.01)
        case = "tight_gap"
        warns.append(f"celah sempit {onset - prev_e:.2f} dtk antara kata sebelumnya dan kata pertama")
    for p in pinned_t:
        if rs <= p < cut:
            cut = min(cut, p - 0.05)
            warns.append("SFX pinned di hening awal: pangkas dibatasi")
    cut = _grid_cut(cut, prev_e, onset, fps)
    cut = clean_start(env, cut, onset, fps)
    first = target
    return StartPick(round(cut, 3), first["t"], first["s"], round(onset, 3), onset_src, round(onset - cut, 3),
                     None if prev_e is None else round(prev_e, 3), case, round(cut - t, 3), warns)


def _pick_locked(W, t, rs, range_end, env, thr, words_src, fps, pad, pinned_t, warns, hint=None) -> StartPick:
    """A user range: silence-only forward trim (never over an onset), mid-word -> back to that word's onset (<= 0.6 s)."""
    cut, case, onset, onset_src = rs, "locked_silence", None, "none"
    mid = inside_sound(env, rs) and not _decaying(env, rs)
    if mid:
        ons = [o for o in _onsets(env, rs - LOCK_BACK_MAX_S, rs) if o <= rs]
        if ons:
            # the word that straddles the cut (Whisper) names the onset to go back to: the nearest energy onset to ITS start, else the last onset before the cut
            sw = next((w for w in W if w["s"] < rs - 0.02 and w["e"] > rs + 0.02), None)
            near = [o for o in ons if sw is not None and abs(o - sw["s"]) <= 0.3]
            onset, onset_src = (min(near, key=lambda o: abs(o - sw["s"])) if near else ons[-1]), "energy"
            want = onset - pad
            cut = max(rs - LOCK_BACK_MAX_S, want)
            if want < rs - LOCK_BACK_MAX_S:
                warns.append(f"awal rentang di tengah kata: mundur dibatasi {LOCK_BACK_MAX_S:.1f} dtk, kata pertama mungkin terpotong")
            warns.append(f"awal rentang di tengah kata{'' if sw is None else ' ' + repr(sw['t'])}: mundur {rs - cut:.2f} dtk ke onset kata ({onset:.3f})")
            case = "locked_backext"
            prev_e = prev_sound_end(env, onset)
            cut = _grid_cut(cut, prev_e, onset, fps)
            cut = min(cut, rs)
        else:
            warns.append(f"awal rentang di tengah kata dan onsetnya tidak ketemu dalam {LOCK_BACK_MAX_S:.1f} dtk ke belakang: maju ke kata utuh berikutnya")
            mid = False                                        # fall through to the forward branch below (first whole word after the cut)
    if not mid:
        h = _onsets(env, rs, rs + 6.0)
        s = _onsets(env, rs, rs + 6.0, thr - 6.0)                  # softer words that the main threshold would miss
        cands = [o for o in h + s if o >= rs - 1e-6]
        if cands:
            onset, onset_src = min(cands), "energy"
            want = onset - pad
            if want > rs + 0.02:
                prev_e = prev_sound_end(env, onset)
                cut = _grid_cut(want, prev_e, onset, fps)
                cut = max(rs, cut)
            elif onset - rs < pad - 1e-6 and not _decaying(env, rs):
                # the cut sits in a short dip right before the onset: give the word its lead inside that silence (never into the previous sound, never > 0.15 s back)
                prev_e = prev_sound_end(env, onset)
                lo = max(rs - LOCK_PAD_BACK_S, (prev_e + 0.01) if prev_e is not None else rs - LOCK_PAD_BACK_S)
                back = max(onset - pad, lo)
                if back < rs - 0.005:
                    cut = min(rs, _grid_cut(back, prev_e, onset, fps))
                    if cut < rs - 0.005:
                        case = "locked_pad_back"
                        warns.append(f"awal rentang {rs - cut:.2f} dtk lebih awal untuk lead kata pertama (celah hening sebelum onset)")
            cut = max(min(rs, cut) if case == "locked_pad_back" else rs, clean_start(env, cut, onset, fps))
            for p in pinned_t:
                if rs <= p < cut:
                    cut = min(cut, p - 0.05)
                    warns.append("SFX pinned di hening awal: pangkas dibatasi")
                    cut = max(rs, _floor_grid(cut, fps))
            if range_end is not None and cut > range_end - 5.0:
                cut = rs
                warns.append("rentang hampir tanpa ucapan: awal tidak diubah")
        else:
            warns.append("tidak ada onset ucapan di rentang: awal tidak diubah")
    first = next((w for w in W if onset is not None and w["e"] > onset - 0.05 and w["s"] < onset + 0.6), None)
    if hint and onset is not None:             # the opener's own first word ('tur') beats the nearest Whisper word ('tikus') when Whisper timed it early (its energy is the onset)
        hw = [w for w in W if same_first_word(w["t"], hint) and onset - 1.2 <= w["s"] <= onset + 0.4]
        if hw and (first is None or not same_first_word(first["t"], hint)):
            first = min(hw, key=lambda w: abs(w["s"] - onset))
    if first is None:
        first = next((w for w in W if w["s"] >= cut - 0.05), None)
    prev_w = [w for w in W if first is not None and w["e"] <= first["s"] + 1e-6]
    if prev_w and first is not None and first["s"] - prev_w[-1]["e"] < SENT_GAP_S and not prev_w[-1]["t"].rstrip().endswith((".", "?", "!")) and prev_w[-1]["e"] > rs - 0.05:
        warns.append("kalimat pertama tidak utuh (rentang dikunci)")
    prev_e_out = prev_sound_end(env, onset) if onset is not None else None
    return StartPick(round(cut, 3), first["t"] if first else None, first["s"] if first else None,
                     None if onset is None else round(onset, 3), onset_src, round((onset - cut) if onset is not None else 0.0, 3),
                     None if prev_e_out is None else round(prev_e_out, 3), case, round(cut - t, 3), warns)


# ------------------------------------------------------------------------------------------ end room
def pick_end_room(words_abs, end: float, *, env: Envelope | None, locked: bool = True, need: float = TAIL_NEED_S,
                  max_ext: float = TAIL_EXT_MAX_S, fps: float = 25.0) -> EndRoom:
    """Room between the last sound and the end of the range: the end sting needs ~0.45 s.  Only silence is added (never over the next word's onset)."""
    W = _norm_words(words_abs)
    end = float(end)
    last = next((w for w in reversed(W) if w["s"] < end - 0.001), None)
    if env is None or len(env.db) < 40 or last is None:
        room = (end - last["e"]) if last else None
        return EndRoom(end, last["e"] if last else None, None, 0.0, bool(room is not None and room >= TAIL_MIN_STING_S), "fallback",
                       ["ruang ekor tidak diukur (tanpa envelope atau kata)"])
    thr = _thr(env)
    warns: list[str] = []
    case0 = "ok"
    new_end = end
    if is_midword(env, end):
        se = _sound_end(env, end, limit=max_ext + 0.4)
        cont = next((w for w in W if w["s"] < end < w["e"]), None)
        we = se if se is not None else (cont["e"] if cont is not None else None)         # energy wins over Whisper's stretched word end
        if we is not None and we + 0.25 - end <= MIDWORD_EXT_MAX_S:
            new_end = we + 0.25
            case0 = "midword_extended"
            warns.append(f"akhir rentang di tengah kata: diperpanjang {new_end - end:.2f} dtk sampai kata selesai")
        else:
            warns.append("akhir rentang di tengah kata dan kata tidak selesai dalam batas perpanjangan")
            return EndRoom(round(end, 3), last["e"], None, 0.0, False, "no_room", warns)
        last_e = we
        if se is None:                                                                 # speech runs on without a pause: only the word is finished, nothing more is added
            warns.append("pembicara langsung lanjut tanpa jeda: ruang ekor hanya 0,25 dtk")
            return EndRoom(round(new_end, 3), round(last_e, 3), None, round(new_end - end, 3), True, case0, warns)
    else:
        last_e = None
        lo = _i(env, max(last["s"] - 0.2, end - 2.0))
        for i in range(min(_i(env, end), len(env.db) - 1), lo - 1, -1):
            if env.db[i] >= thr:
                last_e = _t(env, i + 1)
                break
        if last_e is None:
            last_e = last["e"]
    ons = _onsets(env, last_e + 0.02, end + max_ext + 0.6)
    nxt = ons[0] if ons else None
    room = new_end - last_e
    if room >= need:
        return EndRoom(round(new_end, 3), round(last_e, 3), nxt, round(new_end - end, 3), True, case0, warns)
    cand_end = min(last_e + need, (nxt - 0.10) if nxt is not None else math.inf, end + max_ext)
    if cand_end >= last_e + TAIL_MIN_STING_S and cand_end > new_end:
        return EndRoom(round(cand_end, 3), round(last_e, 3), nxt, round(cand_end - end, 3), True, "extended" if case0 == "ok" else case0, warns)
    why = f"tidak ada ruang end sting: kalimat berikut mulai {nxt - last_e:.2f} dtk setelah kata terakhir" if nxt is not None else \
        f"tidak ada ruang end sting: hanya {room:.2f} dtk setelah suara terakhir"
    warns.append(why)
    return EndRoom(round(new_end, 3), round(last_e, 3), nxt, round(new_end - end, 3), room >= TAIL_MIN_STING_S, "no_room", warns)


# ------------------------------------------------------------------------------------------ I/O wrappers
def _probe(source: Path) -> tuple[float | None, float]:
    """(duration, fps) of the source, best effort."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate:format=duration",
                            "-of", "json", str(source)], capture_output=True, text=True, timeout=60)
        j = json.loads(r.stdout or "{}")
        a, b = (j["streams"][0]["r_frame_rate"].split("/") + ["1"])[:2]
        fps = float(a) / float(b) if float(b) else 25.0
        return float(j["format"]["duration"]), (fps if 10 <= fps <= 120 else 25.0)
    except Exception:  # noqa: BLE001
        return None, 25.0


def _window(source: Path, a: float, dur: float, cache_dir: Path, tag: str, *, device, model, prompt) -> tuple[list[dict], Envelope | None]:
    """Whisper words (source seconds) + envelope of source[a, a+dur]."""
    import numpy as np
    import soundfile as sf
    import pipeline
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jc = cache_dir / f"{tag}-{int(round(a * 100))}-{int(round(dur * 100))}.json"
    raw = pipeline.v2_transcribe_words(source, a, dur, jc, model=model, prompt=prompt, device=device)
    wav = jc.with_suffix(".16k.wav")
    if not wav.is_file():
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.3f}", "-t", f"{dur:.3f}", "-i", str(source),
                        "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True, capture_output=True)
    x, sr = sf.read(str(wav), dtype="float64", always_2d=True)
    env = envelope_from_samples(np.asarray(x).mean(axis=1), sr, a)
    words = [{"s": float(w["start"]) + a, "e": float(w["end"]) + a, "t": str(w["text"])} for w in raw]
    return words, env


def refine_start(source: Path, t: float, *, hint: str | None = None, locked: bool = False, range_start: float | None = None,
                 range_end: float | None = None, vtt_words: list[dict] | None = None, cache_dir: Path, fps: float | None = None,
                 device: str | None = None, model: str = "medium", prompt: str = "", pinned_t: Sequence[float] = (), log=print) -> StartPick:
    """Whisper (7 s around t) + energy envelope -> pick_start.  Never raises."""
    source = Path(source)
    try:
        dur_src, fps_src = _probe(source)
        fps = fps or fps_src
        a = max(0.0, t - WIN_BEFORE_S)
        dur = WIN_BEFORE_S + WIN_AFTER_S
        if dur_src is not None:
            dur = max(1.0, min(dur, dur_src - a))
        words, env = _window(source, a, dur, cache_dir, "startwords", device=device, model=model, prompt=prompt)
        src = "whisper"
        if hint and not any(_fuzzy(w["t"], hint) >= 0.75 and abs(w["s"] - t) <= 1.0 for w in words) and vtt_words:
            vw = [w for w in _norm_words(vtt_words) if abs(w["s"] - t) <= 1.0 and _fuzzy(w["t"], hint) >= 0.75]
            if vw:
                words, src = _norm_words(vtt_words), "vtt"
        pick = pick_start(words, t, env=env, hint=hint, words_src=src, locked=locked, range_start=range_start, range_end=range_end,
                          fps=fps, pinned_t=pinned_t)
        log(f"start_trim: t={t:.2f} -> {pick.start_s:.2f} ({pick.case}, onset {pick.onset_s} via {pick.onset_src}, pad {pick.pad_s:.2f}, kata {pick.first_word!r})")
        for w_ in pick.warnings:
            log(f"start_trim peringatan: {w_}")
        return pick
    except Exception as exc:  # noqa: BLE001 - the trim is an improvement, never a reason to stop a render
        log(f"start_trim gagal ({type(exc).__name__}: {str(exc)[:120]}): awal tidak diubah")
        return StartPick(round(float(t), 3), case="fallback", warnings=[f"start_trim gagal: {type(exc).__name__}"])


def refine_end(source: Path, end: float, *, locked: bool = True, cache_dir: Path, fps: float | None = None, device: str | None = None,
               model: str = "medium", prompt: str = "", log=print) -> EndRoom:
    """Whisper (7 s around end) + envelope -> pick_end_room.  Never raises."""
    source = Path(source)
    try:
        dur_src, fps_src = _probe(source)
        fps = fps or fps_src
        a = max(0.0, end - WIN_BEFORE_S)
        dur = WIN_BEFORE_S + WIN_AFTER_S
        if dur_src is not None:
            dur = max(1.0, min(dur, dur_src - a))
        words, env = _window(source, a, dur, cache_dir, "endwords", device=device, model=model, prompt=prompt)
        er = pick_end_room(words, end, env=env, locked=locked, fps=fps)
        log(f"end_room: end={end:.2f} -> {er.end_s:.2f} ({er.case}, sting_room={er.sting_room}, kata terakhir selesai {er.last_word_end_s})")
        for w_ in er.warnings:
            log(f"end_room peringatan: {w_}")
        return er
    except Exception as exc:  # noqa: BLE001
        log(f"end_room gagal ({type(exc).__name__}: {str(exc)[:120]}): akhir tidak diubah")
        return EndRoom(round(float(end), 3), case="fallback", warnings=[f"end_room gagal: {type(exc).__name__}"])
