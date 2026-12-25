"""comedy_playbook.py - loader and picker for data/comedy_playbook.json (tegas lucu 3).

Pure functions plus one cached file read.  The playbook maps a beat MOOD (ngakak, canggung, kaget, roasting, absurd, sok_serius, gagal, wholesome) to 2-3 ready combos:
SFX role + VFX preset + optional pop text, with a timing relative to the end of the trigger word (`at`) and a hold.  The director labels each beat with a mood from the MEANING of
the sentence and the reaction (laughter, pause, expression); beat_fx.derive_fx then picks a combo here.

    load(path=None)                              -> playbook dict ({} when the file is missing or broken)
    validate(pb, known_sfx=None, known_vfx=None) -> [error]   every sfx / vfx id must be known; every mood needs >= 2 combos
    pick_combo(mood, last_combo_id, seed, pb=None, allow=None) -> combo dict | None
                                                  no_repeat_consecutive: the id of `last_combo_id` is never returned; `allow(combo) -> bool` filters (pack bans, intent rules, timing)
    parse_at(at)                                 -> (anchor, offset_s)    anchors: word_end | pause_start | next_word_start | laugh_start
    resolve_at(at, ...)                          -> time in SOURCE seconds or None when the anchor does not exist for this beat
    density_targets(dur_s, pb=None)              -> {"sfx": {"target","lo","hi"}, "vfx": {...}} whole numbers from the style card (+/- 25 %)
    infer_mood(role, intent, laugh_after)        -> a mood from the beat fields when the model gave none
"""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAYBOOK_PATH = HERE / "data" / "comedy_playbook.json"
MOODS = ("ngakak", "canggung", "kaget", "roasting", "absurd", "sok_serius", "gagal", "wholesome")
# the beat intent a mood stands for (fx_justify's intent rules key on intent): dramatic-fake-serious sounds are suspense sounds, so the intent is `tegang`
MOOD_INTENT = {"ngakak": "bercanda", "canggung": "canggung", "kaget": "kaget", "roasting": "ejekan", "absurd": "bercanda", "sok_serius": "tegang", "gagal": "gagal",
               "wholesome": "haru"}
_AT_RX = re.compile(r"^(word_end|pause_start|next_word_start|laugh_start)([+-]\d+(?:\.\d+)?)?$")
_CACHE: dict = {"key": None, "pb": {}}


def load(path=None) -> dict:
    """The playbook, cached by file mtime.  Never raises: a missing / broken file gives {}."""
    p = Path(path) if path else PLAYBOOK_PATH
    try:
        key = (str(p), p.stat().st_mtime_ns)
    except OSError:
        return {}
    if _CACHE["key"] == key:
        return _CACHE["pb"]
    try:
        pb = json.loads(p.read_text(encoding="utf-8"))
        pb = pb if isinstance(pb, dict) else {}
    except (OSError, ValueError):
        pb = {}
    _CACHE.update(key=key, pb=pb)
    return pb


def moods_of(pb: dict) -> dict[str, list[dict]]:
    return {str(m.get("mood")): [c for c in (m.get("combos") or []) if isinstance(c, dict)] for m in (pb or {}).get("moods") or [] if isinstance(m, dict)}


def parse_at(at) -> tuple[str, float] | None:
    m = _AT_RX.match(str(at or "").strip())
    if not m:
        return None
    return m.group(1), float(m.group(2) or 0.0)


def validate(pb: dict, known_sfx=None, known_vfx=None) -> list[str]:
    """Errors of a playbook (empty = valid).  known_* default to sfx_vibes.ROLE_INFO and vfx.presets.ids()."""
    err: list[str] = []
    if known_sfx is None:
        import sfx_vibes as _V
        known_sfx = set(_V.ROLE_INFO)
    if known_vfx is None:
        from vfx import presets as _P
        known_vfx = set(_P.ids())
    by = moods_of(pb)
    for mood in MOODS:
        if len(by.get(mood, [])) < 2:
            err.append(f"mood {mood}: needs >= 2 combos")
    seen: set = set()
    for c in [c for cs in by.values() for c in cs] + list((pb or {}).get("fixed") or []):
        cid = str(c.get("id"))
        if cid in seen:
            err.append(f"duplicate combo id {cid}")
        seen.add(cid)
        if c.get("sfx") not in known_sfx:
            err.append(f"{cid}: unknown sfx {c.get('sfx')!r}")
        if c.get("vfx") not in known_vfx:
            err.append(f"{cid}: unknown vfx {c.get('vfx')!r}")
        if parse_at(c.get("at")) is None:
            err.append(f"{cid}: bad `at` {c.get('at')!r}")
    return err


def pick_combo(mood: str, last_combo_id=None, seed=None, pb: dict | None = None, allow=None) -> dict | None:
    """One combo of `mood`.  no_repeat_consecutive: `last_combo_id` is excluded (when the rule is on); `allow(combo)` drops combos that cannot be used here.  Deterministic for the
    same seed.  None when nothing is left (the caller then puts no combo on the beat instead of repeating one)."""
    pb = pb if pb is not None else load()
    combos = list(moods_of(pb).get(str(mood), []))
    rule = (pb.get("no_repeat_consecutive") or {}) if isinstance(pb, dict) else {}
    if rule.get("enabled", True) and last_combo_id is not None:
        combos = [c for c in combos if c.get("id") != last_combo_id]
    if allow is not None:
        combos = [c for c in combos if allow(c)]
    if not combos:
        return None
    return combos[random.Random(f"{seed}|{mood}|{last_combo_id}").randrange(len(combos))]


def resolve_at(at, *, word_end: float | None, pause_start: float | None = None, next_word_start: float | None = None, laugh_start: float | None = None) -> float | None:
    """Time in source seconds for an `at` expression.  The anchor values come from the aligned words of the beat; a missing anchor gives None (the combo is not usable here)."""
    p = parse_at(at)
    if p is None:
        return None
    anchor, off = p
    base = {"word_end": word_end, "pause_start": pause_start, "next_word_start": next_word_start, "laugh_start": laugh_start}[anchor]
    if base is None:
        return None
    return round(float(base) + off, 3)


def density_targets(dur_s: float, pb: dict | None = None) -> dict:
    """Whole-number SFX / effect counts for a clip of `dur_s` seconds from the style card rates (+/- tolerance): 40 s -> sfx 2-4 (target 3), vfx 3-5 (target 4).
    lo = floor(rate_lo * d / 10), hi = round(rate_hi * d / 10), target = round(rate * d / 10)."""
    pb = pb if pb is not None else load()
    d = (pb.get("density") or {}) if isinstance(pb, dict) else {}
    out = {}
    for key, dflt in (("sfx", (0.73, 0.55, 0.91)), ("vfx", (1.06, 0.80, 1.33))):
        mid = float(d.get(f"{key}_per_10s", dflt[0]))
        lo_r, hi_r = (d.get(f"{key}_per_10s_range") or [dflt[1], dflt[2]])[:2]
        k = max(0.0, float(dur_s)) / 10.0
        out[key] = {"target": int(math.floor(mid * k + 0.5)), "lo": int(math.floor(float(lo_r) * k + 1e-9)), "hi": int(math.floor(float(hi_r) * k + 0.5))}
    return out


def infer_mood(role: str | None, intent: str | None, laugh_after) -> str | None:
    """A mood from the beat fields when the model gave none (only a fallback: the director labels moods from meaning).  None = no comedic mood (setup, build, emosional ...)."""
    role, intent = str(role or ""), str(intent or "")
    table = {"ejekan": "roasting", "canggung": "canggung", "kaget": "kaget", "gagal": "gagal", "haru": "wholesome", "pamer": "sok_serius", "tegang": "sok_serius", "misteri": "sok_serius"}
    if intent in table:
        return table[intent]
    if role == "canggung":
        return "canggung"
    if role == "kaget":
        return "kaget"
    if role == "fail":
        return "gagal"
    if role == "emosional":
        return "wholesome"
    if role in ("punchline", "final_punchline", "reveal") and (laugh_after or intent == "bercanda"):
        return "ngakak"
    return None
