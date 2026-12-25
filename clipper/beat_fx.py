"""beat_fx.py - derive SFX, VFX and zoom points from ONE beat sheet (DESIGN_P1_hook_beats.md section 5.3).

Contract
--------
Pure functions: no file, network, ffmpeg or database access.  The only optional collaborators are `sfx_vibes.pick_beat_role` (reads the
sound catalogue) and `sfx_vibes.category_of` / `resolve_policy` / `density_cap`; tests inject `pick_role=` so nothing is read from disk.

Input  (`derive_fx`)
    beats       [{"id"?, "t", "end", "role", "intensity" 1-3, "words", "speaker"?, "fx"? auto|sfx_only|vfx_only|none, "key"? word}]
                ALL times are ABSOLUTE SOURCE seconds (same clock as plan["sfx"][].t and the transcript words).
    start_s/end_s  clip range in source seconds.
    words       [{"s", "e", "t"}] transcript words in source seconds (keys "w"/"text"/"word" are accepted for the text).
    tpl         validated template (templates.load_template) or None.  Read: sfx.beat_roles, sfx.beat_map, sfx.min_gap_s, sfx.density,
                sfx.max_per_clip, sfx.riser, sfx.allowed_roles, sfx.blocked_roles, zoom.enabled, vfx (pack block, optional).
    pinned_*    items the user / editor / --sfx-json pinned.  They always win, count for spacing, cooldown and budget, and are returned
                (marked "pinned": true) together with the derived items.
Output
    {"sfx":  [{"t","kind","beat","beat_id","words","auto"} | pinned items],     # same shape pipeline.v2_load_plan already accepts
     "vfx":  [{"t","preset","intensity","beat_role","beat_id","dur","heavy","word"?} | pinned items],
     "zoom_points": [{"t","strength"}],       # additive strengths (0.06 = 6 %), pipeline accepts this form
     "report":   [{"beat_id","sfx","vfx","skipped":[reason, ...]}],            # one row per beat, nothing disappears silently
     "rejected": [{"what":"sfx|vfx","beat_id","role","kind","t","code","why"}]}   # every candidate effect that was turned down, with the reason

KUALITAS WP5: an SFX is only derived when it has a COMPLETE justification (fx_justify.make_justify): beat role + intent (bercanda, kaget, ...),
a trigger quote located in ALIGNED words (not interpolated, not `ragu`), and a reason.  The sound is chosen from the beat INTENT (not from a key word);
the key word only anchors the time (0.05-0.20 s after the END of the trigger word).  At most one SFX per beat, no SFX is ever created from a VFX, and
`density` is only an UPPER bound (nothing fills a quota).  Every candidate that fails is listed in `rejected` with a code and a reason.

Until the P3 VFX engine exists only `zoom_points` is visible in a render (FALLBACK_PRESETS map the heavy presets to a punch-in);
the `vfx` items are stored in the plan and shown in the editor.
"""
from __future__ import annotations

import copy
import math
import re

ROLES = ("hook", "setup", "build", "reveal", "punchline", "final_punchline", "kaget", "canggung", "fail", "emosional", "transisi")

# processing order: scarce heavy slots go to the strongest roles first
ROLE_PRIORITY = {"final_punchline": 0, "kaget": 1, "reveal": 2, "punchline": 3, "canggung": 4, "fail": 5, "hook": 6, "build": 7, "setup": 8,
                 "transisi": 9, "emosional": 10}

DEFAULT_BEAT_ROLES = {"reveal": "surprise", "kaget": "surprise", "canggung": "awkward", "fail": "mental_hit", "punchline": "tease",
                      "hook": "hook_whoosh", "final_punchline": None, "build": None, "setup": None, "emosional": None, "transisi": None}

# per role: sfx_min = minimum beat intensity for a sound, heavy / light = VFX candidates in preference order.
# entry: p = preset id, min = minimum beat intensity, cap = maximum OUTPUT intensity of that effect (None = no cap)
ROLE_RULES = {
    "hook": {"sfx_min": 1, "heavy": [], "light": [{"p": "word_slam", "min": 1, "cap": 1}, {"p": "punch_in", "min": 1, "cap": 1}]},
    "setup": {"sfx_min": None, "heavy": [], "light": [{"p": "slow_push_in", "min": 1, "cap": 1}]},
    "build": {"sfx_min": 3, "heavy": [], "light": [{"p": "spotlight", "min": 1, "cap": 1}]},
    "reveal": {"sfx_min": 2, "heavy": [{"p": "shockwave", "min": 3, "cap": None}], "light": [{"p": "punch_in", "min": 2, "cap": None}]},
    "punchline": {"sfx_min": 2, "heavy": [{"p": "impact_flash", "min": 3, "cap": None}], "light": [{"p": "kinetic_keyword", "min": 1, "cap": None}]},
    "final_punchline": {"sfx_min": None, "heavy": [{"p": "impact_flash", "min": 3, "cap": None}, {"p": "punch_in", "min": 1, "cap": 2}], "light": []},
    "kaget": {"sfx_min": 1, "heavy": [{"p": "rgb_glitch", "min": 1, "cap": None}], "light": []},
    "canggung": {"sfx_min": 1, "heavy": [{"p": "freeze_desat", "min": 1, "cap": None}], "light": []},
    "fail": {"sfx_min": 1, "heavy": [{"p": "camera_shake", "min": 1, "cap": None}], "light": []},
    "emosional": {"sfx_min": None, "heavy": [], "light": []},
    "transisi": {"sfx_min": None, "heavy": [{"p": "whip_zoom", "min": 1, "cap": None, "needs_cut": True}], "light": []},
}

# anchor: key_word (onset of the beat's key word) | beat_start (first word onset) | beat_end ; dur = fixed seconds or "beat" capped by dur_max
# heavy: True | False | "int2" (heavy from output intensity 2 up).  fallback_zoom = additive punch-in strength for output intensity 1 / 2 / 3.
# pack_only presets are only used when the pack lists them in `allowed` (Hype / Cinematic packs).
FALLBACK_PRESETS = {
    "punch_in": {"heavy": "int2", "scale_change": True, "cooldown_s": 4.0, "max_per_clip": 4, "dur": 0.5, "anchor": "beat_start",
                 "fallback_zoom": [0.06, 0.09, 0.12]},
    "impact_flash": {"heavy": True, "scale_change": True, "cooldown_s": 4.0, "max_per_clip": 3, "dur": 0.24, "anchor": "key_word",
                     "fallback_zoom": [0.10, 0.10, 0.12]},
    "camera_shake": {"heavy": True, "scale_change": True, "cooldown_s": 6.0, "max_per_clip": 2, "dur": 0.4, "anchor": "key_word"},
    "freeze_desat": {"heavy": True, "scale_change": False, "cooldown_s": 8.0, "max_per_clip": 2, "dur": 0.6, "anchor": "beat_end", "needs_gap_s": 0.6},
    "rgb_glitch": {"heavy": True, "scale_change": False, "cooldown_s": 6.0, "max_per_clip": 2, "dur": 0.2, "anchor": "key_word"},
    "shockwave": {"heavy": True, "scale_change": True, "cooldown_s": 8.0, "max_per_clip": 1, "dur": 0.35, "anchor": "key_word", "fallback_zoom": [0.12, 0.12, 0.12]},
    "whip_zoom": {"heavy": True, "scale_change": True, "cooldown_s": 6.0, "max_per_clip": 2, "dur": 0.3, "anchor": "beat_start"},
    "spotlight": {"heavy": False, "scale_change": False, "cooldown_s": 6.0, "max_per_clip": 3, "dur": "beat", "dur_max": 4.0, "anchor": "beat_start"},
    "slow_push_in": {"heavy": False, "scale_change": True, "cooldown_s": 8.0, "max_per_clip": 2, "dur": "beat", "dur_max": 6.0, "anchor": "beat_start",
                     "pack_only": True},
    "kinetic_keyword": {"heavy": False, "scale_change": False, "cooldown_s": 3.0, "max_per_clip": 5, "dur": 0.4, "anchor": "key_word"},
    "word_slam": {"heavy": False, "scale_change": True, "cooldown_s": 0.0, "max_per_clip": 1, "dur": 0.6, "anchor": "key_word", "fallback_zoom": [0.06, 0.06, 0.06],
                  "pack_only": True},
    # tegas lucu 3: the playbook's presets (the real ones live in vfx/presets)
    "tilt_punch": {"heavy": True, "scale_change": True, "cooldown_s": 6.0, "max_per_clip": 2, "dur": 1.2, "anchor": "key_word", "fallback_zoom": [0.04, 0.06, 0.08]},
    "jelly_wobble": {"heavy": False, "scale_change": False, "cooldown_s": 6.0, "max_per_clip": 2, "dur": 0.9, "anchor": "key_word"},
    "drama_noir": {"heavy": False, "scale_change": False, "cooldown_s": 8.0, "max_per_clip": 2, "dur": 1.6, "anchor": "beat_start"},
    "text_pop": {"heavy": False, "scale_change": False, "cooldown_s": 3.0, "max_per_clip": 6, "dur": 1.0, "anchor": "key_word"},
    "speed_ramp": {"heavy": False, "scale_change": False, "cooldown_s": 8.0, "max_per_clip": 2, "dur": 1.0, "anchor": "key_word"},
    "light_leak": {"heavy": False, "scale_change": False, "cooldown_s": 8.0, "max_per_clip": 2, "dur": 2.0, "anchor": "beat_start"},
}

# used while the template has no `vfx` block (the Hype / Comic / Cinematic packs are defined by P3)
PACK_DEFAULT = {"intensity": 2, "budget_heavy_per_10s": 1, "no_vfx_first_s": 0.0, "allowed": [], "banned": ["shockwave", "rgb_glitch"]}

# legacy plan kinds -> catalogue role (copy of sfx_library.KIND_ROLE, kept here so this module needs no heavy import)
_KIND_ROLE = {"punch": "punch_hit", "sticker": "sticker_pop", "ding": "ding_pos", "comic": "comic_boing", "zoom": "whoosh", "cut": "whoosh", "riser": "riser"}

SCALE_SPACING_S = 4.0          # calm rhythm: at most one scale change per 4 s
EMO_PAD_S = 2.0                # an `emosional` beat blocks every automatic effect from t-2 to end+2
SFX_GAP_MIN_S = 0.25           # a "silence" that may hold a sound
SFX_GAP_SEARCH_S = 1.0         # ... must start within this long after the key word
SFX_GAP_LEAD_S = 0.1
HEAVY_WINDOW_S = 10.0
# comedic presets are not allowed in a serious clip (only light, neutral ones, and only the hook pattern interrupt among the heavy ones)
SERIOUS_OK_PRESETS = {"punch_in", "spotlight", "slow_push_in"}

# filler words that never carry the effect (Indonesian + English)
_STOP = {"terus", "itu", "ini", "ya", "yaa", "deh", "sih", "kan", "lah", "dong", "nih", "tuh", "yang", "dan", "di", "ke", "dari", "the", "and", "yeay", "yah", "gitu", "aja", "kok"}


# ---- small helpers ------------------------------------------------------------------------------------------------------------------------
def _num(v, default=None):
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _norm(s) -> str:
    return re.sub(r"[^0-9a-zA-ZÀ-ɏ]+", "", str(s or "")).lower()


def _wtext(w: dict) -> str:
    for k in ("t", "w", "text", "word"):
        if w.get(k):
            return str(w[k])
    return ""


def _ts_src_of(w: dict) -> str:
    """Timing source of a word: explicit `ts_src`, else derived from caption_asr's `timing_source` (aligned -> aligned_w2v, whisper -> whisper_dtw), else ""
    (= unknown, which fx_justify treats as NOT measured)."""
    v = str(w.get("ts_src") or "")
    if v:
        return v
    return {"aligned": "aligned_w2v", "whisper": "whisper_dtw", "user": "user_aligned"}.get(str(w.get("timing_source") or ""), "")


def _clean_words(words) -> list[dict]:
    out = []
    for w in words or ():
        if not isinstance(w, dict):
            continue
        s, e = _num(w.get("s")), _num(w.get("e"))
        if s is None or e is None:
            continue
        out.append({"s": s, "e": max(e, s), "t": _wtext(w), "ts_src": _ts_src_of(w), "ragu": w.get("ragu") or []})
    out.sort(key=lambda w: (w["s"], w["e"]))
    return out


def _vibes():
    """sfx_vibes module or None (kept lazy: importing it touches the sound catalogue)."""
    try:
        import sfx_vibes
        return sfx_vibes
    except Exception:  # noqa: BLE001
        return None


def _category_of(role: str, category_fn=None) -> str:
    fn = category_fn
    if fn is None:
        v = _vibes()
        fn = v.category_of if v else None
    if fn is not None:
        try:
            return fn(role)
        except Exception:  # noqa: BLE001
            pass
    return "whoosh" if role in ("whoosh", "swoosh_short", "sticker_pop") else ("ambient" if role in ("riser", "crickets") else "sting")


def _role_of_kind(kind: str) -> str:
    return _KIND_ROLE.get(kind, kind)


def _round(t: float) -> float:
    return round(float(t), 3)


def _pack_of(tpl, pack) -> dict:
    out = copy.deepcopy(PACK_DEFAULT)
    if isinstance(pack, dict):
        src = pack                                       # an explicit pack dict is taken as it is (partial dicts are fine)
    else:
        src = None
        blk = (tpl or {}).get("vfx") if isinstance((tpl or {}).get("vfx"), dict) else None
        if blk is not None:
            # The template block uses sentinels (intensity 0, budget / no_vfx_first_s < 0, empty lists = "the pack's value"):
            # only vfx.packs.resolve knows them.  None (VFX off / block disabled) keeps PACK_DEFAULT.
            try:
                from vfx import packs as _packs
                eff = _packs.resolve(blk)
            except Exception:  # noqa: BLE001 - a broken vfx package must not break the plan
                eff = None
            if eff:
                allowed = list(eff.get("allowed") or [])
                if "slow_push" in allowed and "slow_push_in" not in allowed:      # old id of the preset still used by ROLE_RULES
                    allowed.append("slow_push_in")
                src = {"intensity": eff["intensity"], "budget_heavy_per_10s": _packs.heavy_limits(eff["budget_heavy_per_10s"])[0],
                       "no_vfx_first_s": eff["no_vfx_first_s"], "allowed": allowed, "banned": list(eff.get("banned") or [])}
    for k, v in (src or {}).items():
        if k in ("allowed", "banned") and isinstance(v, (list, tuple)):
            out[k] = [str(x) for x in v]
        elif k in ("intensity",) and _num(v) is not None:
            out[k] = max(1, min(3, int(_num(v))))
        elif k in ("budget_heavy_per_10s",) and _num(v) is not None:
            out[k] = max(0, int(_num(v)))
        elif k == "no_vfx_first_s" and _num(v) is not None:
            out[k] = max(0.0, float(_num(v)))
    return out


def _heavy_of(p: dict, intensity: int) -> bool:
    h = p.get("heavy")
    if h == "int2":
        return intensity >= 2
    return bool(h)


# ---- word / gap queries -------------------------------------------------------------------------------------------------------------------
def key_word(beat: dict, words: list[dict]):
    """The word that carries the effect: the last non-filler word of the beat (explicit `beat["key"]` wins).  None when it cannot be located."""
    t0, t1 = float(beat["t"]) - 0.3, float(beat["end"]) + 0.3
    window = [w for w in words if t0 <= w["s"] <= t1]
    if beat.get("key"):
        want = _norm(beat["key"])
        hit = [w for w in window if _norm(w["t"]) == want]
        if hit:
            return hit[-1]
    toks = {_norm(x) for x in str(beat.get("words") or "").split()} - {""}
    for w in reversed(window):
        n = _norm(w["t"])
        if not n or n in _STOP or len(n) < 3:
            continue
        if toks and n not in toks:
            continue
        return w
    return None


def _first_word_onset(beat: dict, words: list[dict]) -> float:
    for w in words:
        if beat["t"] - 0.05 <= w["s"] <= beat["end"]:
            return w["s"]
    return float(beat["t"])


def silence_slots(words: list[dict], laughs, clip_end: float) -> list[float]:
    """Start times of silences >= SFX_GAP_MIN_S between words (or after the last one) plus the start of every laugh span."""
    out = []
    for a, b in zip(words, words[1:]):
        if b["s"] - a["e"] >= SFX_GAP_MIN_S:
            out.append(a["e"])
    if words and clip_end - words[-1]["e"] >= SFX_GAP_MIN_S:
        out.append(words[-1]["e"])
    for sp in laughs or ():
        try:
            out.append(float(sp[0]))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    return sorted(out)


def has_silence(words: list[dict], t: float, dur: float) -> bool:
    """True when no transcript word overlaps [t, t + dur].  Without words nothing can be checked, so the answer is True."""
    return not any(w["s"] < t + dur and w["e"] > t for w in words)


def _gap_after(words: list[dict], t: float, clip_end: float) -> float:
    """Length of the silence that starts at t (to the next word start or the clip end)."""
    nxt = [w["s"] for w in words if w["s"] >= t - 1e-6]
    return (min(nxt) if nxt else clip_end) - t


# ---- the main function --------------------------------------------------------------------------------------------------------------------
def derive_fx(beats, *, start_s: float, end_s: float, words=(), tpl: dict | None = None, pack: dict | None = None,
              pinned_sfx=(), pinned_vfx=(), pinned_zoom=(), teaser: bool = False, serious: bool = False, laughs=(),
              shot_cuts=(), presets: dict | None = None, seed=None, allow_meme: bool = False, face_avoid: bool = False,
              pick_role=None, category_of=None, cuts_out=(), extra_blocks=None, playbook: dict | None = None, role_ok=None) -> dict:
    """Beat sheet -> {"sfx", "vfx", "zoom_points", "report", "rejected"}.  Deterministic for the same inputs and `seed`.  Never raises on bad beats.

    teaser      the clip opens with the teaser flash: the hook pattern-interrupt SOUND is skipped (the swipe is the interrupt).
    serious     serious topic: no automatic sounds, VFX only for the hook and neutral presets (SERIOUS_OK_PRESETS).
    laughs      [(s, e)] laugh spans in source seconds (a sound may start where a laugh starts).
    shot_cuts   source seconds of shot changes (whip_zoom needs one within 0.3 s of the beat start).
    presets     preset table (P3 `vfx/presets/*.json` loaded as {id: meta}); None = FALLBACK_PRESETS.
    pick_role   callable(beat_key, beat_map, allow_meme, allow_attrib, seed=, exclude=) -> role | None; None = sfx_vibes.pick_beat_role.
    cuts_out    [(a, b)] source intervals the jump-cut plan removes (an SFX within 0.15 s of one is rejected `di_potongan`).
    extra_blocks  {(category, intent)} learned from user feedback (feedback_store.learned_blocks()); None = read it lazily, () = none.
    playbook    tegas lucu 3: data/comedy_playbook.json (comedy_playbook.load()).  When given and a beat carries `mood`, the strongest mood beats (style-card density, +/- 25 %) get a
                combo (SFX + VFX + pop text, timing relative to the trigger word) instead of the role rules; the hook slam and the final impact keep their own rules; weak beats get no effect
                (or only a light one: pop text) and nothing is forced.  The same combo never twice in a row.  The result carries `combos` {beat_id: {...}}.
    role_ok     callable(sfx_role) -> bool: is there a usable recording (default: sfx_vibes.available_roles).
    Beat fields read for SFX (KUALITAS K3): `intent`, `laugh_after`, `trigger_quote`, `sfx_reason`; words should carry `ts_src` / `ragu` (caption_asr).
    """
    start_s, end_s = float(start_s), float(end_s)
    dur_clip = max(0.0, end_s - start_s)
    tpl = tpl if isinstance(tpl, dict) else {}
    sfx_tpl = tpl.get("sfx") if isinstance(tpl.get("sfx"), dict) else {}
    pk = _pack_of(tpl, pack)
    pre = presets if isinstance(presets, dict) and presets else FALLBACK_PRESETS
    wl = _clean_words(words)

    v = _vibes()
    policy = v.resolve_policy(sfx_tpl) if v else {"min_gap_s": {"sting": 2.5, "whoosh": 0.8, "ambient": 4.0, "meme": 2.0}, "density": "normal",
                                                    "beat_map": {}}
    min_gap = policy["min_gap_s"]
    if v:
        cap_auto = v.density_cap(policy["density"], dur_clip)
    else:
        cap_auto = max(1, int(math.ceil(dur_clip / {"low": 12.0, "normal": 8.0, "high": 5.5}.get(policy["density"], 8.0))))
    max_per_clip = int(_num(sfx_tpl.get("max_per_clip"), 0) or 0)
    if max_per_clip > 0:
        cap_auto = min(cap_auto, max_per_clip)
    broles = dict(DEFAULT_BEAT_ROLES)
    if isinstance(sfx_tpl.get("beat_roles"), dict):
        for k, val in sfx_tpl["beat_roles"].items():
            if k in ROLES and (val is None or isinstance(val, str)):
                broles[k] = val
    if extra_blocks is None:
        extra_blocks = _learned_blocks()
    allowed_roles = set(sfx_tpl.get("allowed_roles") or [])
    blocked_roles = set(sfx_tpl.get("blocked_roles") or [])
    zoom_on = not isinstance(tpl.get("zoom"), dict) or bool(tpl["zoom"].get("enabled", True))
    picker = pick_role
    if picker is None and v is not None:
        picker = v.pick_beat_role

    rejected: list[dict] = []
    report: list[dict] = []

    # --- pinned items: kept as they are, they occupy slots ------------------------------------------------------------------------------
    placed_sfx: list[dict] = []     # {"t","role","cat","auto"}
    out_sfx: list[dict] = []
    for it in pinned_sfx or ():
        t = _num(it.get("t")) if isinstance(it, dict) else None
        if t is None:
            continue
        kind = str(it.get("kind") or "")
        item = {**it, "t": _round(t), "pinned": True}
        out_sfx.append(item)
        role = _role_of_kind(kind)
        placed_sfx.append({"t": t, "role": role, "cat": _category_of(role, category_of), "auto": False})
    placed_vfx: list[dict] = []     # {"t","preset","heavy","scale"}
    out_vfx: list[dict] = []
    scale_marks: list[float] = []
    out_zoom: list[dict] = []
    for it in pinned_vfx or ():
        t = _num(it.get("t")) if isinstance(it, dict) else None
        if t is None:
            continue
        pid = str(it.get("preset") or "")
        meta = pre.get(pid, {})
        inten = int(_num(it.get("intensity"), 1) or 1)
        heavy = bool(it.get("heavy")) if "heavy" in it else _heavy_of(meta, inten)
        out_vfx.append({**it, "t": _round(t), "pinned": True})
        placed_vfx.append({"t": t, "preset": pid, "heavy": heavy, "scale": bool(meta.get("scale_change"))})
        if meta.get("scale_change"):
            scale_marks.append(t)
    for z in pinned_zoom or ():
        t = _num(z.get("t")) if isinstance(z, dict) else None
        if t is None:
            continue
        out_zoom.append({**z, "t": _round(t)})
        scale_marks.append(t)

    # --- clean the beat sheet -----------------------------------------------------------------------------------------------------------
    clean: list[dict] = []
    for i, b in enumerate(beats or ()):
        if not isinstance(b, dict):
            continue
        t, e = _num(b.get("t")), _num(b.get("end"))
        role = str(b.get("role") or "")
        bid = str(b.get("id") or f"b{i + 1}")
        if t is None or role not in ROLES:
            report.append({"beat_id": bid, "sfx": None, "vfx": None, "skipped": [f"beat dilewati: peran/waktu tidak valid ({role or '?'})"]})
            continue
        if e is None or e < t:
            e = t
        if t > end_s or e < start_s:
            report.append({"beat_id": bid, "sfx": None, "vfx": None, "skipped": ["beat di luar rentang klip"]})
            continue
        clean.append({**b, "id": bid, "t": t, "end": e, "role": role, "intensity": max(1, min(3, int(_num(b.get("intensity"), 1) or 1))),
                      "fx": b.get("fx") if b.get("fx") in ("auto", "sfx_only", "vfx_only", "none") else "auto"})

    blocked = [(b["t"] - EMO_PAD_S, b["end"] + EMO_PAD_S, b["id"]) for b in clean if b["role"] == "emosional"]

    def in_block(t: float):
        return next((x for x in blocked if x[0] <= t <= x[1]), None)

    def reject(rep_skipped: list, what: str, b: dict, kind: str, t, code: str, why: str):
        rejected.append({"what": what, "beat_id": b["id"], "role": b["role"], "kind": kind, "t": None if t is None else _round(t), "code": code, "why": why})
        rep_skipped.append(f"{kind}: {why}")

    auto_sfx_count = 0
    used_roles: set[str] = set()
    rows: dict[str, dict] = {}
    combos_out: dict[str, dict] = {}
    combo_plan: dict[str, dict] = {}
    pb_on = bool(playbook) and any(b.get("mood") for b in clean)
    if pb_on:
        combo_plan = _plan_combos(clean, playbook, wl, laughs, start_s, end_s, pk, pre, serious, in_block, extra_blocks, seed, role_ok, allow_meme)

    for b in sorted(clean, key=lambda x: (ROLE_PRIORITY[x["role"]], -x["intensity"], -x["t"])):
        rule = ROLE_RULES[b["role"]]
        row = {"beat_id": b["id"], "sfx": None, "vfx": None, "skipped": []}
        rows[b["id"]] = row
        sk = row["skipped"]
        if b["role"] == "emosional":
            sk.append(f"emosional: semua efek diblok {blocked_str(b)}")
            continue
        if b["fx"] == "none":
            sk.append("beat ditandai tanpa efek (fx=none)")
            continue
        blk = in_block(b["t"])
        if blk:
            sk.append(f"blok emosional (mulai {_fmt(b['t'])} < {_fmt(blk[1])})")
            rejected.append({"what": "beat", "beat_id": b["id"], "role": b["role"], "kind": "*", "t": _round(b["t"]), "code": "blok_emosional",
                             "why": f"blok emosional {blk[2]}"})
            continue
        if pb_on and b["role"] not in ("hook", "final_punchline"):
            cp = combo_plan.get(b["id"])
            if cp is None:
                sk.append("playbook: beat tanpa kombinasi (bukan beat kuat, jatah kepadatan penuh, atau tidak ada kombinasi yang cocok)")
                continue
            _place_combo(b, cp, wl, laughs, start_s, end_s, pre, pk, serious, face_avoid, tuple(shot_cuts or ()), placed_sfx, placed_vfx, scale_marks, out_sfx, out_vfx, out_zoom,
                         zoom_on, in_block, reject, sk, row, clean, cuts_out, extra_blocks, min_gap, used_roles, combos_out, category_of)
            continue
        if pb_on:                                          # hook / final punchline: the fixed playbook entries (the pipeline pins word slam + impact), recorded for the review
            fx_id = "hook_slam" if b["role"] == "hook" else "final_impact"
            combos_out[b["id"]] = {"combo_id": fx_id, "mood": b.get("mood"), "fixed": True}
        do_sfx = b["fx"] in ("auto", "sfx_only") and not (pb_on and b["role"] == "hook")       # style card: the opening has no sound of its own
        do_vfx = b["fx"] in ("auto", "vfx_only")
        key = None
        kword = None
        if rule["heavy"] or rule["light"] or rule["sfx_min"]:
            kword = key_word(b, wl)

        # ---------------------------------------------------------------- SFX
        if do_sfx:
            key = broles.get(b["role"])                 # only "does this role make a sound at all" (None = no); the SOUND comes from the intent
            if b["role"] == "final_punchline":
                sk.append("sfx: punchline akhir diisi end_sting template (butuh justifikasi + juri di pipeline)")
            elif key is None or rule["sfx_min"] is None:
                sk.append(f"sfx: {b['role']} tanpa suara (aturan peran)")
            elif b["intensity"] < rule["sfx_min"]:
                sk.append(f"sfx: {b['role']} butuh intensitas >= {rule['sfx_min']}")
            elif serious:
                reject(sk, "sfx", b, key, None, "serious", "topik serius: tanpa suara otomatis")
            elif auto_sfx_count >= cap_auto:
                reject(sk, "sfx", b, key, None, "kuota", f"batas atas suara tercapai ({cap_auto})")
            else:
                _place_sfx(b, wl, laughs, start_s, end_s, picker, policy, min_gap, placed_sfx, used_roles, allowed_roles, blocked_roles, allow_meme, seed,
                           category_of, in_block, reject, sk, out_sfx, row, clean, cuts_out, extra_blocks)
                if row["sfx"]:
                    auto_sfx_count += 1
        # ---------------------------------------------------------------- VFX
        if do_vfx:
            hook_forced = None
            if pb_on and b["role"] == "hook":                    # playbook `fixed` hook_slam: the word slam sits on the first word, at the clip start (0 s)
                hf = next((f for f in (playbook.get("fixed") or []) if f.get("beat") == "hook"), None) or {}
                if hf.get("vfx"):
                    hook_forced = {"preset": str(hf["vfx"]), "t": max(start_s, _first_word_onset(b, wl) if wl else b["t"]), "dur": float(hf.get("hold_s") or 1.0), "intensity": 1,
                                   "extra": {"combo_id": hf.get("id"), "mood": b.get("mood")}}
            n_v = len(out_vfx)
            _place_vfx(b, rule, kword, wl, pre, pk, start_s, end_s, serious, face_avoid, tuple(shot_cuts or ()), placed_vfx, scale_marks, out_vfx, out_zoom,
                       zoom_on, in_block, reject, sk, row, forced=hook_forced)
            if hook_forced and len(out_vfx) == n_v:             # the pack has no word slam: the old hook rule (punch-in) takes over
                _place_vfx(b, rule, kword, wl, pre, pk, start_s, end_s, serious, face_avoid, tuple(shot_cuts or ()), placed_vfx, scale_marks, out_vfx, out_zoom,
                           zoom_on, in_block, reject, sk, row)

    # one row per beat, in time order
    for b in sorted(clean, key=lambda x: x["t"]):
        report.append(rows[b["id"]])
    out_sfx.sort(key=lambda x: x["t"])
    out_vfx.sort(key=lambda x: x["t"])
    out_zoom.sort(key=lambda x: x["t"])
    return {"sfx": out_sfx, "vfx": out_vfx, "zoom_points": out_zoom, "report": report, "rejected": rejected, "combos": combos_out}


def blocked_str(b: dict) -> str:
    return f"{_fmt(b['t'] - EMO_PAD_S)}-{_fmt(b['end'] + EMO_PAD_S)}"


def _fmt(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


# ---- SFX placement ------------------------------------------------------------------------------------------------------------------------
OFFSET_TRY_S = (0.10, 0.05, 0.15, 0.20)      # seconds after the END of the trigger word, in order of preference (fx_justify allows 0.05 - 0.20)
BODY_S = 0.08                                # the first 80 ms of the sound must not touch the inside of a word


def _learned_blocks() -> set:
    """feedback_store.learned_blocks(): the (category, intent) rules the user taught; empty on any problem."""
    try:
        import feedback_store as FS
        return set(FS.learned_blocks())
    except Exception:  # noqa: BLE001
        return set()


def _jwords(wl: list[dict]) -> list[dict]:
    """cleaned words -> the shape fx_justify expects."""
    return [{"w": w["t"], "s": w["s"], "e": w["e"], "ts_src": w.get("ts_src", ""), "ragu": w.get("ragu") or []} for w in wl]


def _slot_after(words: list[dict], t_end: float) -> tuple:
    """First offset of OFFSET_TRY_S whose [t, t + BODY_S] touches no word interior -> (t, ""), else (None, why)."""
    for off in OFFSET_TRY_S:
        t = t_end + off
        if not any(w["s"] + 1e-3 < t + BODY_S and t < w["e"] - 1e-3 and w["e"] > t_end + 1e-3 for w in words):
            return t, ""
    nxt = min((w["s"] for w in words if w["s"] >= t_end - 1e-3 and w["e"] > t_end + 1e-3), default=None)
    gap = "" if nxt is None else f" (celah ke kata berikut {max(0.0, nxt - t_end):.2f} dtk)"
    return None, "tidak ada slot 0,05-0,20 dtk setelah akhir kata pemicu tanpa menyentuh kata" + gap


def _intent_keys(intent: str) -> list:
    v = _vibes()
    return list(v.INTENT_BEAT_KEYS.get(intent, [])) if v else []


def _intent_ok(role, intent, laugh_after, extra_blocks):
    v = _vibes()
    return v.intent_ok(role, intent, laugh_after, extra_blocks) if v else (True, "")


def _fx_category(role: str) -> str:
    v = _vibes()
    return v.fx_category(role) if v else "other"


def _role_desc(role: str) -> str:
    v = _vibes()
    try:
        return str(v.ROLE_INFO[role]["meaning"]) if v else ""
    except Exception:  # noqa: BLE001
        return ""


def _min_gap_fx(min_gap: dict) -> dict:
    """beat_fx spacing (sting / whoosh / ambient / meme) -> fx_justify's keys (comedy_sting / whoosh / suspense)."""
    return {"comedy_sting": float(min(min_gap.get("sting", 2.5), min_gap.get("meme", 2.0))), "whoosh": float(min_gap.get("whoosh", 0.8)),
            "suspense": float(min_gap.get("ambient", 4.0))}


def _place_sfx(b, wl, laughs, start_s, end_s, picker, policy, min_gap, placed, used_roles, allowed_roles, blocked_roles,
               allow_meme, seed, category_of, in_block, reject, sk, out_sfx, row, clean_beats, cuts_out, extra_blocks):
    """One justified SFX for beat `b`, or a `rejected` entry.  Order: justification fields -> trigger located in aligned words -> role from the INTENT ->
    time after the trigger -> fx_justify.validate_sfx (ragu / ts_src, di_potongan, intent, one per beat, spacing) -> own spacing."""
    import fx_justify as FJ
    intent = str(b.get("intent") or "").strip().lower()
    reason = str(b.get("sfx_reason") or "").strip()
    quote = str(b.get("trigger_quote") or "").strip()
    if not reason:
        reject(sk, "sfx", b, intent or "?", None, "tanpa_justifikasi", "beat tanpa sfx_reason: tidak ada bunyi")
        return
    if not quote:
        reject(sk, "sfx", b, intent or "?", None, "tanpa_justifikasi", "beat tanpa trigger_quote: kata pemicu tidak diketahui")
        return
    if not intent:
        reject(sk, "sfx", b, "?", None, "tanpa_justifikasi", "beat tanpa intent: jenis bunyi tidak bisa ditentukan dari maksud kalimat")
        return
    keys = _intent_keys(intent)
    if not keys:
        reject(sk, "sfx", b, intent, None, "intent_tanpa_bunyi", f"intent '{intent}' tidak mendapat bunyi otomatis")
        return
    trig = FJ.locate_trigger(quote, _jwords(wl), b["t"], b["end"], near=b["t"])
    if not trig:
        reject(sk, "sfx", b, intent, None, "pemicu_tidak_ditemukan", f"'{quote}' tidak ada di kata ter-align dalam beat")
        return
    t_end = max(float(w["e"]) for w in trig)
    laugh_after = b.get("laugh_after")
    if laugh_after is None:
        laugh_after = any(t_end - 0.1 <= float(sp[0]) <= t_end + 1.5 for sp in (laughs or ()) if sp)
    laugh_after = bool(laugh_after)
    # role from the intent: first key whose role the picker finds AND that is compatible with the intent
    role, beat_name, no_rec = None, None, False
    for key in keys:
        r = None
        if picker is not None:
            try:
                r = picker(key, policy.get("beat_map"), allow_meme, False, seed=(seed, round(b["t"], 2), key), exclude=tuple(used_roles))
            except Exception:  # noqa: BLE001
                r = None
        if not r:
            no_rec = True
            continue
        ok, why = _intent_ok(r, intent, laugh_after, extra_blocks)
        if not ok:
            reject(sk, "sfx", b, r, None, "intent_tidak_cocok", why)
            no_rec = False
            continue
        role, beat_name = r, key
        break
    if role is None:
        if no_rec:
            reject(sk, "sfx", b, intent, None, "no_recording", "tidak ada rekaman berlisensi")
        return
    if role in blocked_roles or (allowed_roles and role not in allowed_roles):
        reject(sk, "sfx", b, role, None, "role_not_allowed", f"template tidak mengizinkan suara {role}")
        return
    cat = _category_of(role, category_of)
    t, why = _slot_after(wl, t_end)
    if t is None:
        reject(sk, "sfx", b, role, t_end, "waktu_salah", why)
        return
    if t < start_s - 1e-6 or t > end_s - 0.05:
        reject(sk, "sfx", b, role, t, "luar_rentang", "di luar rentang klip")
        return
    if in_block(t):
        reject(sk, "sfx", b, role, t, "blok_emosional", "jatuh di blok emosional")
        return
    for p in placed:                                       # spacing against everything placed (pinned included), beat_fx categories
        gap = _gap_between(cat, p["cat"], min_gap)
        if abs(t - p["t"]) < gap:
            reject(sk, "sfx", b, role, t, "jarak", f"jarak < {gap:g} dtk ke {p['role']} di {_fmt(p['t'])}")
            return
    just = FJ.make_justify(b, trig, reason=reason, intent=intent, sound_desc=_role_desc(role), offset_s=t - t_end, laugh_after=laugh_after)
    cand = {"id": f"s_{b['id']}", "t": _round(t), "kind": role, "src": "director", "beat_id": b["id"], "category": _fx_category(role), "justify": just}
    # final rule check by the same validator the pipeline / QA use; every sound placed so far is a neighbour (as a user item: not judged again)
    nb = [{"id": f"n{i}", "t": p["t"], "kind": p["role"], "src": "user", "category": _fx_category(p["role"])} for i, p in enumerate(placed)]
    beats_v = [{k: bb.get(k) for k in ("id", "t", "end", "role", "intensity", "intent", "laugh_after")} for bb in clean_beats]
    keep, dropped = FJ.validate_sfx([cand] + nb, _jwords(wl), beats_v, cuts_out=list(cuts_out or ()), extra_blocks=extra_blocks, min_gap_s=_min_gap_fx(min_gap))
    bad = next((d for d in dropped if d.get("id") == cand["id"]), None)
    if bad is not None:
        reject(sk, "sfx", b, role, t, bad.get("reject", "tanpa_justifikasi"), bad.get("reject_detail", ""))
        return
    kept = next((k for k in keep if k.get("id") == cand["id"]), cand)
    placed.append({"t": t, "role": role, "cat": cat, "auto": True})
    used_roles.add(role)
    out_sfx.append({"id": cand["id"], "t": _round(kept["t"]), "kind": role, "beat": beat_name, "beat_id": b["id"], "words": str(b.get("words") or "")[:60], "auto": True,
                    "src": "director", "category": cand["category"], "justify": kept["justify"], "status": "keep", **({"warn": list(kept["warn"])} if kept.get("warn") else {})})
    row["sfx"] = role


def _gap_between(cat_a: str, cat_b: str, min_gap: dict) -> float:
    """Anchor-to-anchor spacing.  Same category: its own number.  Two comedy categories (sting / meme): the smaller of both.  Others: 0."""
    if cat_a == cat_b:
        return float(min_gap.get(cat_a, 0.0))
    if {cat_a, cat_b} == {"sting", "meme"}:
        return float(min(min_gap.get("sting", 0.0), min_gap.get("meme", 0.0)))
    return 0.0


# ---- VFX placement ------------------------------------------------------------------------------------------------------------------------
def _heavy_budget_ok(times: list[float], t: float, budget: int) -> bool:
    """No 10 s window may hold more than `budget` heavy effects once `t` joins them."""
    ts = sorted(times + [t])
    for i in range(len(ts)):
        n = sum(1 for x in ts[i:] if x - ts[i] < HEAVY_WINDOW_S)
        if n > budget:
            return False
    return True


def _place_vfx(b, rule, kword, wl, pre, pk, start_s, end_s, serious, face_avoid, shot_cuts, placed, scale_marks, out_vfx, out_zoom, zoom_on,
               in_block, reject, sk, row, forced=None):
    """`forced` (comedy playbook): {"preset", "t", "dur", "intensity", "extra": {...merged into the item}} = exactly this effect at this time (every pack / rhythm rule still applies)."""
    if forced:
        rule = {"heavy": [], "light": []}
        cands = [({"p": forced["preset"], "min": 1, "cap": int(forced.get("intensity") or 3)}, False)]
    else:
        cands = [(c, True) for c in rule["heavy"]] + [(c, False) for c in rule["light"]]
    if not cands:
        if not rule["heavy"] and not rule["light"]:
            sk.append(f"vfx: {b['role']} tanpa efek (aturan peran)")
        return
    chosen_heavy = False
    chosen_any = False
    n0 = len(sk)
    unmet: list[str] = []
    for c, from_heavy in cands:
        if chosen_any and not chosen_heavy:
            break                                           # a light effect was taken: no second one
        pid = c["p"]
        meta = pre.get(pid) or (pre.get("slow_push_in") if pid == "slow_push" else None)
        if meta is None:
            if forced:
                reject(sk, "vfx", b, pid, forced.get("t"), "preset_unknown", f"preset {pid} tidak dikenal")
            continue
        if b["intensity"] < c["min"]:
            unmet.append(f"{pid} butuh intensitas >= {c['min']}")
            continue
        out_int = min(b["intensity"], pk["intensity"], c["cap"] or 3)
        heavy = _heavy_of(meta, out_int)
        if chosen_heavy and (heavy or meta.get("scale_change")):
            continue                                        # a light effect may join a heavy one only if it changes no scale
        if pid in pk["banned"]:
            reject(sk, "vfx", b, pid, None, "pack_banned", f"paket melarang {pid}")
            continue
        if (pk["allowed"] and pid not in pk["allowed"]) or (meta.get("pack_only") and pid not in pk["allowed"]):
            if meta.get("pack_only"):
                continue                                    # silent: only a pack that lists it uses it
            reject(sk, "vfx", b, pid, None, "pack_not_allowed", f"paket tidak mengizinkan {pid}")
            continue
        if serious and not (pid in SERIOUS_OK_PRESETS and (b["role"] == "hook" or not heavy)):
            reject(sk, "vfx", b, pid, None, "serious", "topik serius: efek ini tidak dipakai")
            continue
        if c.get("needs_cut") and not any(abs(x - b["t"]) <= 0.3 for x in shot_cuts):
            reject(sk, "vfx", b, pid, b["t"], "no_cut", "whip_zoom butuh potongan shot dalam 0,3 dtk")
            continue
        # time
        anchor = meta.get("anchor", "beat_start")
        word = None
        if anchor == "key_word":
            if kword:
                t, word = kword["s"], kword["t"]
            else:
                t = max(b["t"], b["end"] - 0.4)
        elif anchor == "beat_end":
            t = b["end"]
        else:
            t = _first_word_onset(b, wl) if wl else b["t"]
        t = max(t, start_s) if b["role"] == "hook" else t
        dur = meta.get("dur", 0.4)
        if dur == "beat":
            dur = max(0.3, min(float(meta.get("dur_max", 4.0)), b["end"] - t))
        dur = float(dur)
        if forced:
            t, dur = float(forced["t"]), float(forced["dur"])
            word = forced.get("word") or word
        # rules
        if t > end_s - 0.05 or t < start_s - 1e-6:
            reject(sk, "vfx", b, pid, t, "luar_rentang", "di luar rentang klip")
            continue
        if in_block(t):
            reject(sk, "vfx", b, pid, t, "blok_emosional", "jatuh di blok emosional")
            continue
        if b["role"] != "hook" and t < start_s + pk["no_vfx_first_s"]:
            reject(sk, "vfx", b, pid, t, "no_vfx_first", f"tanpa efek di {pk['no_vfx_first_s']:g} dtk pertama".replace(".", ",", 1))
            continue
        same = [p for p in placed if p["preset"] == pid]
        cd = float(meta.get("cooldown_s", 0.0))
        near = next((p for p in same if abs(p["t"] - t) < cd), None)
        if near:
            reject(sk, "vfx", b, pid, t, "cooldown", f"cooldown {cd:g} dtk (ada {pid} di {_fmt(near['t'])})")
            continue
        mx = int(meta.get("max_per_clip", 99))
        if len(same) >= mx:
            reject(sk, "vfx", b, pid, t, "max_per_clip", f"{pid} sudah {mx}x di klip ini")
            continue
        if heavy and not _heavy_budget_ok([p["t"] for p in placed if p["heavy"]], t, int(pk["budget_heavy_per_10s"])):
            reject(sk, "vfx", b, pid, t, "heavy_budget", f"maks {pk['budget_heavy_per_10s']} efek berat per 10 dtk")
            continue
        if meta.get("scale_change") and any(abs(m - t) < SCALE_SPACING_S for m in scale_marks):
            reject(sk, "vfx", b, pid, t, "scale_4s", "ritme tenang: maks 1 perubahan skala per 4 dtk")
            continue
        ng = float(meta.get("needs_gap_s", 0.0) or 0.0)
        if ng and not has_silence(wl, t, ng):
            gap = _gap_after(wl, t, end_s)
            reject(sk, "vfx", b, pid, t, "needs_gap", f"butuh celah >= {_fmt(ng)} dtk, celah {_fmt(max(0.0, gap))} dtk")
            continue
        if meta.get("covers_face") and face_avoid:
            reject(sk, "vfx", b, pid, t, "covers_face", "efek menutupi wajah")
            continue
        # accept
        item = {"t": _round(t), "preset": pid, "intensity": out_int, "beat_role": b["role"], "beat_id": b["id"], "dur": round(dur, 2), "heavy": heavy}
        if word and (anchor == "key_word" or forced):
            item["word"] = re.sub(r"[^\w\-]+", "", str(word)).lower()
        if forced and forced.get("extra"):
            item.update({k_: copy.deepcopy(v_) for k_, v_ in forced["extra"].items() if v_ is not None})
        out_vfx.append(item)
        placed.append({"t": t, "preset": pid, "heavy": heavy, "scale": bool(meta.get("scale_change"))})
        if meta.get("scale_change"):
            scale_marks.append(t)
            fz = meta.get("fallback_zoom")
            if zoom_on and isinstance(fz, (list, tuple)) and fz:
                out_zoom.append({"t": _round(t), "strength": float(fz[min(out_int, len(fz)) - 1])})
        if row["vfx"] is None:
            row["vfx"] = pid
        else:
            row.setdefault("vfx_also", []).append(pid)
        chosen_any = True
        chosen_heavy = chosen_heavy or heavy
    if not chosen_any and len(sk) == n0:
        sk.append("vfx: " + ("; ".join(unmet) if unmet else f"{b['role']}: tanpa efek (aturan peran atau paket)"))


# ---- comedy playbook (tegas lucu 3) -------------------------------------------------------------------------------------------------------
_COMBO_ROLE_BONUS = {"punchline": 1, "reveal": 1, "kaget": 1, "fail": 1, "canggung": 1}
_MOOD_POP_FALLBACK = {"ngakak": "WKWK", "canggung": "...", "kaget": "HAH?", "roasting": "WADUH", "absurd": "LAH?", "sok_serius": "TUNGGU", "gagal": "YAH...", "wholesome": "AWW"}


def _combo_intent(mood: str) -> str:
    import comedy_playbook as CP
    return CP.MOOD_INTENT.get(mood, "bercanda")


def _beat_anchors(b: dict, wl: list[dict], laughs, end_s: float) -> dict:
    """Source-second anchors of a beat for the playbook `at` grammar, from the ALIGNED words: word_end (the trigger / key word), pause_start (the last word of the beat when a pause
    >= 0.5 s follows), next_word_start (the word after the beat, when >= 0.3 s away), laugh_start (a laugh within 1.5 s after the beat)."""
    key = key_word(b, wl)
    last = None
    for w in wl:
        if w["s"] >= b["t"] - 0.05 and w["e"] <= b["end"] + 0.3:
            last = w
    word_end = None
    if key is not None:
        word_end = key["e"]
    elif last is not None:
        word_end = last["e"]
    out = {"word_end": word_end, "pause_start": None, "next_word_start": None, "laugh_start": None, "key": key, "last": last}
    if last is not None:
        nxt = next((w for w in wl if w["s"] >= last["e"] - 1e-6 and w is not last), None)
        gap = (nxt["s"] - last["e"]) if nxt is not None else max(0.0, end_s - last["e"])
        if gap >= 0.5:
            out["pause_start"] = last["e"]
        if nxt is not None and gap >= 0.3:
            out["next_word_start"] = nxt["s"]
        for sp in laughs or ():
            try:
                ls = float(sp[0])
            except (TypeError, ValueError, IndexError):
                continue
            if last["e"] - 0.2 <= ls <= last["e"] + 1.5:
                out["laugh_start"] = ls
                break
    return out


def _combo_times(c: dict, anc: dict, wl: list[dict]) -> tuple[float | None, float | None]:
    """(sfx_t, vfx_t) in source seconds for a combo.  The sound never starts before 0.05 s after the word it follows."""
    import comedy_playbook as CP
    t = CP.resolve_at(c.get("at"), word_end=anc["word_end"], pause_start=anc["pause_start"], next_word_start=anc["next_word_start"], laugh_start=anc["laugh_start"])
    if t is None:
        return None, None
    prev = [w for w in wl if w["e"] <= t - 0.05 + 1e-6 and w["e"] >= (anc["word_end"] or 0.0) - 0.4]
    t_sfx = t
    if prev:
        t_sfx = max(t, max(w["e"] for w in prev) + 0.05) if CP.parse_at(c.get("at"))[0] == "word_end" else t
    elif anc["word_end"] is not None:
        t_sfx = max(t, anc["word_end"] + 0.05)
    return round(t_sfx, 3), round(t, 3)


def _plan_combos(clean, pb, wl, laughs, start_s, end_s, pk, pre, serious, in_block, extra_blocks, seed, role_ok, allow_meme) -> dict:
    """Which beats get a combo, and which one.  Density from the style card: SFX ~0.73 / 10 s and effects ~1.06 / 10 s (+/- 25 %), the hook slam and the final impact count as
    2 effects.  The STRONGEST mood beats (intensity >= 2) get a combo (SFX + VFX); the room that is left under the effect target is used for pop texts; when the clip still
    holds fewer effects than the lower bound, light effects (pop text only) go on the next moody beats.  Never forced: no strong beat = no combo.
    {beat_id: {"combo": dict | None, "sfx": bool, "vfx": bool, "pop": bool, "light": bool, "mood": str, "anchors": dict}}."""
    import comedy_playbook as CP
    dur = max(0.0, end_s - start_s)
    dens = CP.density_targets(dur, pb)
    if role_ok is None:
        v = _vibes()
        avail = v.available_roles(bool(allow_meme), False) if v else None
        role_ok = (lambda r: avail.get(r, 0) > 0) if avail is not None else (lambda r: True)
    mand = 2 if dur >= 8 else 1                                            # word slam at 0 s + impact on the final punchline
    cand = []
    for b in clean:
        mood = b.get("mood")
        if mood not in CP.MOODS or b["role"] in ("hook", "final_punchline", "emosional", "transisi") or b["fx"] == "none" or in_block(b["t"]):
            continue
        strength = b["intensity"] * 3 + (2 if b.get("laugh_after") else 0) + _COMBO_ROLE_BONUS.get(b["role"], 0)
        cand.append((strength, b))
    strong = sorted([x for x in cand if x[1]["intensity"] >= 2], key=lambda x: (-x[0], x[1]["t"]))
    weak = sorted([x for x in cand if x[1]["intensity"] < 2], key=lambda x: (-x[0], x[1]["t"]))
    vfx_room_hi = max(0, dens["vfx"]["hi"] - mand)
    n = min(len(strong), vfx_room_hi if serious else min(dens["sfx"]["target"], vfx_room_hi))
    chosen = sorted(strong[:n], key=lambda x: x[1]["t"])
    plan: dict[str, dict] = {}
    pbm = {str(k): v for k, v in (pre or {}).items()}
    banned, allowed = set(pk.get("banned") or []), set(pk.get("allowed") or [])

    def vfx_usable(pid: str) -> bool:
        if pid in banned:
            return False
        if allowed and pid not in allowed:
            return False
        meta = pbm.get(pid) or (pbm.get("slow_push_in") if pid == "slow_push" else None)
        if meta is None:
            return False
        return not (meta.get("pack_only") and pid not in allowed)

    last_id = None
    for strength, b in chosen:
        anc = _beat_anchors(b, wl, laughs, end_s)
        intent = _combo_intent(b["mood"])
        laugh_after = bool(b.get("laugh_after"))

        def ok(c, b=b, anc=anc, intent=intent, laugh_after=laugh_after):
            if not vfx_usable(str(c.get("vfx"))):
                return False
            t_sfx, t_vfx = _combo_times(c, anc, wl)
            if t_vfx is None or t_vfx < start_s - 1e-6 or t_vfx > end_s - 0.05:
                return False
            if not serious:
                if not role_ok(str(c.get("sfx"))):
                    return False
                good, _w = _intent_ok(str(c.get("sfx")), intent, laugh_after, extra_blocks)
                if not good:
                    return False
            return True
        c = CP.pick_combo(b["mood"], last_id, (seed, round(b["t"], 2)), pb, allow=ok)
        if c is None:
            continue
        last_id = c.get("id")
        plan[b["id"]] = {"combo": c, "sfx": (not serious) and b["fx"] != "vfx_only", "vfx": b["fx"] != "sfx_only", "pop": False, "light": False, "mood": b["mood"], "anchors": anc, "intent": intent}
    used = len(plan) + mand
    room = dens["vfx"]["target"] - used
    for strength, b in chosen:                                              # pop texts on the strongest combos while the effect target has room
        cp = plan.get(b["id"])
        if room <= 0:
            break
        if cp and cp["combo"].get("text_pop") and vfx_usable("text_pop"):
            cp["pop"] = True
            room -= 1
            used += 1
    if used < dens["vfx"]["lo"]:                                            # too few strong beats: light effects only (pop text), never a heavy one, never beyond the lower bound
        for strength, b in sorted(strong[n:] + weak, key=lambda x: (-x[0], x[1]["t"])):
            if used >= dens["vfx"]["lo"]:
                break
            if b["id"] in plan or not vfx_usable("text_pop"):
                continue
            anc = _beat_anchors(b, wl, laughs, end_s)
            if anc["word_end"] is None:
                continue
            combos = CP.moods_of(pb).get(b["mood"], [])
            pop = next((c.get("text_pop") for c in combos if c.get("text_pop")), None) or _MOOD_POP_FALLBACK.get(b["mood"], "HAH?")
            plan[b["id"]] = {"combo": {"id": "light_pop", "sfx": None, "vfx": "text_pop", "text_pop": pop, "at": "word_end+0.07", "hold_s": 0.9, "intensity": 1}, "sfx": False,
                             "vfx": False, "pop": True, "light": True, "mood": b["mood"], "anchors": anc, "intent": _combo_intent(b["mood"])}
            used += 1
    return plan


def _place_combo(b, cp, wl, laughs, start_s, end_s, pre, pk, serious, face_avoid, shot_cuts, placed_sfx, placed_vfx, scale_marks, out_sfx, out_vfx, out_zoom, zoom_on,
                 in_block, reject, sk, row, clean_beats, cuts_out, extra_blocks, min_gap, used_roles, combos_out, category_of):
    """Put one playbook combo on beat `b`: the SFX (fx_justify rules, never inside a word) and the VFX (pack / rhythm rules) at the times of the combo's `at`, plus the pop text."""
    import fx_justify as FJ
    c, anc = cp["combo"], cp["anchors"]
    t_sfx, t_vfx = _combo_times(c, anc, wl)
    rec = {"combo_id": c.get("id"), "mood": cp["mood"], "sfx": None, "vfx": None, "text_pop": None}
    if t_vfx is None:
        sk.append(f"playbook {c.get('id')}: anchor '{c.get('at')}' tidak ada di beat ini")
        return
    # ---- SFX
    if cp["sfx"] and c.get("sfx"):
        role = str(c["sfx"])
        key = anc.get("key") or anc.get("last")
        trig = None
        if b.get("trigger_quote") and str(c.get("at", "")).startswith("word_end"):
            trig = FJ.locate_trigger(str(b["trigger_quote"]), _jwords(wl), b["t"], b["end"], near=b["t"])
        if not trig:
            before = [w for w in wl if w["e"] <= t_sfx - 0.05 + 1e-6 and w["e"] >= b["t"] - 0.3]
            pivot = max(before, key=lambda w: w["e"]) if before else key
            trig = [x for x in _jwords(wl) if pivot is not None and abs(x["e"] - pivot["e"]) < 1e-6 and abs(x["s"] - pivot["s"]) < 1e-6][:1]
        if not trig:
            reject(sk, "sfx", b, role, None, "pemicu_tidak_ditemukan", "tidak ada kata ter-align sebelum waktu combo")
        else:
            t_end = max(float(w["e"]) for w in trig)
            t = max(t_sfx, t_end + FJ.OFFSET_MIN_S)
            for step in (0.0, 0.03, 0.06, 0.1, 0.15, 0.2):        # a small slide forward when the first try touches the inside of a word
                tt = t + step
                if not any(w["s"] + 1e-3 < tt + BODY_S and tt < w["e"] - 1e-3 and w["e"] > t_end + 1e-3 for w in wl):
                    t = tt
                    break
            laugh_after = bool(b.get("laugh_after")) or any(t_end - 0.1 <= float(sp[0]) <= t_end + 1.5 for sp in (laughs or ()) if sp)
            reason = str(b.get("sfx_reason") or "").strip() or f"Beat {cp['mood']}: {_role_desc(role) or role}, jatuh setelah '{str(trig[-1].get('w') or '').strip('.,!? ')}'."
            just = FJ.make_justify(b, trig, reason=reason, intent=cp["intent"], sound_desc=_role_desc(role), offset_s=t - t_end, laugh_after=laugh_after)
            just["offset_max_s"] = round(max(FJ.OFFSET_MAX_S, t - t_end + 0.02), 3)
            just["mood"], just["combo_id"] = cp["mood"], c.get("id")
            cat = _category_of(role, category_of)
            clash = next((p for p in placed_sfx if abs(t - p["t"]) < _gap_between(cat, p["cat"], min_gap)), None)
            if t < start_s - 1e-6 or t > end_s - 0.05:
                reject(sk, "sfx", b, role, t, "luar_rentang", "di luar rentang klip")
            elif in_block(t):
                reject(sk, "sfx", b, role, t, "blok_emosional", "jatuh di blok emosional")
            elif clash is not None:
                reject(sk, "sfx", b, role, t, "jarak", f"jarak < {_gap_between(cat, clash['cat'], min_gap):g} dtk ke {clash['role']} di {_fmt(clash['t'])}")
            else:
                cand = {"id": f"s_{b['id']}", "t": _round(t), "kind": role, "src": "director", "beat_id": b["id"], "category": _fx_category(role), "justify": just}
                nb = [{"id": f"n{i}", "t": p["t"], "kind": p["role"], "src": "user", "category": _fx_category(p["role"])} for i, p in enumerate(placed_sfx)]
                beats_v = [{k: bb.get(k) for k in ("id", "t", "end", "role", "intensity", "intent", "laugh_after")} for bb in clean_beats]
                for bv in beats_v:                                   # the combo's intent (from the mood) is the one the sound is judged against
                    if bv["id"] == b["id"]:
                        bv["intent"], bv["laugh_after"] = cp["intent"], laugh_after
                keep, dropped = FJ.validate_sfx([cand] + nb, _jwords(wl), beats_v, cuts_out=list(cuts_out or ()), extra_blocks=extra_blocks, min_gap_s=_min_gap_fx(min_gap))
                bad = next((d for d in dropped if d.get("id") == cand["id"]), None)
                if bad is not None:
                    reject(sk, "sfx", b, role, t, bad.get("reject", "tanpa_justifikasi"), bad.get("reject_detail", ""))
                else:
                    kept = next((k for k in keep if k.get("id") == cand["id"]), cand)
                    placed_sfx.append({"t": t, "role": role, "cat": cat, "auto": True})
                    used_roles.add(role)
                    out_sfx.append({"id": cand["id"], "t": _round(kept["t"]), "kind": role, "beat": f"playbook:{c.get('id')}", "beat_id": b["id"], "words": str(b.get("words") or "")[:60],
                                    "auto": True, "src": "director", "category": cand["category"], "justify": kept["justify"], "status": "keep", "mood": cp["mood"],
                                    "combo_id": c.get("id"), **({"warn": list(kept["warn"])} if kept.get("warn") else {})})
                    row["sfx"] = role
                    rec["sfx"] = role
    # ---- VFX (main effect, then the pop text)
    word = (anc.get("key") or anc.get("last") or {}).get("t")
    dur = float(c.get("hold_s") or 1.0)
    items = []
    if cp["vfx"] and c.get("vfx"):
        items.append({"preset": str(c["vfx"]), "t": t_vfx, "dur": dur, "intensity": int(c.get("intensity") or 2), "extra": {"mood": cp["mood"], "combo_id": c.get("id")}})
    if cp["pop"] and c.get("text_pop"):
        items.append({"preset": "text_pop", "t": t_vfx + 0.0, "dur": min(dur, 1.2), "intensity": 2 if b["intensity"] >= 2 else 1,
                      "extra": {"mood": cp["mood"], "combo_id": c.get("id"), "params": {"text": str(c["text_pop"])}}})
    for it in items:
        n_before = len(out_vfx)
        forced = {"preset": it["preset"], "t": it["t"], "dur": it["dur"], "intensity": it["intensity"], "extra": it["extra"], "word": word}
        _place_vfx(b, {"heavy": [], "light": []}, anc.get("key"), wl, pre, pk, start_s, end_s, serious, face_avoid, shot_cuts, placed_vfx, scale_marks, out_vfx, out_zoom, zoom_on,
                   in_block, reject, sk, row, forced=forced)
        if len(out_vfx) > n_before:
            rec["text_pop" if it["preset"] == "text_pop" else "vfx"] = it["preset"] if it["preset"] != "text_pop" else str(c.get("text_pop"))
    if rec["sfx"] or rec["vfx"] or rec["text_pop"]:
        combos_out[b["id"]] = rec
