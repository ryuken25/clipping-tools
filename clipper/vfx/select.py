"""VFX selector: beat sheet (OUTPUT seconds) -> effect items for the render graph (design sections 5.1 - 5.4).  Pure: no ffmpeg, no files, no network.

    select(beats, pack, presets, pinned, scene) -> Selection      {items, rejected, pairs}   (also reachable as `vfx.select(...)`)
    heuristic_beats(punch_out, cards, scene)                       beats for a clip whose director gave none (laughs = punchline, keywords = reveal)
    scene_from_render(**render_facts)                              the `scene` dict the selector and the sidecar `<slug>-vfx.json` share
    merge_zooms(zooms, items, pack)                                legacy zoom dicts -> punch_in items (so ONE geometric stage draws every zoom)
    mark_cards(cards, items)                                       card["kinetic"] = {word_index: ass tag} from the kinetic_keyword items (output time)

Inputs
  beats    [{"id","t","end","role","intensity","words","speaker"}] output seconds (dicts or attribute dicts)
  pack     vfx.packs.resolve(...) dict: pack, intensity, budget_heavy_per_10s, no_vfx_first_s, hook_interrupt, max_per_clip, cap_intensity, allowed, banned, ambient
  presets  {id: preset} (vfx.presets.load_presets(template_id))
  pinned   [{"t","end"?,"preset","intensity","params"?,"beat_id"?,"beat_role"?,"id"?}] output seconds, always placed, never budget-rejected
  scene    out_total, offset, cut_times, same_cuts, speech [(s,e)], words [(s,e,is_keyword)], piece_geo [{t0,t1,box,fbox}], captions [{t0,t1,box}], title_zone [y0,y1],
           title_until, legacy_zoom_starts, sfx_events [{t,kind}], word_slam_ok, sfx_allowed_roles / sfx_blocked_roles (lists)
Output item (dict with attribute access): id, t, end (= t0, t1), preset, intensity, params, beat_id, beat_role, pinned, weight, flash, scale_dz, at_cut.
Every candidate that was turned down is in `rejected` with a reason; nothing disappears silently.

KUALITAS WP6 (K4: "fewer, but right"): an effect other than the two mandatory ones (word slam, final impact: vfx.guarantee) is placed only when ALL of this holds
  * the beat has intensity >= 2 (`beat_intensity_lt2`), its caption words are not `ragu` (`beat_ragu`) and its SFX was not turned down (`beat_ditolak`; a `vfx_only` beat is exempt),
  * the pack's ceiling `max_per_10s` holds in every sliding 10 s window, mandatory effects and kinetic keywords included (`max_per_10s`),
  * the onset does not sit on a camera cut: within 0.12 s of one it moves to cut + 0.10 s, or is dropped with a reason (`cut_onset`),
  * the text judge (vfx.select.apply_judge with fx_judge results) says `cocok`.
There is no density minimum and no filler.  `Selection.pairs` is ALWAYS [] (no SFX is ever derived from a VFX here; the old `pair_sfx_role` of a preset is inert information).
"""
from __future__ import annotations

import math

from . import packs as _packs
from . import presets as _presets
from .budget_check import SCALE_GAP, SCALE_MIN, budget_ok
from .guarantee import CUT_CLEAR_S, TAIL_HOLD_S, TAIL_TRIGGER_S, clear_of_cuts, stamp_text
from .timeline import FPS, snap

BEAT_ROLES = _presets.BEAT_ROLES
ROLE_PRIO = ["final_punchline", "punchline", "reveal", "kaget", "hook", "fail", "canggung", "build", "transisi", "setup", "emosional"]
ROLE_CANDIDATES = {
    "setup": ["slow_push", "light_leak"],
    "build": ["spotlight", "slow_push", "kinetic_keyword"],
    "reveal": ["shockwave", "punch_in", "comic_speedlines", "kinetic_keyword", "whip_zoom"],
    "punchline": ["impact_flash", "comic_burst", "punch_in", "kinetic_keyword"],
    "final_punchline": ["speed_ramp", "impact_flash", "comic_burst", "shockwave"],
    "kaget": ["rgb_glitch", "comic_speedlines", "camera_shake", "punch_in"],
    "canggung": ["freeze_desat", "comic_halftone"],
    "fail": ["freeze_desat", "camera_shake", "rgb_glitch", "comic_halftone"],
    "emosional": ["slow_push", "spotlight", "light_leak", "comic_halftone"],
    "transisi": ["whip_zoom"],
}
FLASH_GAP, HEAVY_GAP = 1.0, 1.5
END_MARGIN = 0.3
W_, H_ = 1080, 1920


class Item(dict):
    """dict with attribute access (the editor's refill reads items either way)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None


class Selection:
    """Result of `select`.  `pairs` is ALWAYS [] (KUALITAS WP6: the VFX engine never creates SFX events); the attribute and the 3-tuple unpacking stay for old callers."""

    def __init__(self, items, rejected, pairs=()):
        self.items, self.rejected = items, rejected
        self.pairs: list = []
        self.moved: list = []                # onsets moved off a camera cut: {id, preset, from, to}

    def __iter__(self):                       # (items, rejected, pairs) unpacking
        return iter((self.items, self.rejected, self.pairs))

    def as_dict(self) -> dict:
        return {"items": [dict(i) for i in self.items], "rejected": list(self.rejected), "pairs": [], "moved": list(self.moved)}


# ----------------------------------------------------------------------------------------------------------------------------- scene helpers
def _g(o, key, default=None):
    if o is None:
        return default
    if isinstance(o, dict):
        v = o.get(key, default)
    else:
        v = getattr(o, key, default)
    return default if v is None else v


def _f(v, default=0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _overlap(a0, a1, b0, b1, pad=0.0) -> bool:
    return a0 < b1 + pad and b0 < a1 + pad


def _face_at(scene, t):
    from .engine import face_at
    return face_at(scene if isinstance(scene, dict) else dict(scene or {}), t)


def _geo_at(scene, t0, t1):
    return [g for g in (_g(scene, "piece_geo", []) or []) if _f(g.get("t0")) < t1 and _f(g.get("t1"), 1e9) > t0]


def _speech_overlap(scene, a, b) -> bool:
    return any(_f(s[0]) < b and _f(s[1]) > a for s in (_g(scene, "speech", []) or []))


def _box_overlap(a, b, margin=0.0) -> float:
    """Intersection area of two [x0,y0,x1,y1] boxes (b grown by `margin`)."""
    w = min(a[2], b[2] + margin) - max(a[0], b[0] - margin)
    h = min(a[3], b[3] + margin) - max(a[1], b[1] - margin)
    return max(0.0, w) * max(0.0, h)


# ----------------------------------------------------------------------------------------------------------------------------- placement
def _params(pr: dict, i: int) -> dict:
    return _presets.resolve_params(pr, i)


def _duration(pr: dict, params: dict) -> float:
    return max(1.0 / FPS, _f(params.get("dur_s"), 0.0) or _f(pr.get("duration_s"), 0.5))


def _scale_dz(pr: dict, params: dict) -> float:
    if not pr.get("scale_change"):
        return 0.0
    return _f(params.get("amount"), 0.0) or _f(params.get("punch"), 0.0)


def _last_word_end(scene, b) -> float:
    ends = [_f(s[1]) for s in (_g(scene, "speech", []) or []) if _f(b["t"]) - 0.05 <= _f(s[1]) <= _f(b["end"]) + 0.3]
    return max(ends) if ends else _f(b["end"])


def _keyword_t(scene, b):
    """Start of the keyword word of the beat (ALIGNED word time, so the pop lands on the word).  scene["words"] rows = [start, end, is_keyword, ok?]: a word whose caption is `ragu`
    or whose timing is not aligned (column 4 False) never carries the pop; when the beat's keyword is such a word there is no pop at all (another word would be a guess)."""
    ws = [w for w in (_g(scene, "words", []) or []) if _f(b["t"]) - 0.1 <= _f(w[0]) <= _f(b["end"]) + 0.1]
    if not ws:
        return None
    good = lambda w: not (len(w) > 3 and not w[3])
    kw = [w for w in ws if len(w) > 2 and w[2]]
    if kw:
        kw = [w for w in kw if good(w)]
        return _f(kw[0][0]) if kw else None
    ok = [w for w in ws if good(w)]
    return _f(ok[-1][0]) if ok else None


def _next_cut(scene, t, min_gap=0.12):
    return min((c for c in (_g(scene, "cut_times", []) or []) if c > t + min_gap), default=None)


def _anchor_t(pr: dict, b: dict, scene, dur: float, role: str, nxt_beat: dict | None):
    """(t0, t1, shifted_from | None) of an effect on a beat; None = no anchor; "cut_onset" = the onset sits on a camera cut and cannot move off it."""
    anchor, off = pr["anchor"], _f(pr.get("offset_s"), 0.0)
    if pr["id"] == "kinetic_keyword":
        t = _keyword_t(scene, b)
        if t is None:
            return None
        t0 = t + off
    elif anchor == "beat_start":
        t0 = _f(b["t"]) + off
    elif anchor == "beat_end":
        t0 = _f(b["end"]) + off
    elif anchor == "last_word_end":
        t0 = _last_word_end(scene, b) + off
    elif anchor == "before_beat":
        t0 = _f(b["t"]) + off - dur
    elif anchor == "nearest_cut":
        cuts = [c for c in (_g(scene, "cut_times", []) or []) if abs(c - _f(b["t"])) <= 0.3]
        if not cuts:
            return None
        t0 = min(cuts, key=lambda c: abs(c - _f(b["t"]))) + off
    else:                                              # "clip"
        t0 = _f(_g(scene, "offset", 0.0))
    t0 = snap(max(0.0, t0))
    shifted = None
    if not pr.get("at_cut") and anchor != "clip":
        t2, moved = clear_of_cuts(t0, _g(scene, "cut_times", []) or [], hi=_f(b["end"]) + 0.4)
        if moved:
            shifted, t0 = t0, t2
        elif any(abs(t0 - _f(c)) < CUT_CLEAR_S - 1e-9 for c in (_g(scene, "cut_times", []) or [])):
            return "cut_onset"                          # on a cut and cannot move (it would leave the beat)
    t1 = t0 + dur
    if pr["id"] in ("slow_push", "spotlight") and role in ("setup", "build", "emosional"):
        end = _f(b["end"])
        if role == "setup" and nxt_beat and nxt_beat.get("role") == "build":
            end = _f(nxt_beat["end"])
        t1 = t0 + min(max(1.0, end - t0), max(dur, 1.0))
    if pr.get("scale_change") or pr["id"] == "punch_in":
        nc = _next_cut(scene, t0)
        if nc is not None:
            t1 = min(t1, nc)
            if t1 - t0 < 0.2 and shifted is not None:
                return "cut_onset"                      # moved off a cut but the next one is right behind it: nothing left to show
    return t0, max(snap(t1), t0 + 1.0 / FPS), shifted


def _eff_intensity(b: dict, pack: dict, pr: dict) -> int:
    base = int(b.get("intensity") or 2) + (int(pack.get("intensity") or 2) - 2)
    cap = min(3, int(pack.get("cap_intensity") or 3), int((pr.get("max_intensity_by_pack") or {}).get(pack.get("pack"), 3)))
    return max(1, min(base, cap))


def _make_item(pr, i, t0, t1, b=None, pinned=False, params=None) -> Item:
    p = _params(pr, i)
    it = Item(id=None, t=t0, end=t1, t0=t0, t1=t1, preset=pr["id"], intensity=i, params=dict(params or {}), beat_id=(b or {}).get("id"),
              beat_role=(b or {}).get("role"), pinned=bool(pinned), origin="beat", mandatory=False, weight=pr["weight"], flash=bool(pr.get("flash")), scale_dz=round(_scale_dz(pr, p), 4),
              at_cut=bool(pr.get("at_cut")))
    return it


def _free_anchor(pr: dict, it: Item, scene):
    """First footprint anchor whose box covers <= 5 % of the face and none of the captions / the title zone (+16 px), else None.  Returns (anchor | "", ok)."""
    fp = pr.get("footprint")
    if not fp:
        return "", True
    from . import assets
    t0, t1 = it["t"], it["end"]
    face = _face_at(scene, t0)
    geos = _geo_at(scene, t0, t1)
    fboxes = [g["fbox"] for g in geos if g.get("fbox")]
    caps = [c["box"] for c in (_g(scene, "captions", []) or []) if c.get("box") and _f(c.get("t0")) < t1 and _f(c.get("t1"), 1e9) > t0]
    tz = _g(scene, "title_zone", None)
    tu = _f(_g(scene, "title_until", 0.0))
    w, h = float(fp["w"]), float(fp["h"])
    for a in fp["anchors"]:
        if face is None and (a in ("below_face",) or a.startswith("mid_")):
            continue
        x, y = assets.anchor_xy(a, w, h, W_, H_, scene if isinstance(scene, dict) else dict(scene or {}), face)
        box = [x, y, x + w, y + h]
        if x < 0 or y < 0 or x + w > W_ or y + h > H_:
            continue
        if any(_box_overlap(box, fb) > 0.05 * max(1.0, (fb[2] - fb[0]) * (fb[3] - fb[1])) for fb in fboxes):
            continue
        if any(_box_overlap(box, cb, 16) > 0 for cb in caps):
            continue
        if tz and t0 < tu and _box_overlap(box, [0, tz[0], W_, tz[1]], 16) > 0:
            continue
        return a, True
    return None, False


def _zoom_clear(it: Item, scene) -> bool:
    """The zoom must not push a face top under the title: lowers params["amount"] down to SCALE_MIN, else False."""
    tz = _g(scene, "title_zone", None)
    tu = _f(_g(scene, "title_until", 0.0))
    if not tz or it["t"] >= tu or it["scale_dz"] < SCALE_MIN:
        return True
    limit = _f(tz[1]) + 16
    c = 0.46 * H_
    allowed = it["scale_dz"]
    for g in _geo_at(scene, it["t"], min(it["end"], tu)):
        fb = g.get("fbox")
        if fb and fb[1] < c:
            allowed = min(allowed, (c - limit) / (c - fb[1]) - 1.0)
    if allowed >= it["scale_dz"] - 1e-9:
        return True
    if allowed < SCALE_MIN:
        return False
    it["params"]["amount"] = math.floor(allowed * 1000) / 1000.0           # rounded DOWN: the face top never crosses the limit
    it["scale_dz"] = it["params"]["amount"]
    return True


def density_ok(items, limit: int, new_t: float | None = None, window: float = 10.0) -> bool:
    """True when no sliding `window` s window (starting at an effect onset) holds more than `limit` effects.  `items` are dicts with "t" (ambient items do not count).
    With `new_t` only the windows that contain that onset are judged (so a candidate is never blamed for a violation that exists without it)."""
    ts = sorted(_f(i.get("t")) for i in items if str(i.get("weight") or "") != "ambient")
    for k, t0 in enumerate(ts):
        n = sum(1 for t in ts[k:] if t < t0 + window - 1e-6)
        if n > limit and (new_t is None or t0 - 1e-6 <= new_t < t0 + window - 1e-6):
            return False
    return True


def _check(it: Item, b: dict | None, chosen: list, pack: dict, pr: dict, scene) -> str | None:
    role = (b or {}).get("role")
    T0 = _f(_g(scene, "offset", 0.0))
    total = _f(_g(scene, "out_total", 1e9), 1e9)
    if it["t"] < T0 - 1e-6 or (it["t"] < T0 + 0.2 and role != "hook" and T0 > 0):
        return "teaser_or_start"
    if role != "hook" and it["t"] < T0 + _f(pack.get("no_vfx_first_s")):
        return "no_vfx_first_s"
    if it["end"] > total - END_MARGIN and pr["anchor"] != "clip":
        return "too_close_to_end"
    heavy = pr["weight"] == "heavy"
    if heavy and any(c["beat_id"] == it["beat_id"] and c["weight"] == "heavy" for c in chosen if it["beat_id"]):
        if not (pr["id"] == "speed_ramp" or any(c["preset"] == "speed_ramp" and c["beat_id"] == it["beat_id"] for c in chosen)):
            return "one_heavy_per_beat"
    if heavy and any(c["weight"] == "heavy" and _overlap(c["t"], c["end"], it["t"], it["end"], HEAVY_GAP) for c in chosen):
        return "heavy_gap"
    if any(c["preset"] == pr["id"] and abs(c["t"] - it["t"]) < _f(pr.get("cooldown_s")) for c in chosen):
        return "cooldown"
    if sum(c["preset"] == pr["id"] for c in chosen) >= int(pr.get("max_per_clip") or 99):
        return "max_per_clip_preset"
    if sum(1 for c in chosen if not c["pinned"] and c["weight"] != "ambient") >= int(pack.get("max_per_clip") or 99):
        return "max_per_clip_pack"
    if heavy and not budget_ok(chosen + [it], _f(pack.get("budget_heavy_per_10s"), 1.0)):
        return "budget"
    if pack.get("max_per_10s") and pr.get("weight") != "ambient" and not density_ok(chosen + [it], _packs.window_limit(pack["max_per_10s"]), it["t"]):
        return "max_per_10s"
    if it["scale_dz"] >= SCALE_MIN and not pr.get("at_cut"):
        others = [c["t"] for c in chosen if c["scale_dz"] >= SCALE_MIN and not c["at_cut"]] + [_f(x) for x in (_g(scene, "legacy_zoom_starts", []) or [])]
        if any(abs(it["t"] - o) < SCALE_GAP for o in others):
            return "calm_rhythm"
        if any(c - 0.6 < it["t"] < c + 0.6 for c in (_g(scene, "same_cuts", []) or [])):
            return "near_same_person_cut"
    if pr.get("flash"):
        if any(c["flash"] and abs(c["t"] - it["t"]) < FLASH_GAP for c in chosen):
            return "flash_gap"
        if sum(1 for c in (_g(scene, "cut_times", []) or []) if abs(c - it["t"]) <= 0.5) >= (2 if it["intensity"] > 1 else 3):     # a weaker (intensity 1) flash may sit next to 2 cuts
            return "flash_near_cuts"
    if pr.get("needs_silence") and _speech_overlap(scene, it["t"] - 0.04, it["end"] + 0.04):
        return "over_speech"
    if (pr.get("retime") or pr.get("needs_silence")) and any(it["t"] < c < it["end"] for c in (_g(scene, "cut_times", []) or [])):
        return "cut_inside"
    if pr.get("needs_face") and _face_at(scene, it["t"]) is None:
        return "no_face"
    anchor, ok = _free_anchor(pr, it, scene)
    if not ok:
        return "covers_face_or_caption"
    if anchor:
        it["params"]["anchor"] = anchor
    if not _zoom_clear(it, scene):
        return "zoom_pushes_face_under_title"
    return None


# ----------------------------------------------------------------------------------------------------------------------------- select
BEAT_PASS = ("keyword", "ragu", "caption_ragu", "sfx_status", "sfx_ragu", "sfx_rejected", "vfx_only", "status", "judge", "vfx_judge", "fx_judge")
K4_WHY = frozenset({"beat_intensity_lt2", "beat_ragu", "beat_ditolak", "cut_onset"})
BAD_STATUS = frozenset({"ragu", "ditolak", "rejected", "dropped", "buang", "tidak_cocok", "mengganggu", "gagal", "no", "tidak"})


def _norm_beats(beats) -> list[dict]:
    out = []
    for n, b in enumerate(beats or []):
        if not isinstance(b, dict) and not hasattr(b, "get"):
            continue
        t, e = _f(b.get("t"), None), _f(b.get("end"), None)
        role = str(b.get("role") or "").lower()
        if t is None or e is None or e <= t or role not in BEAT_ROLES:
            continue
        row = {"id": str(b.get("id") or f"b{n}"), "t": t, "end": e, "role": role, "intensity": max(1, min(3, int(_f(b.get("intensity"), 2) or 2))),
               "words": str(b.get("words") or ""), "speaker": b.get("speaker")}
        for k in BEAT_PASS:                                    # what the caption / SFX / judge stages said about the beat (KUALITAS WP6)
            if b.get(k) is not None:
                row[k] = b.get(k)
        out.append(row)
    return out


def _verdict_of(v) -> str | None:
    """'cocok' / 'tidak_cocok' ... from a verdict string, a judge dict ({"verdict"}) or None."""
    if isinstance(v, dict):
        v = v.get("verdict") or v.get("status")
    return str(v).lower() if v is not None else None


def beat_block(b: dict | None, scene) -> str | None:
    """Why an optional effect must NOT sit on this beat: its caption words are doubtful (`beat_ragu`), its SFX was turned down (`beat_ditolak`, unless the beat is `vfx_only`) or a
    judge said no (`juri_<verdict>`).  None = free.  Reads the beat fields `ragu`, `caption_ragu`, `sfx_status`, `sfx_ragu`, `sfx_rejected`, `status`, `judge`, `vfx_judge`, `fx_judge`
    and the scene lists `ragu` ([[t0, t1]] of doubtful caption words) and `sfx_rejected` ([t] of SFX the judge / rules dropped)."""
    if not b:
        return None
    # tegas lucu 3: a doubtful caption word (`ragu`) is a warning, never a reason to drop an effect (the kinetic pop still never quotes such a word: see `words` ok flag)
    t0, t1 = _f(b.get("t")), _f(b.get("end"), _f(b.get("t")))
    if str(b.get("status") or "").lower() in BAD_STATUS:
        return "beat_ditolak"
    for k in ("vfx_judge", "fx_judge", "judge"):
        v = _verdict_of(b.get(k))
        if v is not None and v not in ("cocok", "netral"):
            return "juri_" + v
    if not b.get("vfx_only"):
        if b.get("sfx_ragu") or str(b.get("sfx_status") or "").lower() in BAD_STATUS or b.get("sfx_rejected"):
            return "beat_ditolak"
        if any(t0 - 0.3 <= _f(x) <= t1 + 0.6 for x in (_g(scene, "sfx_rejected", []) or [])):
            return "beat_ditolak"
    return None


def _protected(p) -> bool:
    """A pinned row nobody may second-guess: mandatory, or the user's own (editor) effect."""
    return bool(_g(p, "mandatory", False)) or str(_g(p, "src", "") or "").lower() == "user" or str(_g(p, "origin", "plan") or "plan").lower() in ("user", "editor", "mandatory")


def _place_pinned(p, presets_all: dict, scene, beats_by_id: dict | None = None) -> tuple[Item | None, str | None]:
    pid = _presets.canonical(_g(p, "preset", ""))
    pr = presets_all.get(pid) or _presets.get(pid)
    if pr is None:
        return None, "unknown_preset"
    t = _f(_g(p, "t"), None)
    total = _f(_g(scene, "out_total", 1e9), 1e9)
    if t is None or t < -1e-6 or t >= total:
        return None, "pinned_unplaceable"
    i = max(1, min(3, int(_f(_g(p, "intensity"), 2) or 2)))
    b = (beats_by_id or {}).get(str(_g(p, "beat_id", "")))
    if b is not None and not _protected(p):                              # a plan effect tied to a beat answers to the same rules as a selector effect
        if b["role"] != "hook" and b["intensity"] < 2:
            return None, "beat_intensity_lt2"
        why = beat_block(b, scene)
        if why:
            return None, why
    prm = _params(pr, i)
    t0 = snap(max(0.0, t))
    moved_from = None
    if not _protected(p) and not pr.get("at_cut") and pr.get("anchor") != "clip":
        t2, moved = clear_of_cuts(t0, _g(scene, "cut_times", []) or [])
        if moved:
            moved_from, t0 = t0, t2
    end = _g(p, "end", None)
    t1 = snap(_f(end) + (t0 - snap(max(0.0, t)))) if end is not None and _f(end) > snap(max(0.0, t)) else snap(t0 + _duration(pr, prm))
    it = _make_item(pr, i, t0, max(t1, t0 + 1.0 / FPS), {"id": _g(p, "beat_id", None), "role": _g(p, "beat_role", None)}, bool(_g(p, "pinned", False)),
                    _g(p, "params", {}) or {})
    if moved_from is not None:
        it["shifted_from"] = round(moved_from, 3)
    if _g(p, "id", None):
        it["id"] = str(_g(p, "id"))
    it["origin"] = str(_g(p, "origin", "plan") or "plan")                  # where the item came from (plan / mandatory / user / beat)
    it["mandatory"] = bool(_g(p, "mandatory", False))
    return it, None


def _finish_params(chosen: list, pk: dict, scene, beats_by_id: dict) -> None:
    """Pack-dependent parameters of the recipes that need them: the layers a pack switches off, the stamp text and the tail freeze of an impact near the end of the clip."""
    total = _f(_g(scene, "out_total", 1e9), 1e9)
    for c in chosen:
        if c["preset"] != "impact_flash":
            continue
        prm = c["params"]
        prm.setdefault("off", list(pk.get("impact_off") or []))
        b = beats_by_id.get(str(c.get("beat_id") or ""))
        if "text" not in prm:
            txt = stamp_text(b, scene, pk, final=(c.get("beat_role") == "final_punchline"), seed=_f(c["t"]))
            if txt:
                prm["text"] = txt
        if total - _f(c["t"]) < TAIL_TRIGGER_S and "tail_hold_s" not in prm:
            prm["tail_hold_s"] = TAIL_HOLD_S


def select(beats, pack, presets, pinned=(), scene=None) -> Selection:
    base = _packs.resolve({"pack": (pack or {}).get("pack") or "clean"}) or {}
    pk = {**base, **{k: v for k, v in dict(pack or {}).items() if v is not None}}
    allowed, banned = set(pk.get("allowed") or []), set(pk.get("banned") or [])
    all_presets = dict(presets or {})
    usable = {pid: p for pid, p in all_presets.items() if pid not in banned and (not allowed or pid in allowed)}
    chosen: list[Item] = []
    rejected: list[dict] = []
    moved: list[dict] = []
    bl = _norm_beats(beats)
    beats_by_id = {b["id"]: b for b in bl}
    for p in pinned or []:
        it, why = _place_pinned(p, all_presets, scene, beats_by_id)
        if it is None:
            deliberate = why in K4_WHY or str(why).startswith("juri_")        # dropped on purpose by the K4 rules: not a "lost pinned effect" for vfx.present
            rejected.append({"beat_id": _g(p, "beat_id"), "preset": _g(p, "preset"), "why": why, "t": _g(p, "t"), "pinned": bool(_g(p, "pinned", False)) and not deliberate, "stage": "place"})
        else:
            chosen.append(it)
    for amb in pk.get("ambient") or []:
        pr = usable.get(amb)
        if pr is None:
            continue
        t0, total = _f(_g(scene, "offset", 0.0)), _f(_g(scene, "out_total", 0.0))
        if total > t0 + 0.2:
            it = _make_item(pr, 1, snap(t0), snap(total), None, False)
            chosen.append(it)
    by_t = sorted(bl, key=lambda x: x["t"])
    nxt = {b["id"]: (by_t[k + 1] if k + 1 < len(by_t) else None) for k, b in enumerate(by_t)}
    order = sorted(bl, key=lambda b: (ROLE_PRIO.index(b["role"]), -b["intensity"], b["t"]))
    for b in order:
        if b["role"] == "hook":
            hi = pk.get("hook_interrupt") or "punch_in"
            if hi == "none":
                continue
            if hi == "word_slam" and not _g(scene, "word_slam_ok", True):
                hi = "punch_in"
            cands = [hi] + (["punch_in"] if hi != "punch_in" else [])
        else:
            cands = list(ROLE_CANDIDATES.get(b["role"], []))
            first = next((c for c in cands if c in usable), cands[0] if cands else None)
            if b["intensity"] < 2:                                          # K4: only a strong beat earns an effect
                rejected.append({"beat_id": b["id"], "preset": first, "why": "beat_intensity_lt2", "t": round(b["t"], 3), "stage": "select"})
                continue
            why_beat = beat_block(b, scene)
            if why_beat:
                rejected.append({"beat_id": b["id"], "preset": first, "why": why_beat, "t": round(b["t"], 3), "stage": "select"})
                continue
        tried = False
        for pid in cands:
            pr = usable.get(pid)
            if pr is None:
                continue
            if pid == "shockwave" and b["role"] == "reveal" and b["intensity"] < 3:
                continue
            if pid == "slow_push" and b["role"] == "setup" and not (nxt.get(b["id"]) and nxt[b["id"]]["role"] == "build"):
                continue
            tried = True
            i = 1 if b["role"] == "hook" else _eff_intensity(b, pk, pr)
            prm = _params(pr, i)
            dur = _duration(pr, prm)
            shifted = None
            if b["role"] == "hook":
                t0 = snap(_f(_g(scene, "offset", 0.0)))
                tt = (t0, snap(t0 + min(1.0, dur)))
            else:
                tt = _anchor_t(pr, b, scene, dur, b["role"], nxt.get(b["id"]))
                if isinstance(tt, tuple):
                    tt, shifted = tt[:2], tt[2]
            if tt is None:
                rejected.append({"beat_id": b["id"], "preset": pid, "why": "no_anchor"})
                continue
            if tt == "cut_onset":
                rejected.append({"beat_id": b["id"], "preset": pid, "why": "cut_onset", "t": round(b["t"], 3), "stage": "select"})
                continue
            it = _make_item(pr, i, tt[0], tt[1], b)
            if shifted is not None:
                it["shifted_from"] = round(shifted, 3)
            why = _check(it, b, chosen, pk, pr, scene)
            if why == "flash_near_cuts" and i > 1:                         # flash safety: try a weaker flash before giving the effect up
                it2 = _make_item(pr, 1, tt[0], tt[1], b)
                if shifted is not None:
                    it2["shifted_from"] = round(shifted, 3)
                if _check(it2, b, chosen, pk, pr, scene) is None:
                    it2["lowered_from"] = i
                    chosen.append(it2)
                    break
            if why is None:
                chosen.append(it)
                break
            rejected.append({"beat_id": b["id"], "preset": pid, "why": why, "t": round(tt[0], 3), "stage": "select"})
        else:
            if not tried and cands:
                rejected.append({"beat_id": b["id"], "preset": cands[0], "why": "pack_has_no_candidate"})
    chosen.sort(key=lambda c: (c["t"], c["preset"]))
    used = {c["id"] for c in chosen if c["id"]}
    n = 0
    for c in chosen:
        if not c["id"]:
            while f"v{n}" in used:
                n += 1
            c["id"] = f"v{n}"
            used.add(c["id"])
    _finish_params(chosen, pk, scene, beats_by_id)
    for c in chosen:
        if c.get("shifted_from") is not None:
            moved.append({"id": c["id"], "preset": c["preset"], "from": c["shifted_from"], "to": round(c["t"], 3), "why": "onset on a camera cut"})
    sel = Selection(chosen, rejected, ())
    sel.moved = moved
    return sel


def apply_judge(sel: Selection, results: dict | None, *, protect: tuple = ()) -> Selection:
    """Drop the optional effects the text judge did not call `cocok` (fx_judge.judge_clip(...)["results"], {id: {"verdict", "reason", ...}}).  Mandatory, user and `protect`
    ids are never dropped.  An effect without a judge result is kept (the judge may have been skipped: the clip's `unjudged` flag is the caller's business).  The judge answer is
    stamped on the item (`judge`) and every drop lands in `sel.rejected` (`juri_<verdict>`).  Returns the same Selection, updated in place."""
    res = (results or {}).get("results", results) or {}
    keep, dropped = [], []
    for it in sel.items:
        j = res.get(str(it.get("id")))
        if j is None or it.get("mandatory") or it.get("origin") in ("user", "editor", "mandatory") or str(it.get("id")) in protect:
            keep.append(it)
            continue
        it["judge"] = j
        v = _verdict_of(j) or "cocok"
        if v in ("cocok", "netral"):               # neutral stays: only a wrong-meaning / disturbing verdict drops an effect
            keep.append(it)
        else:
            dropped.append({"beat_id": it.get("beat_id"), "preset": it["preset"], "why": "juri_" + v, "t": round(_f(it["t"]), 3), "stage": "judge", "pinned": bool(it.get("pinned")),
                            "reason": (j.get("reason") if isinstance(j, dict) else None)})
    sel.items = keep
    sel.rejected = list(sel.rejected) + dropped
    return sel


# ----------------------------------------------------------------------------------------------------------------------------- beats / scene from the render
def heuristic_beats(punch_out, cards=(), scene=None) -> list[dict]:
    """Beats of a clip without director beats: every laugh burst = a punchline (intensity 2), the first keywords = reveals (intensity 1, max 2, 4 s apart)."""
    out = []
    for k, p in enumerate(punch_out or []):
        p = _f(p)
        out.append({"id": f"h{k}", "t": max(0.0, p - 1.4), "end": p + 0.1, "role": "punchline", "intensity": 2, "words": "", "speaker": None})
    n, last = 0, -99.0
    for c in cards or []:
        kw = c.get("keyword")
        ws = c.get("words") or []
        if kw is None or not ws or kw >= len(ws):
            continue
        w = ws[kw]
        s, e = _f(w.get("start_out", w.get("s"))), _f(w.get("end_out", w.get("e")))
        if s - last < 4.0 or any(abs(s - b["end"]) < 1.5 for b in out) or n >= 2:
            continue
        out.append({"id": f"h{len(out)}", "t": s, "end": max(e, s + 0.3), "role": "reveal", "intensity": 1, "words": str(w.get("shown", "")), "speaker": None})
        n, last = n + 1, s
    out.sort(key=lambda b: b["t"])
    for k, b in enumerate(out):
        b["id"] = f"h{k}"
    return out


BAD_TS = frozenset({"interpolated", "transcript_fill", "inserted", "split", "redistributed", "unknown", "user_unaligned"})      # word timing that is not a measured one (captions.timing_source)


def scene_from_render(*, out_total, offset=0.0, cut_times=(), same_cuts=(), cards=(), piece_geo=(), title_zone=None, title_until=0.0, legacy_zooms=(),
                      captions=(), sfx_events=(), word_slam_ok=False, sfx_allowed_roles=(), sfx_blocked_roles=(), ragu_ranges=(), sfx_rejected=(), title_png=None) -> dict:
    """The scene dict (JSON-able: it is stored in the sidecar): speech / keyword words of the cards in output seconds, the piece geometry and the caption boxes.
    KUALITAS WP6 additions: `words` rows are [start, end, is_keyword, ok, timing_ok] (ok False = the word is `ragu` or its timing is not aligned, so it never carries a kinetic pop and a
    stamp never quotes it), `ragu` = [[t0, t1]] of doubtful caption words (a card word with `ragu` true, plus `ragu_ranges`), `ragu_words` = their lower-case text,
    `sfx_rejected` = [t] of SFX the rules / the judge dropped (no effect on that beat), `title_png` = the hook title picture the word slam draws its lines from."""
    speech, words, ragu, ragu_words = [], [], [], []
    for c in cards or []:
        kws = c.get("keywords") or ({c["keyword"]} if c.get("keyword") is not None else set())
        for j, w in enumerate(c.get("words") or []):
            s, e = w.get("start_out"), w.get("end_out")
            if s is None or e is None:
                continue
            speech.append([round(float(s), 3), round(float(e), 3)])
            doubt = bool(w.get("ragu")) or str(w.get("ts_src") or "") in BAD_TS
            timing_ok = not (str(w.get("ts_src") or "") in BAD_TS or w.get("ragu_timing"))       # P5 v4 (E): the TIME of the word is measured (an effect that does not quote it only needs this)
            words.append([round(float(s), 3), round(float(e), 3), bool(j in kws), not doubt, bool(timing_ok)])
            if w.get("ragu"):
                ragu.append([round(float(s), 3), round(float(e), 3)])
                ragu_words.append(str(w.get("shown") or w.get("w") or "").strip(".,!?").lower())
    ragu += [[round(float(a), 3), round(float(b), 3)] for a, b in (ragu_ranges or [])]
    caps = list(captions)
    if not caps:
        for c in cards or []:
            ws = c.get("words") or []
            if ws and c.get("y") is not None and ws[0].get("start_out") is not None:
                y = float(c["y"])
                hh = float(c.get("size") or 90) * 1.12 * max(1, len(c.get("lines") or [0]))
                caps.append({"t0": round(float(ws[0]["start_out"]), 3), "t1": round(float(ws[-1].get("end_out", ws[0]["start_out"])) + 0.18, 3),
                             "box": [40, round(y - hh / 2), 1040, round(y + hh / 2)]})
    out = {"out_total": float(out_total), "offset": float(offset), "cut_times": [round(float(x), 3) for x in cut_times],
           "same_cuts": [round(float(x), 3) for x in same_cuts], "speech": speech, "words": words,
           "piece_geo": [{"t0": round(float(g["t0"]), 3), "t1": round(float(g["t1"]), 3), "box": list(g["box"]) if g.get("box") else None,
                          "fbox": [round(float(v), 1) for v in g["fbox"]] if g.get("fbox") else None} for g in piece_geo],
           "captions": caps, "title_zone": list(title_zone) if title_zone else None, "title_until": float(title_until),
           "legacy_zoom_starts": [round(float(z["t"]), 3) for z in legacy_zooms], "sfx_events": [{"t": float(e["t"]), "kind": e.get("kind")} for e in sfx_events],
           "word_slam_ok": bool(word_slam_ok), "sfx_allowed_roles": list(sfx_allowed_roles), "sfx_blocked_roles": list(sfx_blocked_roles),
           "ragu": ragu, "ragu_words": sorted(set(w for w in ragu_words if w)), "sfx_rejected": [round(float(t), 3) for t in (sfx_rejected or [])]}
    if title_png:
        out["title_png"] = str(title_png)
    return out


LEGACY_NEAR_S = 1.5          # a legacy zoom that starts this close to a selector scale change is the SAME zoom: the selector's item wins (TIKUS v4: two punch_in at 0.12 and 6.4 s)
SCALE_ITEM_MIN = 0.04        # scale_dz from which an item counts as a scale change (same number as the QA calm-scale gate)


def split_zooms(zooms, items, pack=None, near_s: float | None = None) -> tuple[list[dict], list[dict], bool]:
    """Legacy zoom dicts ({"t","end","amount","why"}) -> (kept punch_in items, dropped, active).
    active is False when the legacy zooms must stay in the old chain (no zooms, the pack bans punch_in, or `items` holds no effect of its own: the graph stays
    byte-identical); True when the ONE geometric stage of the VFX chain draws every zoom (the kept ones carry zoom_legacy=True).
    near_s: a legacy zoom that starts within near_s seconds of a selector scale item (scale_dz >= SCALE_ITEM_MIN, not itself legacy) is DROPPED, so two punch_in never stack;
    `dropped` lists {t, amount, why, near_id, near_t}.  near_s None = keep all (merge_zooms)."""
    pk = pack or {}
    if not zooms or not any(not i.get("zoom_legacy") for i in (items or [])):
        return [], [], False
    if "punch_in" in (pk.get("banned") or []) or (pk.get("allowed") and "punch_in" not in pk["allowed"]):
        return [], [], False
    pr = _presets.get("punch_in")
    if pr is None:
        return [], [], False
    own = [i for i in (items or []) if not i.get("zoom_legacy") and _f(i.get("scale_dz")) >= SCALE_ITEM_MIN]
    out, dropped = [], []
    for z in zooms:
        amount = _f(z.get("amount", z.get("strength")), 0.08)
        i = 1 if amount < 0.065 else (2 if amount < 0.105 else 3)
        t0 = snap(_f(z["t"]))
        t1 = max(snap(_f(z.get("end"), t0 + 1.15)), t0 + 1.0 / FPS)
        near = None if near_s is None else next((o for o in own if abs(_f(o.get("t")) - t0) <= near_s), None)
        if near is not None:
            dropped.append({"t": round(t0, 3), "amount": round(amount, 4), "why": f"selector {near.get('preset')} {near.get('id')} at {_f(near.get('t')):.2f} s already zooms here",
                            "near_id": near.get("id"), "near_t": round(_f(near.get("t")), 3)})
            continue
        it = Item(id=None, t=t0, end=t1, t0=t0, t1=t1, preset="punch_in", intensity=i, params={"amount": round(amount, 4), "up_s": 0.28},
                  beat_id=None, beat_role=None, pinned=False, weight="light", flash=False, scale_dz=round(amount, 4), at_cut=False, zoom_legacy=True)
        out.append(it)
    return out, dropped, True


def merge_zooms(zooms, items, pack=None) -> list[dict]:
    """Legacy zoom dicts -> punch_in items (all kept), so the ONE geometric stage of the VFX chain draws them.  [] when the pack does not allow punch_in or when
    `items` holds no effect of its own (then the legacy zooms stay in the old chain and the graph is byte-identical).  See split_zooms for the de-duplication."""
    return split_zooms(zooms, items, pack, None)[0]


def mark_cards(cards, items) -> int:
    """card["kinetic"] = {word_index: ass tag} for the kinetic_keyword items; card words are read in OUTPUT time (start_out / end_out)."""
    from .effects.kinetic import mark_kinetic
    n = 0
    kin = [i for i in items or [] if i.get("preset") == "kinetic_keyword"]
    for c in cards or []:
        view = {"words": [{"s": w.get("start_out"), "e": w.get("end_out"), "ragu": w.get("ragu")} for w in c.get("words") or []]}
        mark_kinetic(view, kin)
        if view.get("kinetic"):
            c["kinetic"] = view["kinetic"]
            n += len(view["kinetic"])
    return n
