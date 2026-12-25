"""vfx.edit: the editor-side contract of `edits.beats` and `edits.vfx` (P3 D).  Pure functions, no Flask, no ffmpeg, no models.  Standalone on purpose: it imports
nothing from the rest of the project (edit_core loads it lazily), so it keeps working while the rest of the `vfx` package is being built.

Time base of everything here = OUTPUT clip seconds on the 25 fps grid (same as edits.sfx).  Both blocks use the SAME diff model as edits.sfx:

    edits.beats = {"deleted": ["b3"], "items": [{"id": "b1", "t": 4.2, "end": 6.0, "role": "reveal", "intensity": 3, "src": "user"},
                                                {"id": "u1k2", "t": 12.0, "end": 13.1, "role": "kaget", "intensity": 2, "src": "user"}]}
    edits.vfx   = {"deleted": ["v2"], "items": [{"id": "v0", "t": 7.64, "preset": "impact_flash", "intensity": 3, "src": "user"},
                                                {"id": "u1k9", "t": 15.2, "preset": "comic_burst", "intensity": 2, "params": {"text": "BRAK!"}, "src": "refill"}]}

  * an item whose id is an auto id (`b<N>` of <slug>-beats.json, `v<N>` of <slug>-vfx.json) MOVES / changes that auto beat / effect (only the keys present replace
    the auto values);  ids starting with `u` are new items (beats need t + end + role, effects need t + preset);  `deleted` hides auto items;
  * src "user" (or no src) = pinned: the automatic selection and "Isi ulang" never touch it.  src "refill" = a suggestion of "Isi ulang SFX+VFX": not pinned,
    the next refill replaces it.

    validate_vfx(raw, ctx, rounded, errors)   -> clean {"deleted","items"} | {}      codes: vfx_bad_shape vfx_bad_id vfx_unknown_id vfx_duplicate_id vfx_too_many vfx_bad_time
    validate_beats(raw, ctx, rounded, errors) -> clean {"deleted","items"} | {}            vfx_missing_field vfx_unknown_preset vfx_bad_intensity vfx_bad_dur vfx_bad_text vfx_bad_src
                                                                                           beat_bad_shape beat_bad_id beat_unknown_id beat_duplicate_id beat_too_many beat_bad_time
    auto_items_for_dir(rdir) / auto_beats_for_dir(rdir)                                    beat_missing_field beat_bad_role beat_too_short beat_too_long beat_bad_intensity beat_bad_src
    effective(auto, vfx) / effective_beats(auto, beats)                    the final list the renderer / UI uses (auto minus deleted, with the moves, plus the new ones)
    changed_windows(auto, vfx)                                            [(t0, t1)] of every moved / added / deleted / re-intensified effect (what edit_render re-renders)
    locked_ranges(vfx)                                                    ranges the user owns (the QA fix loop must not move them)
    refill(...)                                                           "Isi ulang": the selector (vfx.select) on the effective beats, pinned items kept
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FPS = 25
FRAME = 1.0 / FPS
EPS = 1e-6
MAX_VFX_ITEMS = 24
MAX_BEAT_ITEMS = 60
DUR_MIN, DUR_MAX = 0.04, 8.0
BEAT_MIN_S, BEAT_MAX_S = 0.2, 15.0
END_MARGIN_S = 0.1                       # an effect must start at least this long before the end of the clip
BEAT_ROLES = ("hook", "setup", "build", "reveal", "punchline", "final_punchline", "kaget", "canggung", "fail", "emosional", "transisi")
SRC_VALUES = ("user", "refill")
USER_ID = re.compile(r"^u[A-Za-z0-9_-]{0,23}$")
AUTO_VFX_ID = re.compile(r"^v\d+$")
AUTO_BEAT_ID = re.compile(r"^b\d+$")
TEXT_RE = re.compile(r"^[^\W_](?:[^\W_]| (?=[^\W_?!.])|[?!.])*$")        # letters / digits / ? ! . and single inner spaces
TEXT_MAX = 12
PRESETS_DIR = HERE / "presets"

# Used only when vfx\presets\*.json is not there (yet): the 17 ids of the design (DESIGN_P3_P4 section 4) with their default duration.
FALLBACK_PRESETS = {"impact_flash": 0.32, "punch_in": 3.0, "freeze_desat": 0.8, "comic_burst": 0.8, "whip_zoom": 0.24, "speed_ramp": 0.48, "spotlight": 3.0, "word_slam": 0.22,
                    "camera_shake": 0.5, "rgb_glitch": 0.32, "slow_push": 4.0, "kinetic_keyword": 0.5, "shockwave": 0.5, "comic_speedlines": 1.0, "comic_halftone": 1.5,
                    "grade_film": 8.0, "light_leak": 2.0}


# ------------------------------------------------------------------ small helpers
def r25(t: float) -> float:
    return round(round(float(t) * FPS) / FPS, 2)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _err(errors: list, code: str, path: str, message: str) -> None:
    errors.append({"code": code, "path": path, "message": message})


def _intval(v) -> int | None:
    """1..3 integer (a float with an integer value is accepted), else None."""
    if isinstance(v, bool) or not _num(v) or v != int(v) or not 1 <= int(v) <= 3:
        return None
    return int(v)


class AttrDict(dict):
    """dict with attribute access: the selector (vfx.select) may read beats / scene either way."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None


# ------------------------------------------------------------------ presets (read from the JSON files: the contract of the design, no dependency on the engine modules)
_PRESET_CACHE: dict = {"stamp": None, "info": {}}


def preset_info() -> dict[str, dict]:
    """id -> {"duration_s", "weight", "flash", "category"} of vfx\\presets\\*.json (a broken file is skipped).  Falls back to FALLBACK_PRESETS when there is no preset file."""
    files = sorted(PRESETS_DIR.glob("*.json")) if PRESETS_DIR.is_dir() else []
    stamp = tuple((f.name, f.stat().st_mtime_ns) for f in files)
    if _PRESET_CACHE["stamp"] == stamp and stamp is not None:
        return _PRESET_CACHE["info"]
    info: dict[str, dict] = {}
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            pid = str(d.get("id") or f.stem)
            if pid != f.stem:
                continue
            info[pid] = {"duration_s": float(d.get("duration_s") or 1.0), "weight": d.get("weight"), "flash": bool(d.get("flash")), "category": d.get("category")}
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    if not info:
        info = {k: {"duration_s": v, "weight": None, "flash": k == "impact_flash", "category": None} for k, v in FALLBACK_PRESETS.items()}
    _PRESET_CACHE.update(stamp=stamp, info=info)
    return info


def preset_ids() -> set[str]:
    return set(preset_info())


def default_duration(preset: str | None) -> float:
    d = (preset_info().get(preset or "") or {}).get("duration_s")
    return float(d) if d else 1.0


# ------------------------------------------------------------------ validation
def _id_check(sid, auto_ids: set, auto_re, prefix: str, path: str, errors: list, bad_code: str, unknown_code: str, what: str) -> bool:
    if sid in auto_ids or USER_ID.match(sid):
        return True
    _err(errors, unknown_code if auto_re.match(sid) else bad_code, path + ".id",
         f"id {sid!r}: {what} baru harus berawalan 'u' (u1, u2, ...); id otomatis ({prefix}0, {prefix}1, ...) harus ada di klip ini")
    return False


def _deleted_list(raw: dict, auto_ids: set, key: str, code_prefix: str, errors: list) -> list[str]:
    out: list[str] = []
    for i, d in enumerate(raw.get("deleted") or []):
        p = f"{key}.deleted[{i}]"
        if not isinstance(d, str) or not d:
            _err(errors, f"{code_prefix}_bad_shape", p, "id harus string")
        elif d not in auto_ids:
            _err(errors, "vfx_unknown_id" if code_prefix == "vfx" else "beat_unknown_id", p, f"{d!r} bukan {'efek' if code_prefix == 'vfx' else 'beat'} otomatis klip ini")
        elif d not in out:
            out.append(d)
    return out


def _time(item: dict, k: str, path: str, code: str, rounded: list, errors: list, lo: float, hi: float, hi_inclusive: bool = True) -> float | None:
    v = item.get(k)
    if not _num(v):
        _err(errors, code, f"{path}.{k}", f"{k} harus angka detik")
        return None
    if v < lo - EPS or v > hi + EPS:
        _err(errors, code, f"{path}.{k}", f"{k}={v} di luar rentang klip ({lo:g}..{hi:g} dtk)")
        return None
    r = r25(max(lo, v))
    if r > hi + EPS:
        r = round(r - FRAME, 2)
    if abs(r - v) > 1e-6:
        rounded.append({"path": f"{path}.{k}", "from": v, "to": r})
    return r


def validate_vfx(raw, ctx: dict, rounded: list, errors: list) -> dict:
    """Normalise edits.vfx.  ctx: {"duration", "auto_vfx_ids": [...]} (+ optional "vfx_preset_ids" to override the preset list).  Returns {} when there is nothing."""
    if raw in (None, {}, []):
        return {}
    if not isinstance(raw, dict):
        _err(errors, "vfx_bad_shape", "vfx", "vfx harus object {deleted, items}")
        return {}
    dur = float(ctx["duration"])
    auto_ids = set(ctx.get("auto_vfx_ids") or [])
    presets = set(ctx["vfx_preset_ids"]) if ctx.get("vfx_preset_ids") is not None else preset_ids()
    deleted = _deleted_list(raw, auto_ids, "vfx", "vfx", errors)
    items_in = raw.get("items") or []
    if not isinstance(items_in, list):
        _err(errors, "vfx_bad_shape", "vfx.items", "items harus list")
        items_in = []
    if len(items_in) > MAX_VFX_ITEMS:
        _err(errors, "vfx_too_many", "vfx.items", f"maksimal {MAX_VFX_ITEMS} efek yang diubah / ditambah (ada {len(items_in)})")
        items_in = items_in[:MAX_VFX_ITEMS]
    items, seen = [], set()
    for i, it in enumerate(items_in):
        p = f"vfx.items[{i}]"
        if not isinstance(it, dict) or not isinstance(it.get("id"), str) or not it["id"]:
            _err(errors, "vfx_bad_id", p, "item butuh id (string)")
            continue
        sid = it["id"]
        if not _id_check(sid, auto_ids, AUTO_VFX_ID, "v", p, errors, "vfx_bad_id", "vfx_unknown_id", "efek"):
            continue
        if sid in seen:
            _err(errors, "vfx_duplicate_id", p + ".id", f"id efek ganda: {sid}")
            continue
        seen.add(sid)
        is_auto = sid in auto_ids
        clean: dict = {"id": sid}
        ok = True
        if "t" in it or not is_auto:
            if "t" not in it:
                _err(errors, "vfx_missing_field", p + ".t", "efek baru butuh t (detik)")
                continue
            t = _time(it, "t", p, "vfx_bad_time", rounded, errors, 0.0, max(0.0, dur - END_MARGIN_S))
            if t is None:
                continue
            clean["t"] = t
        if "preset" in it or not is_auto:
            pr = it.get("preset")
            if pr is None:
                _err(errors, "vfx_missing_field", p + ".preset", "efek baru butuh preset")
                continue
            if not isinstance(pr, str) or pr not in presets:
                _err(errors, "vfx_unknown_preset", p + ".preset", f"preset {pr!r} tidak ada (GET /api/vfx/presets)")
                continue
            clean["preset"] = pr
        if it.get("intensity") is not None:
            iv = _intval(it["intensity"])
            if iv is None:
                _err(errors, "vfx_bad_intensity", p + ".intensity", "intensity harus bilangan bulat 1, 2, atau 3")
                continue
            clean["intensity"] = iv
        if it.get("dur") is not None:
            dv = it["dur"]
            if not _num(dv) or dv < DUR_MIN - EPS or dv > DUR_MAX + EPS:
                _err(errors, "vfx_bad_dur", p + ".dur", f"dur harus antara {DUR_MIN:g} dan {DUR_MAX:g} detik")
                continue
            r = min(DUR_MAX, max(DUR_MIN, round(max(1, round(float(dv) * FPS)) / FPS, 2)))
            if abs(r - dv) > 1e-6:
                rounded.append({"path": p + ".dur", "from": dv, "to": r})
            clean["dur"] = r
        if it.get("beat_id") is not None:
            if not isinstance(it["beat_id"], str) or not it["beat_id"] or len(it["beat_id"]) > 32:
                _err(errors, "vfx_bad_id", p + ".beat_id", "beat_id harus string (id beat)")
                continue
            clean["beat_id"] = it["beat_id"]
        if it.get("params") is not None:
            prm = it["params"]
            if not isinstance(prm, dict):
                _err(errors, "vfx_bad_shape", p + ".params", "params harus object")
                continue
            cp: dict = {}
            for k in ("anchor", "mood"):
                if prm.get(k) not in (None, ""):
                    if not isinstance(prm[k], str):
                        _err(errors, "vfx_bad_shape", f"{p}.params.{k}", f"{k} harus teks")
                        ok = False
                        break
                    cp[k] = prm[k]
            if not ok:
                continue
            if prm.get("text") not in (None, ""):
                txt = prm["text"]
                if not isinstance(txt, str) or len(txt.strip()) > TEXT_MAX or not TEXT_RE.match(txt.strip()):
                    _err(errors, "vfx_bad_text", p + ".params.text", f"teks efek hanya huruf, angka, ? ! . dan maksimal {TEXT_MAX} karakter")
                    continue
                cp["text"] = txt.strip()
            if cp:
                clean["params"] = cp
        if it.get("src") is not None:
            if it["src"] not in SRC_VALUES:
                _err(errors, "vfx_bad_src", p + ".src", f"src harus {' atau '.join(SRC_VALUES)}")
                continue
            clean["src"] = it["src"]
        items.append(clean)
    items = [x for x in items if x["id"] not in deleted]              # deleting wins over a stale move of the same effect
    out: dict = {}
    if deleted or items:
        out = {"deleted": deleted, "items": items}
    return out


def validate_beats(raw, ctx: dict, rounded: list, errors: list) -> dict:
    """Normalise edits.beats.  ctx: {"duration", "auto_beat_ids": [...]} (+ optional "auto_beat_map": {id: beat} to check a partial move of an auto beat)."""
    if raw in (None, {}, []):
        return {}
    if not isinstance(raw, dict):
        _err(errors, "beat_bad_shape", "beats", "beats harus object {deleted, items}")
        return {}
    dur = float(ctx["duration"])
    auto_ids = set(ctx.get("auto_beat_ids") or [])
    amap = ctx.get("auto_beat_map") or {}
    deleted = _deleted_list(raw, auto_ids, "beats", "beat", errors)
    items_in = raw.get("items") or []
    if not isinstance(items_in, list):
        _err(errors, "beat_bad_shape", "beats.items", "items harus list")
        items_in = []
    if len(items_in) > MAX_BEAT_ITEMS:
        _err(errors, "beat_too_many", "beats.items", f"maksimal {MAX_BEAT_ITEMS} beat yang diubah / ditambah (ada {len(items_in)})")
        items_in = items_in[:MAX_BEAT_ITEMS]
    items, seen = [], set()
    for i, it in enumerate(items_in):
        p = f"beats.items[{i}]"
        if not isinstance(it, dict) or not isinstance(it.get("id"), str) or not it["id"]:
            _err(errors, "beat_bad_id", p, "item butuh id (string)")
            continue
        sid = it["id"]
        if not _id_check(sid, auto_ids, AUTO_BEAT_ID, "b", p, errors, "beat_bad_id", "beat_unknown_id", "beat"):
            continue
        if sid in seen:
            _err(errors, "beat_duplicate_id", p + ".id", f"id beat ganda: {sid}")
            continue
        seen.add(sid)
        is_auto = sid in auto_ids
        clean: dict = {"id": sid}
        if not is_auto:
            miss = [k for k in ("t", "end", "role") if k not in it]
            if miss:
                _err(errors, "beat_missing_field", p, f"beat baru butuh {', '.join(miss)}")
                continue
        t = e = None
        if "t" in it:
            t = _time(it, "t", p, "beat_bad_time", rounded, errors, 0.0, max(0.0, dur - FRAME))
            if t is None:
                continue
            clean["t"] = t
        if "end" in it:
            e = _time(it, "end", p, "beat_bad_time", rounded, errors, 0.0, dur)
            if e is None:
                continue
            clean["end"] = e
        base = amap.get(sid) or {}
        t_eff = t if t is not None else (float(base["t"]) if _num(base.get("t")) else None)
        e_eff = e if e is not None else (float(base["end"]) if _num(base.get("end")) else None)
        if t is not None and e is None and e_eff is not None and _num(base.get("t")):
            e_eff = e_eff + (t - float(base["t"]))                    # a move with t only shifts the whole beat (same as effective_beats)
        if t_eff is not None and e_eff is not None:
            if e_eff > dur + EPS:
                _err(errors, "beat_bad_time", p + ".end", f"beat melewati akhir klip (end={e_eff:g} > {dur:g} dtk)")
                continue
            if e_eff - t_eff < BEAT_MIN_S - EPS:
                _err(errors, "beat_too_short", p, f"beat minimal {BEAT_MIN_S:g} detik (sekarang {e_eff - t_eff:.2f})")
                continue
            if e_eff - t_eff > BEAT_MAX_S + EPS:
                _err(errors, "beat_too_long", p, f"beat maksimal {BEAT_MAX_S:g} detik (sekarang {e_eff - t_eff:.2f})")
                continue
        if "role" in it:
            if it["role"] not in BEAT_ROLES:
                _err(errors, "beat_bad_role", p + ".role", f"role {it['role']!r} tidak dikenal (yang boleh: {', '.join(BEAT_ROLES)})")
                continue
            clean["role"] = it["role"]
        if it.get("intensity") is not None:
            iv = _intval(it["intensity"])
            if iv is None:
                _err(errors, "beat_bad_intensity", p + ".intensity", "intensity harus bilangan bulat 1, 2, atau 3")
                continue
            clean["intensity"] = iv
        if it.get("words") is not None:
            if not isinstance(it["words"], str):
                _err(errors, "beat_bad_shape", p + ".words", "words harus teks")
                continue
            w = " ".join(it["words"].split())[:200]
            if w:
                clean["words"] = w
        if it.get("src") is not None:
            if it["src"] not in SRC_VALUES:
                _err(errors, "beat_bad_src", p + ".src", f"src harus {' atau '.join(SRC_VALUES)}")
                continue
            clean["src"] = it["src"]
        items.append(clean)
    items = [x for x in items if x["id"] not in deleted]
    out: dict = {}
    if deleted or items:
        out = {"deleted": deleted, "items": items}
    return out


# ------------------------------------------------------------------ auto data from the render directory (sidecars written by pipeline.py)
def find_sidecar(rdir, suffix: str) -> Path | None:
    d = Path(rdir)
    exact = d / f"{d.name}-{suffix}.json"
    if exact.is_file():
        return exact
    c = sorted(d.glob(f"*-{suffix}.json"))
    return c[0] if c else None


def _read(p: Path | None):
    if p is None:
        return None
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sidecar(rdir) -> dict:
    """<slug>-vfx.json as a dict ({} when the render has none: an older render)."""
    d = _read(find_sidecar(rdir, "vfx"))
    return d if isinstance(d, dict) else {}


def auto_items_for_dir(rdir) -> list[dict]:
    """The effects the render placed, as the editor sees them: [{id 'v0'.., t, end, dur, preset, intensity, beat_id, beat_role, weight, flash, pinned, params, auto: True}].
    `pinned` = the plan pinned it (a user effect of an earlier render).  Empty list = no sidecar."""
    out = []
    for i, it in enumerate(sidecar(rdir).get("items") or []):
        if not isinstance(it, dict) or not _num(it.get("t")) or not it.get("preset"):
            continue
        t = r25(it["t"])
        end = r25(it["end"]) if _num(it.get("end")) else (round(float(it["f1"]) / FPS, 2) if _num(it.get("f1")) else round(t + default_duration(it["preset"]), 2))
        out.append({"id": str(it.get("id") or f"v{i}"), "t": t, "end": end, "dur": round(max(FRAME, end - t), 2), "preset": str(it["preset"]),
                    "intensity": _intval(it.get("intensity")) or 2, "beat_id": it.get("beat_id"), "beat_role": it.get("beat_role"), "weight": it.get("weight"),
                    "flash": bool(it.get("flash")), "pinned": bool(it.get("pinned")), "params": dict(it.get("params") or {}), "auto": True})
    return out


def auto_beats_for_dir(rdir) -> list[dict]:
    """The beat sheet of the render (output seconds): [{id 'b0'.., t, end, role, intensity, words, speaker, src, auto: True}]."""
    d = _read(find_sidecar(rdir, "beats"))
    if isinstance(d, dict):
        d = d.get("beats")
    out = []
    for i, b in enumerate(d if isinstance(d, list) else []):
        if not isinstance(b, dict) or not _num(b.get("t")) or not _num(b.get("end")) or b.get("role") not in BEAT_ROLES:
            continue
        out.append({"id": str(b.get("id") or f"b{i}"), "t": r25(b["t"]), "end": r25(b["end"]), "role": b["role"], "intensity": _intval(b.get("intensity")) or 2,
                    "words": str(b.get("words") or ""), "speaker": b.get("speaker"), "src": b.get("src") or "director", "auto": True})
    return out


def scene_for_dir(rdir) -> dict:
    """What the editor needs to warn about a VFX (captions / face boxes / title zone / speech): the `scene` of the sidecar, reduced."""
    sc = sidecar(rdir).get("scene") or {}
    return {k: sc.get(k) for k in ("captions", "piece_geo", "title_zone", "speech") if k in sc} if isinstance(sc, dict) else {}


def pack_for_dir(rdir) -> dict | None:
    p = sidecar(rdir).get("pack")
    return p if isinstance(p, dict) else None


# ------------------------------------------------------------------ merge
def _frames(t: float, end: float) -> tuple[int, int]:
    f0 = int(round(t * FPS))
    return f0, max(f0 + 1, int(round(end * FPS)))


def effective(auto: list[dict], vfx: dict | None) -> list[dict]:
    """Final effect list: auto minus `deleted`, moved / changed by the items, plus the new items, sorted by t.  Each: {id, t, end, dur, f0, f1, preset, intensity, params,
    beat_id, beat_role, auto, pinned, edited, refill, src?}.  An item the user touched is pinned unless it is a refill suggestion."""
    vfx = vfx or {}
    deleted = set(vfx.get("deleted") or [])
    items = {x["id"]: x for x in (vfx.get("items") or [])}
    auto_ids = {a["id"] for a in auto}
    out = []
    for a in auto:
        if a["id"] in deleted:
            continue
        ev = {"id": a["id"], "t": a["t"], "preset": a["preset"], "intensity": a.get("intensity") or 2, "params": dict(a.get("params") or {}), "beat_id": a.get("beat_id"),
              "beat_role": a.get("beat_role"), "auto": True, "pinned": bool(a.get("pinned")), "edited": False, "refill": False,
              "dur": a.get("dur") if a.get("dur") else max(FRAME, round(float(a.get("end", a["t"] + 1.0)) - a["t"], 2)), "weight": a.get("weight"), "flash": bool(a.get("flash"))}
        it = items.get(a["id"])
        if it:
            for k in ("t", "preset", "intensity", "dur", "beat_id"):
                if k in it:
                    ev[k] = it[k]
            if "params" in it:
                ev["params"] = dict(it["params"])
            if "preset" in it and it["preset"] != a["preset"] and "dur" not in it:
                ev["dur"] = default_duration(it["preset"])
            if "src" in it:
                ev["src"] = it["src"]
            ev["refill"] = it.get("src") == "refill"
            ev["pinned"], ev["edited"] = not ev["refill"], True
        out.append(ev)
    for sid, it in items.items():
        if sid in auto_ids or sid in deleted or "t" not in it or "preset" not in it:
            continue
        refill = it.get("src") == "refill"
        out.append({"id": sid, "t": it["t"], "preset": it["preset"], "intensity": it.get("intensity") or 2, "params": dict(it.get("params") or {}), "beat_id": it.get("beat_id"),
                    "beat_role": None, "auto": False, "pinned": not refill, "edited": True, "refill": refill, "src": it.get("src"),
                    "dur": it.get("dur") or default_duration(it["preset"]), "weight": (preset_info().get(it["preset"]) or {}).get("weight"),
                    "flash": bool((preset_info().get(it["preset"]) or {}).get("flash"))})
    for ev in out:
        ev["end"] = round(ev["t"] + ev["dur"], 2)
        ev["f0"], ev["f1"] = _frames(ev["t"], ev["end"])
    out.sort(key=lambda e: (e["t"], e["id"]))
    return out


def effective_beats(auto: list[dict], beats: dict | None) -> list[dict]:
    """Final beat sheet: auto minus `deleted`, with the moves, plus the new beats.  A move that carries t but no end shifts the whole beat.  Each: {id, t, end, role,
    intensity, words, speaker, auto, pinned, edited, refill}."""
    beats = beats or {}
    deleted = set(beats.get("deleted") or [])
    items = {x["id"]: x for x in (beats.get("items") or [])}
    auto_ids = {a["id"] for a in auto}
    out = []
    for a in auto:
        if a["id"] in deleted:
            continue
        b = {"id": a["id"], "t": a["t"], "end": a["end"], "role": a["role"], "intensity": a.get("intensity") or 2, "words": a.get("words") or "", "speaker": a.get("speaker"),
             "auto": True, "pinned": False, "edited": False, "refill": False}
        it = items.get(a["id"])
        if it:
            if "t" in it and "end" not in it:
                b["end"] = round(a["end"] + (it["t"] - a["t"]), 2)
            for k in ("t", "end", "role", "intensity", "words"):
                if k in it:
                    b[k] = it[k]
            b["refill"] = it.get("src") == "refill"
            b["pinned"], b["edited"] = not b["refill"], True
        out.append(b)
    for sid, it in items.items():
        if sid in auto_ids or sid in deleted or not all(k in it for k in ("t", "end", "role")):
            continue
        refill = it.get("src") == "refill"
        out.append({"id": sid, "t": it["t"], "end": it["end"], "role": it["role"], "intensity": it.get("intensity") or 2, "words": it.get("words") or "", "speaker": None,
                    "auto": False, "pinned": not refill, "edited": True, "refill": refill})
    out.sort(key=lambda b: (b["t"], b["id"]))
    return out


def changed_windows(auto: list[dict], vfx: dict | None) -> list[tuple[float, float]]:
    """[(t0, t1)] of every effect the user moved, re-set, added or deleted: the old window of a moved / deleted auto effect and the new window of a moved / added one.
    An auto effect the draft does not mention (or mentions with its own values) is not in the list, so an untouched clip re-renders identically."""
    vfx = vfx or {}
    by_auto = {a["id"]: a for a in auto}
    eff = {e["id"]: e for e in effective(auto, vfx)}
    out: list[tuple[float, float]] = []
    for d in vfx.get("deleted") or []:
        a = by_auto.get(d)
        if a:
            out.append((a["t"], round(a["t"] + a["dur"], 2)))
    for it in vfx.get("items") or []:
        sid = it["id"]
        e = eff.get(sid)
        if e is None:
            continue
        a = by_auto.get(sid)
        if a is not None:
            same = (abs(e["t"] - a["t"]) < EPS and e["preset"] == a["preset"] and e["intensity"] == (a.get("intensity") or 2) and abs(e["dur"] - a["dur"]) < EPS
                    and (e.get("params") or {}) == (a.get("params") or {}))
            if same:
                continue
            out.append((a["t"], round(a["t"] + a["dur"], 2)))
        out.append((e["t"], e["end"]))
    return sorted(out)


def is_empty(block) -> bool:
    return not (isinstance(block, dict) and (block.get("deleted") or block.get("items")))


def locked_ranges(vfx: dict | None) -> list[tuple[float, float]]:
    """Ranges the user owns (items with src user / no src): the QA fix loop must not move anything inside them."""
    out = []
    for it in (vfx or {}).get("items") or []:
        if it.get("src") == "refill" or not _num(it.get("t")):
            continue
        out.append((it["t"], round(it["t"] + (it.get("dur") or default_duration(it.get("preset"))), 2)))
    return out


# ------------------------------------------------------------------ refill ("Isi ulang SFX+VFX dari beat")
class VfxUnavailable(RuntimeError):
    """vfx.select / the preset files are not installed (yet): the endpoint answers 501 vfx_unavailable instead of guessing."""


SCENE_DEFAULTS = {"out_total": 0.0, "offset": 0.0, "cut_times": [], "same_cuts": [], "real_cuts": [], "speech": [], "piece_geo": [], "captions": [], "title_zone": None,
                  "legacy_zooms": [], "legacy_zoom_starts": [], "sfx_events": []}


def scene_view(side_scene: dict | None, out_total: float, sfx_events: list | None = None) -> AttrDict:
    """The sidecar `scene` completed with the defaults vfx.select reads (attribute AND key access)."""
    sc = AttrDict({k: (list(v) if isinstance(v, list) else v) for k, v in SCENE_DEFAULTS.items()})
    sc.update({k: v for k, v in (side_scene or {}).items() if v is not None})
    sc["out_total"] = float(sc.get("out_total") or out_total)
    if sfx_events is not None:
        sc["sfx_events"] = [{"t": e["t"], "kind": e.get("role")} for e in sfx_events]
    return sc


def _resolve_selector(template: str | None):
    """-> (select(beats, pack, presets, pinned, scene), presets) from the vfx package (design section 5/6.2).  Raises VfxUnavailable."""
    try:
        import vfx as V
        from vfx import select as S
        presets = V.load_presets(template) if hasattr(V, "load_presets") else None
        if presets is None or not hasattr(S, "select"):
            raise AttributeError("vfx.select / load_presets missing")
        return S.select, presets
    except Exception as exc:  # noqa: BLE001 - the engineer's modules may not exist yet or may not import
        raise VfxUnavailable(f"mesin VFX belum terpasang ({type(exc).__name__}: {exc})") from None


def _g(o, *keys, default=None):
    for k in keys:
        if isinstance(o, dict):
            if k in o and o[k] is not None:
                return o[k]
        elif getattr(o, k, None) is not None:
            return getattr(o, k)
    return default


def _norm_selected(res) -> tuple[list[dict], list[dict], list[dict]]:
    """The selector's answer (object or dict, items as objects or dicts) -> (items [{t, end, preset, intensity, params, beat_id, beat_role}], rejected, pairs)."""
    items = []
    for x in _g(res, "items", default=[]) or []:
        t = _g(x, "t0", "t")
        end = _g(x, "t1", "end")
        if t is None:
            continue
        items.append({"t": float(t), "end": None if end is None else float(end), "preset": str(_g(x, "preset")), "intensity": _intval(_g(x, "intensity")) or 2,
                      "params": dict(_g(x, "params", default={}) or {}), "beat_id": _g(x, "beat_id"), "beat_role": _g(x, "beat_role"), "pinned": bool(_g(x, "pinned", default=False))})
    rej = [dict(r) if isinstance(r, dict) else {"why": str(r)} for r in (_g(res, "rejected", default=[]) or [])]
    pairs = [dict(p) if isinstance(p, dict) else {} for p in (_g(res, "pairs", default=[]) or [])]
    return items, rej, pairs


def refill(auto_beats: list[dict], auto_vfx: list[dict], edits: dict | None, side: dict, *, duration: float, template: str | None = None, selector=None, presets=None,
           auto_sfx: list[dict] | None = None) -> dict:
    """"Isi ulang": run the VFX selector on the EFFECTIVE beats (auto + the user's beat edits), pinned effects kept.
    pinned = the user's effects (src user / no src) + auto effects the plan pinned that the user did not delete.  `selector(beats, pack, presets, pinned, scene)` is
    vfx.select.select (injected in tests).  Returns {"vfx": {"deleted": [...], "items": [... src "refill"]}, "rejected": [...], "pairs": [{t, kind, vfx}], "beats": n}.
    Auto effects are only replaced when the selector suggests at least one new effect (nothing to suggest = nothing is deleted).  Ids of the new items: ur1, ur2, ...
    (never one the draft already uses).  Raises VfxUnavailable when there is no selector."""
    edits = edits or {}
    vfx_d = edits.get("vfx") or {}
    beats = effective_beats(auto_beats, edits.get("beats"))
    eff = effective(auto_vfx, vfx_d)
    pinned = [e for e in eff if e["pinned"]]
    if not beats:
        return {"vfx": {"deleted": [], "items": []}, "rejected": [], "pairs": [], "beats": 0, "kept_pinned": len(pinned)}
    if selector is None:
        selector, presets = _resolve_selector(template)
    pack = side.get("pack") or {}
    scene = scene_view(side.get("scene"), duration, auto_sfx)
    pin_in = [AttrDict({"t": e["t"], "end": e["end"], "preset": e["preset"], "intensity": e["intensity"], "params": e["params"], "beat_role": e.get("beat_role"),
                        "beat_id": e.get("beat_id"), "pinned": True, "id": e["id"]}) for e in pinned]
    res = selector([AttrDict(b) for b in beats], AttrDict(pack), presets, pin_in, scene)
    items, rejected, pairs = _norm_selected(res)
    used = {x["id"] for x in (vfx_d.get("items") or [])} | {a["id"] for a in auto_vfx}
    new_items, n = [], 0
    pinned_ids = {e["id"] for e in pinned}
    for it in sorted(items, key=lambda x: x["t"]):
        if it["pinned"]:                                              # the selector echoes the pinned items it was given: they stay as they are
            continue
        if not (0.0 <= it["t"] <= max(0.0, duration - END_MARGIN_S)):
            rejected.append({"preset": it["preset"], "why": "di luar klip"})
            continue
        n += 1
        while f"ur{n}" in used:
            n += 1
        used.add(f"ur{n}")
        end = it["end"] if it["end"] is not None and it["end"] > it["t"] else it["t"] + default_duration(it["preset"])
        d = min(DUR_MAX, max(DUR_MIN, round(max(1, round((end - it["t"]) * FPS)) / FPS, 2)))
        ni = {"id": f"ur{n}", "t": r25(it["t"]), "preset": it["preset"], "intensity": it["intensity"], "dur": d, "src": "refill"}
        if it.get("beat_id"):
            ni["beat_id"] = str(it["beat_id"])
        prm = {k: v for k, v in (it.get("params") or {}).items() if k in ("anchor", "text", "mood") and isinstance(v, str) and v}
        if prm:
            ni["params"] = prm
        new_items.append(ni)
    deleted = [a["id"] for a in auto_vfx if a["id"] not in pinned_ids and a["id"] not in set(vfx_d.get("deleted") or [])] if new_items else []
    return {"vfx": {"deleted": deleted, "items": new_items[:MAX_VFX_ITEMS]}, "rejected": rejected, "pairs": pairs, "beats": len(beats), "kept_pinned": len(pinned)}
