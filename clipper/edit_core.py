"""edit_core: the data layer of "Edit Video".  Pure functions + small file helpers, no Flask, no models.

Layering (top wins):  default < template < source hints < candidate["v2"] < user_edits.   The user's edit is the LAST layer; the Director,
the AI proofread and the QA fix loop never overwrite it (locked captions / framing, see `locked_*` and `qa_fix_allowed`).

    r25(t)                              round to the 25 fps grid (multiples of 0.04 s)
    validate_edits(edits, ctx)          -> (clean_edits, rounded[], errors[])   server-side validation + 25 fps rounding
    merge_framing(auto, user, dur)      -> blocks [{"s","e","target","zoom","auto"}]  (user ranges replace the auto ones, frame exact)
    redistribute_words(words, s, e)     -> word timings split proportionally to character length inside s..e
    merge_captions(auto, edits)         -> captions [{"id","s","e","pid","words":[{"w","s","e","kw"}],"locked","deleted"?}]
    effective(auto, edits)              -> everything the renderer needs (framing, captions, people, turns, trim) in ONE dict
    follow_range(auto, edits, s, e, cfg)-> framing blocks for s..e from the speakers (with speaker_fixes applied)
    locked_ranges(edits) / qa_fix_allowed(range, locked) / proof_skip(words, locked)   rules for caption_proof and the QA fix loop
Edits JSON (diff against auto) is exactly the spec:
    {"framing":[{"s","e","target"}], "captions":[{"id","s","e","pid","words":[{"w","kw"}],"deleted"}], "people":[{"pid","name"}],
     "speaker_fixes":[{"s","e","pid"}], "trim":{"in":null,"out":null}}
plus the diff blocks "sfx" (sfx_edit.py), "vfx" and "beats" (vfx/edit.py, P3 D): {"deleted": [auto ids], "items": [{"id", ...}]}, stored only when not empty.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
from pathlib import Path

import edit_schema as SCH
import framing_policy as FP

FPS = 25
FRAME = 1.0 / FPS
EPS = 1e-6
MAX_GRID = 6
TARGET_TYPES = ("face", "duo", "grid", "wide", "manual")
HOOK_MAX = 60                                       # characters of the on-video title (edits.hook.text)
CAPTION_TS_SRC = ("aligned_w2v", "whisper_dtw", "user_aligned", "user_unaligned", "user_timed")
EMPTY_EDITS = {"framing": [], "captions": [], "people": [], "speaker_fixes": [], "trim": {"in": None, "out": None}}
EDIT_KEYS = SCH.edit_keys()                          # keys a draft may carry = definitions.edits.properties of edit_schema.json (the ONE contract; "sfx" / "vfx" / "beats" and FUTURE_KEYS are only stored when not empty, so older versions compare equal)
DIFF_KEYS = ("sfx", "vfx", "beats")                  # {"deleted": [...], "items": [...]} diff blocks with their own validators (sfx_edit / vfx.edit)
FUTURE_KEYS = tuple(k for k in EDIT_KEYS if k not in EMPTY_EDITS and k not in DIFF_KEYS)   # texts, track_fixes, commentary: typed by the schema, stored verbatim until their engineer adds a normaliser here
_VE_MOD = None


def vfx_edit():
    """vfx\\edit.py (validators + merge of edits.vfx / edits.beats).  Loaded by file when the `vfx` package does not import (it is built by another engineer: a half-built
    package must never break the draft contract)."""
    global _VE_MOD
    if _VE_MOD is None:
        try:
            from vfx import edit as m
        except Exception:  # noqa: BLE001
            spec = importlib.util.spec_from_file_location("vfx_edit_standalone", Path(__file__).resolve().parent / "vfx" / "edit.py")
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
        _VE_MOD = m
    return _VE_MOD


class EditError(Exception):
    def __init__(self, errors: list[dict]):
        super().__init__(errors[0]["message"] if errors else "invalid edit")
        self.errors = errors


# ------------------------------------------------------------------ 25 fps grid
def r25(t: float) -> float:
    """Nearest frame on the 25 fps grid, as a clean 2-decimal number (0.04 s steps)."""
    return round(round(float(t) * FPS) / FPS, 2)


def frames(t: float) -> int:
    return int(round(float(t) * FPS))


def default_edits() -> dict:
    return copy.deepcopy(EMPTY_EDITS)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ------------------------------------------------------------------ validation
def _err(errors, code, path, message):
    errors.append({"code": code, "path": path, "message": message})


def _round_time(obj: dict, key: str, path: str, rounded: list, errors: list, duration: float) -> float | None:
    v = obj.get(key)
    if not _num(v):
        _err(errors, "bad_time", f"{path}.{key}", f"{key} harus angka detik")
        return None
    if v < -EPS or v > duration + FRAME / 2 + EPS:
        _err(errors, "out_of_range", f"{path}.{key}", f"{key}={v} di luar durasi klip (0..{duration:g} dtk)")
        return None
    r = min(r25(max(0.0, v)), r25(duration))
    if abs(r - v) > 1e-6:
        rounded.append({"path": f"{path}.{key}", "from": v, "to": r})
    obj[key] = r
    return r


def _check_target(t, path: str, ctx: dict, errors: list) -> dict | None:
    if not isinstance(t, dict) or t.get("type") not in TARGET_TYPES:
        _err(errors, "bad_target", path, f"target.type harus salah satu dari {list(TARGET_TYPES)}")
        return None
    typ = t["type"]
    pids = set(ctx.get("pids") or [])
    vis = set(ctx["visual_pids"]) if ctx.get("visual_pids") is not None else None
    if typ == "face":
        pid = t.get("pid")
        if pid not in pids:
            _err(errors, "unknown_pid", path + ".pid", f"pid {pid!r} tidak ada di klip ini")
            return None
        if vis is not None and pid not in vis:
            _err(errors, "no_visual", path + ".pid", f"{pid} tidak punya wajah/avatar di layar (visual: null); pakai wide atau kotak manual")
            return None
        return {"type": "face", "pid": pid}
    if typ in ("duo", "grid"):
        pl = t.get("pids")
        if not isinstance(pl, list) or not all(isinstance(x, str) for x in pl):
            _err(errors, "bad_target", path + ".pids", "pids harus list pid")
            return None
        ded = list(dict.fromkeys(pl))
        for x in ded:
            if x not in pids:
                _err(errors, "unknown_pid", path + ".pids", f"pid {x!r} tidak ada di klip ini")
                return None
        if typ == "duo":
            if len(ded) != 2 or len(pl) != 2:
                _err(errors, "duo_needs_two", path + ".pids", "duo harus tepat 2 orang berbeda")
                return None
            if vis is not None and any(x not in vis for x in ded):
                _err(errors, "no_visual", path + ".pids", "salah satu orang di duo tidak punya wajah/avatar di layar")
                return None
            return FP.duo(ded)
        if len(ded) < 2:
            _err(errors, "grid_needs_people", path + ".pids", "grid minimal 2 orang")
            return None
        if len(ded) > MAX_GRID:
            _err(errors, "grid_too_big", path + ".pids", f"grid maksimal {MAX_GRID} orang (lebih dari itu pakai wide)")
            return None
        return FP.grid(ded)
    if typ == "manual":
        box = t.get("box")
        if not (isinstance(box, list) and len(box) == 4 and all(_num(x) for x in box)):
            _err(errors, "bad_target", path + ".box", "box harus [x, y, w, h] angka")
            return None
        x, y, w, h = [float(v) for v in box]
        W, H = ctx.get("src_w"), ctx.get("src_h")
        if w <= 4 or h <= 4 or x < -EPS or y < -EPS or (W and x + w > W + 1) or (H and y + h > H + 1):
            _err(errors, "bad_box", path + ".box", "kotak manual di luar frame sumber atau terlalu kecil")
            return None
        return {"type": "manual", "box": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)]}
    return {"type": "wide"}


def validate_edits(edits: dict | None, ctx: dict) -> tuple[dict, list[dict], list[dict]]:
    """Validate + normalise user edits against the clip.
    ctx: {"duration": float, "pids": [...], "visual_pids": [pids that have a face/avatar track], "auto_caption_ids": [...], "src_w","src_h"}
    Returns (clean_edits, rounded, errors). `rounded` lists every time moved to the 25 fps grid: [{"path","from","to"}] (sent back to the UI).
    Checks: range outside duration, e <= s, caption overlap, unknown pid, duo != 2 people, grid > 6, overlapping framing/speaker_fixes."""
    errors: list[dict] = []
    rounded: list[dict] = []
    dur = float(ctx["duration"])
    src = copy.deepcopy(edits) if isinstance(edits, dict) else {}
    out = default_edits()
    pids = set(ctx.get("pids") or [])

    def rng(item, path):
        if not isinstance(item, dict):
            _err(errors, "bad_shape", path, "harus object")
            return None
        s = _round_time(item, "s", path, rounded, errors, dur)
        e = _round_time(item, "e", path, rounded, errors, dur)
        if s is None or e is None:
            return None
        if e - s < FRAME - EPS:
            _err(errors, "empty_range", path, f"rentang kosong atau terbalik (e={e} <= s={s}); minimal 1 frame (0,04 dtk)")
            return None
        return s, e

    # track_fixes (P1, track_fixes.py): validated FIRST, because everything after it (people[].track_id, framing targets) must see the post-fix ids and the extra people
    # (add_person makes pid x<track_id>).  The effective ids replace ctx["track_ids"] / ["pids"] / ["visual_pids"] below.
    if "track_fixes" in src and src["track_fixes"] not in (None, [], {}):
        import track_fixes as TF
        fixes = TF.normalize_fixes(src["track_fixes"], ctx.get("tracks") or [], ctx.get("people_state") or [], ctx.get("seeded"), dur,
                                   (ctx.get("src_w"), ctx.get("src_h")), rounded, errors)
        if fixes and not errors:
            out["track_fixes"] = fixes
            eff = TF.apply_fixes(ctx.get("tracks") or [], ctx.get("people_state") or [], fixes, ctx.get("seeded"))
            ctx = {**ctx, "track_ids": [t["track_id"] for t in eff["tracks"]], "pids": sorted(set(ctx.get("pids") or []) | {p["pid"] for p in eff["people"]}),
                   "visual_pids": sorted(p["pid"] for p in eff["people"] if p.get("visual") not in (None, "null", ""))}
            pids = set(ctx["pids"])

    # people: rename, and (when the analysis left a person without a face) assign a track: {"pid","name"?,"track_id"?,"visual"?}
    ppl = []
    track_ids = set(ctx["track_ids"]) if ctx.get("track_ids") is not None else None
    extra_visual: set[str] = set()
    for i, pe in enumerate(src.get("people") or []):
        p = f"people[{i}]"
        if not isinstance(pe, dict) or pe.get("pid") not in pids:
            _err(errors, "unknown_pid", p + ".pid", f"pid {pe.get('pid') if isinstance(pe, dict) else pe!r} tidak ada di klip ini")
            continue
        item = {"pid": pe["pid"]}
        if "name" in pe or "track_id" not in pe:
            name = str(pe.get("name") or "").strip()
            if not name or len(name) > 40:
                _err(errors, "bad_name", p + ".name", "nama 1-40 karakter")
                continue
            item["name"] = name
        if pe.get("save_to_registry"):
            item["save_to_registry"] = True
        if pe.get("track_id") is not None:
            tid = pe["track_id"]
            if not isinstance(tid, int) or isinstance(tid, bool) or (track_ids is not None and tid not in track_ids):
                _err(errors, "unknown_track", p + ".track_id", f"track_id {tid!r} tidak ada di klip ini")
                continue
            item["track_id"] = tid
            vis_kind = pe.get("visual") if pe.get("visual") in ("face", "avatar", "tile") else "face"
            item["visual"] = vis_kind
            extra_visual.add(pe["pid"])
        elif "visual" in pe and pe["visual"] in (None, "null"):
            item["visual"] = None
        ppl.append(item)
    out["people"] = ppl
    if extra_visual and ctx.get("visual_pids") is not None:
        ctx = {**ctx, "visual_pids": sorted(set(ctx["visual_pids"]) | extra_visual)}

    # framing
    fr = []
    for i, f in enumerate(src.get("framing") or []):
        p = f"framing[{i}]"
        r = rng(f, p)
        tgt = _check_target(f.get("target") if isinstance(f, dict) else None, p + ".target", ctx, errors)
        if r and tgt:
            block = {"s": r[0], "e": r[1], "target": tgt}
            if isinstance(f, dict) and f.get("force") is True:
                block["force"] = True
            fr.append(block)
    fr.sort(key=lambda x: x["s"])
    for a, b in zip(fr, fr[1:]):
        if b["s"] < a["e"] - EPS:
            _err(errors, "framing_overlap", "framing", f"blok framing tumpang tindih ({a['s']}-{a['e']} dan {b['s']}-{b['e']})")
    out["framing"] = fr

    # speaker fixes
    fx = []
    for i, f in enumerate(src.get("speaker_fixes") or []):
        p = f"speaker_fixes[{i}]"
        r = rng(f, p)
        pid = f.get("pid") if isinstance(f, dict) else None
        if pid not in pids:
            _err(errors, "unknown_pid", p + ".pid", f"pid {pid!r} tidak ada di klip ini")
        elif r:
            fx.append({"s": r[0], "e": r[1], "pid": pid})
    fx.sort(key=lambda x: x["s"])
    for a, b in zip(fx, fx[1:]):
        if b["s"] < a["e"] - EPS:
            _err(errors, "speaker_fix_overlap", "speaker_fixes", f"koreksi pembicara tumpang tindih ({a['s']}-{a['e']} dan {b['s']}-{b['e']})")
    out["speaker_fixes"] = fx

    # captions
    caps = []
    ids_auto = set(ctx.get("auto_caption_ids") or [])
    seen_ids = set()
    for i, c in enumerate(src.get("captions") or []):
        p = f"captions[{i}]"
        if not isinstance(c, dict) or not isinstance(c.get("id"), str) or not c["id"]:
            _err(errors, "bad_shape", p, "caption butuh id (string)")
            continue
        if c["id"] in seen_ids:
            _err(errors, "duplicate_id", p + ".id", f"id caption ganda: {c['id']}")
            continue
        seen_ids.add(c["id"])
        item: dict = {"id": c["id"]}
        if c.get("deleted"):
            item["deleted"] = True
            for k in ("s", "e"):
                if k in c and _num(c[k]):
                    _round_time(c, k, p, rounded, errors, dur)
                    item[k] = c[k]
            caps.append(item)
            continue
        if "s" in c or "e" in c or c["id"] not in ids_auto:
            r = rng(c, p)
            if r is None:
                continue
            item["s"], item["e"] = r
        if "pid" in c and c["pid"] is not None:
            if c["pid"] not in pids:
                _err(errors, "unknown_pid", p + ".pid", f"pid {c['pid']!r} tidak ada di klip ini")
                continue
            item["pid"] = c["pid"]
        if "words" in c:
            ws = c["words"]
            if not isinstance(ws, list) or not ws:
                _err(errors, "bad_words", p + ".words", "words harus list tidak kosong")
                continue
            cw = []
            for j, w in enumerate(ws):
                if not isinstance(w, dict) or not str(w.get("w", "")).strip():
                    _err(errors, "bad_words", f"{p}.words[{j}]", "kata kosong")
                    cw = None
                    break
                nw = {"w": str(w["w"]).strip(), "kw": bool(w.get("kw"))}
                if _num(w.get("s")) and _num(w.get("e")):
                    nw["s"], nw["e"] = r25(w["s"]), r25(w["e"])
                if w.get("ts_src") in CAPTION_TS_SRC:                     # WP9: where the word timing came from (the server fills user_aligned at render)
                    nw["ts_src"] = w["ts_src"]
                fx = w.get("fix")
                if isinstance(fx, dict) and str(fx.get("from") or "").strip():       # WP9: the user corrected this word (goes to the source glossary)
                    nw["fix"] = {"from": str(fx["from"]).strip()[:40]}
                cw.append(nw)
            if cw is None:
                continue
            item["words"] = cw
            if c.get("timing") in ("audio", "even"):
                item["timing"] = c["timing"]
        elif c["id"] not in ids_auto:
            _err(errors, "bad_words", p + ".words", "caption baru butuh words")
            continue
        caps.append(item)
    live = sorted((c for c in caps if not c.get("deleted") and "s" in c), key=lambda x: x["s"])
    for a, b in zip(live, live[1:]):
        if b["s"] < a["e"] - EPS:
            _err(errors, "caption_overlap", "captions", f"caption {a['id']} ({a['s']}-{a['e']}) tumpang tindih dengan {b['id']} ({b['s']}-{b['e']})")
    out["captions"] = caps

    # trim
    tr = src.get("trim") if isinstance(src.get("trim"), dict) else {}
    tin, tout = tr.get("in"), tr.get("out")
    clean_tr = {"in": None, "out": None}
    for k, v in (("in", tin), ("out", tout)):
        if v is None:
            continue
        if not _num(v) or v < -EPS or v > dur + FRAME:
            _err(errors, "out_of_range", f"trim.{k}", f"trim.{k} di luar durasi klip")
            continue
        r = min(r25(max(0.0, v)), r25(dur))
        if abs(r - v) > 1e-6:
            rounded.append({"path": f"trim.{k}", "from": v, "to": r})
        clean_tr[k] = r
    if clean_tr["in"] is not None and clean_tr["out"] is not None and clean_tr["out"] - clean_tr["in"] < 1.0 - EPS:
        _err(errors, "empty_range", "trim", "trim menyisakan kurang dari 1 detik")
    out["trim"] = clean_tr

    # sfx (sfx_edit.py): moves / deletes of the auto events + the user's own
    if "sfx" in src:
        import sfx_edit as SE
        sfx = SE.validate_sfx(src.get("sfx"), ctx, rounded, errors)
        if sfx:
            out["sfx"] = sfx

    # vfx / beats (vfx\edit.py): same diff model as sfx; stored only when something is set
    if "vfx" in src:
        v = vfx_edit().validate_vfx(src.get("vfx"), ctx, rounded, errors)
        if v:
            out["vfx"] = v
    if "beats" in src:
        b = vfx_edit().validate_beats(src.get("beats"), ctx, rounded, errors)
        if b:
            out["beats"] = b

    # hook: the on-video title (new text, optional on-screen seconds)
    if isinstance(src.get("hook"), dict) and src["hook"]:
        h = src["hook"]
        text = " ".join(str(h.get("text") or "").split())
        if not text:
            _err(errors, "empty_hook", "hook.text", "teks hook kosong")
        elif len(text) > HOOK_MAX:
            _err(errors, "hook_too_long", "hook.text", f"teks hook maksimal {HOOK_MAX} karakter (sekarang {len(text)})")
        else:
            hk = {"text": text}
            if h.get("seconds") is not None:
                try:
                    sec = float(h["seconds"])
                except (TypeError, ValueError):
                    sec = -1.0
                if not 0.5 <= sec <= 30.0:
                    _err(errors, "bad_hook_seconds", "hook.seconds", "lama hook di layar harus antara 0,5 dan 30 detik")
                    hk = None
                else:
                    snapped = round(round(sec * FPS) / FPS, 2)
                    if abs(snapped - sec) > 1e-9:
                        rounded.append({"path": "hook.seconds", "from": sec, "to": snapped})
                    hk["seconds"] = snapped
            if hk:
                out["hook"] = hk

    # teaser: whether the opening teaser plays its own sound
    if isinstance(src.get("teaser"), dict) and src["teaser"]:
        tz = {k: src["teaser"][k] for k in ("mute", "blur") if isinstance(src["teaser"].get(k), bool)}
        bad = [k for k in ("mute", "blur") if k in src["teaser"] and not isinstance(src["teaser"][k], bool)]
        for k in bad:
            _err(errors, "bad_teaser", f"teaser.{k}", f"teaser.{k} harus true atau false")
        if tz:
            out["teaser"] = tz

    # anim: text animation presets (anim_presets.py); only the non-default choices are stored, so an untouched clip compares equal to the automatic render
    if "anim" in src and src["anim"] not in (None, {}):
        import anim_presets as AP
        probs = AP.validate(src["anim"])
        for msg in probs:
            _err(errors, "bad_anim", "anim", msg)
        if not probs:
            eff, base = AP.normalise(src["anim"]), AP.normalise(None)
            diff = {g: {k: v for k, v in eff[g].items() if v != base[g][k]} for g in eff}
            diff = {g: v for g, v in diff.items() if v}
            if diff:
                out["anim"] = diff

    # logo intro: the channel's mark animating in at the start (anim_presets.LOGO); stored only when a style other than none is chosen
    if "logo" in src and src["logo"] not in (None, {}):
        import anim_presets as AP
        probs = AP.logo_validate(src["logo"])
        for msg in probs:
            _err(errors, "bad_logo", "logo", msg)
        if not probs:
            lg = AP.logo_normalise(src["logo"])
            if lg["style"] != "none":
                if lg["at"] > float(ctx_duration if (ctx_duration := ctx.get("duration")) else 1e9):
                    _err(errors, "out_of_range", "logo.at", "logo.at di luar durasi klip")
                else:
                    out["logo"] = {k: (int(v) if k == "size" else (round(float(v), 2) if isinstance(v, float) else v)) for k, v in lg.items()}

    # keys the schema knows but nobody normalises yet (texts / track_fixes / commentary): keep them as sent instead of dropping them silently
    for k in FUTURE_KEYS:
        if k in src and k not in out and k not in ("track_fixes", "hook", "teaser", "anim", "logo") and src[k] not in (None, [], {}):          # track_fixes is normalised above (track_fixes.py); hook above
            out[k] = src[k]
    return out, rounded, errors


# ------------------------------------------------------------------ draft body (the HTTP side of the contract, see edit_schema.json)
def draft_body(body) -> tuple[dict, str, list[dict]]:
    """Body of PUT .../edit/draft -> (raw edits, form, errors): {"edits":{}} | {"edits_json":{}} (alias) | the bare edits object | {}.
    Unknown keys / wrong shapes are errors (HTTP 400 code bad_draft), nothing is dropped silently."""
    return SCH.extract_draft(body)


def dropped_content(raw: dict | None, clean: dict | None) -> list[dict]:
    """A body that carried content but whose normalised edits are completely empty without any error = the server did not understand it
    (this is how the editor's edits_json draft was silently stored as nothing). Returns [error] or []."""
    if SCH.has_content(raw) and not SCH.has_content(clean):
        return [{"code": "dropped_content", "path": "", "message": "isi draft tidak dikenali server: semua yang dikirim hilang saat normalisasi"}]
    return []


# ------------------------------------------------------------------ merge: framing
def merge_framing(auto: list[dict], user: list[dict], duration: float) -> list[dict]:
    """Auto blocks with the user's ranges cut in (frame-exact on the 25 fps grid). Each result block carries auto: True|False."""
    pieces = []
    for a in auto:
        pieces.append({"s": r25(a["s"]), "e": r25(a["e"]), "target": a["target"], "zoom": a.get("zoom", 1.0), "auto": True})
    for u in sorted(user or [], key=lambda x: x["s"]):
        us, ue = r25(u["s"]), r25(u["e"])
        nxt = []
        for p in pieces:
            if p["e"] <= us + EPS or p["s"] >= ue - EPS:
                nxt.append(p)
                continue
            if p["s"] < us - EPS:
                nxt.append({**p, "e": us})
            if p["e"] > ue + EPS:
                nxt.append({**p, "s": ue})
        nxt.append({"s": us, "e": ue, "target": u["target"], "zoom": u.get("zoom", 1.0), "auto": False})
        pieces = nxt
    pieces.sort(key=lambda x: x["s"])
    cover = []
    t = 0.0
    for p in pieces:                      # fill any hole (shouldn't exist) with the previous block, then merge equal neighbours
        if p["s"] > t + EPS and cover:
            cover[-1]["e"] = p["s"]
        cover.append(dict(p))
        t = p["e"]
    if cover and cover[-1]["e"] < duration - EPS:
        cover[-1]["e"] = r25(duration)
    out: list[dict] = []
    for p in cover:
        if out and out[-1]["target"] == p["target"] and out[-1]["auto"] == p["auto"] and abs(out[-1]["e"] - p["s"]) < EPS:
            out[-1]["e"] = p["e"]
        else:
            out.append(p)
    return out


# ------------------------------------------------------------------ captions
def redistribute_words(words: list[dict], s: float, e: float) -> list[dict]:
    """Word timing split proportionally to character length inside s..e, snapped to frames, strictly increasing, the last word ends at e."""
    texts = [str(w["w"]) for w in words]
    if not texts:
        return []
    weights = [max(1, len(re.sub(r"\W", "", t)) or len(t)) for t in texts]
    total = float(sum(weights))
    span = max(0.0, e - s)
    out = []
    acc = 0.0
    t_prev = s
    for i, w in enumerate(words):
        acc += weights[i]
        t_end = e if i == len(words) - 1 else r25(s + span * acc / total)
        t_end = max(t_end, t_prev + (FRAME if i < len(words) - 1 else 0.0))
        t_end = min(t_end, e)
        out.append({**{k: v for k, v in w.items() if k not in ("s", "e")}, "w": texts[i], "s": round(t_prev, 2), "e": round(t_end, 2), "kw": bool(w.get("kw"))})
        t_prev = t_end
    return out


def _same_text(a_words, b_words) -> bool:
    return [str(w["w"]).strip().lower() for w in a_words] == [str(w["w"]).strip().lower() for w in b_words]


def merge_captions(auto: list[dict], edits: dict | None, turns: list[dict] | None = None, fixed_turns: list[dict] | None = None) -> list[dict]:
    """Auto captions with the user's caption edits applied. Edited/new captions are `locked`; deleted ones are dropped.
    pid of a caption the user did not set explicitly follows the (speaker_fixes-corrected) turns, so a speaker fix changes the colour."""
    by_id = {c["id"]: copy.deepcopy(c) for c in auto}
    order = [c["id"] for c in auto]
    user_pid = {}
    for ce in (edits or {}).get("captions", []) or []:
        cid = ce["id"]
        if ce.get("deleted"):
            by_id.pop(cid, None)
            order = [x for x in order if x != cid]
            continue
        base = by_id.get(cid)
        if base is None:
            base = {"id": cid, "s": ce["s"], "e": ce["e"], "pid": ce.get("pid"), "words": []}
            order.append(cid)
        old_s, old_e, old_words = base["s"], base["e"], base.get("words", [])
        s, e = ce.get("s", old_s), ce.get("e", old_e)
        base["s"], base["e"] = s, e
        if "pid" in ce:
            base["pid"] = ce["pid"]
            user_pid[cid] = True
        if "words" in ce:
            nw = [dict(w) for w in ce["words"]]
            explicit = all("s" in w and "e" in w for w in nw)
            unchanged_span = abs(s - old_s) < EPS and abs(e - old_e) < EPS
            def _carry(dst: dict, src_w: dict) -> dict:
                for k_ in ("ts_src", "fix"):
                    if src_w.get(k_) is not None:
                        dst[k_] = src_w[k_]
                return dst
            if explicit:
                base["words"] = [_carry({"w": w["w"], "s": w["s"], "e": w["e"], "kw": bool(w.get("kw"))}, w) for w in nw]
            elif len(nw) == len(old_words) and unchanged_span:                 # same word count, same span: keep the auto timing (and where it came from)
                base["words"] = [_carry({"w": w["w"], "s": o["s"], "e": o["e"], "kw": bool(w.get("kw"))}, {**({"ts_src": o["ts_src"]} if o.get("ts_src") else {}), **w})
                                 for w, o in zip(nw, old_words)]
            else:
                base["words"] = [_carry(x, w) for x, w in zip(redistribute_words(nw, s, e), nw)]
                for x in base["words"]:
                    x.pop("ts_src", None)                                     # spread by length: not a measured timing
                if ce.get("timing") != "even":
                    base["retime"] = "audio"                                    # the renderer aligns the typed text to the sound
        elif not (abs(s - old_s) < EPS and abs(e - old_e) < EPS) and old_words:  # only the times changed: spread the same words over the new span
            base["words"] = redistribute_words(old_words, s, e)
        base["locked"] = True
        by_id[cid] = base
    caps = [by_id[i] for i in order if i in by_id]
    caps.sort(key=lambda c: c["s"])
    src_turns = fixed_turns if fixed_turns is not None else turns
    if src_turns:
        for c in caps:
            if c["id"] in user_pid:
                continue
            p = _dominant_pid(src_turns, c["s"], c["e"])
            if p:
                c["pid"] = p
    for c in caps:
        c.setdefault("locked", False)
    return caps


def _dominant_pid(turns: list[dict], s: float, e: float) -> str | None:
    acc = FP.speaking_time(turns, s, e)
    if not acc:
        return None
    return max(acc.items(), key=lambda kv: kv[1])[0]


# ------------------------------------------------------------------ people / effective
def merge_people(auto_people: list[dict], edits: dict | None) -> list[dict]:
    ov = {p["pid"]: p for p in (edits or {}).get("people", []) or []}
    out = []
    for p in auto_people:
        q = dict(p)
        o = ov.get(p["pid"])
        if o:
            if o.get("name"):
                q["name"] = o["name"]
                q["renamed"] = True
            if o.get("track_id") is not None:
                q["track_id"], q["visual"] = o["track_id"], o.get("visual") or q.get("visual") or "face"
            elif "visual" in o and o["visual"] is None:
                q["track_id"], q["visual"] = None, None
        out.append(q)
    return out


def effective(auto: dict, edits: dict | None, duration: float) -> dict:
    """Everything the renderer needs, user edits on top.
    auto = {"people","turns","framing_auto","captions_auto"}.  Returns {"people","turns","framing","captions","trim","locked"}."""
    ed = edits or default_edits()
    turns = FP.apply_speaker_fixes(auto.get("turns", []), ed.get("speaker_fixes"))
    framing = merge_framing(auto.get("framing_auto", []), ed.get("framing", []), duration)
    caps = merge_captions(auto.get("captions_auto", []), ed, auto.get("turns"), turns if ed.get("speaker_fixes") else None)
    people = merge_people(auto.get("people", []), ed)
    tracks_eff = (auto.get("faces") or {}).get("tracks", [])
    if ed.get("track_fixes"):                                  # P1: merge / split / add_person / assign_speaker on top of faces.json (the render applies the same function)
        import track_fixes as TF
        tf = TF.effective(auto.get("faces"), people, ed["track_fixes"], seeded=auto.get("seeded"))
        people, tracks_eff = tf["people"], tf["tracks"]
    pcolor = {p["pid"]: p.get("color") for p in people}
    for c in caps:
        c["color"] = pcolor.get(c.get("pid"))
    return {"people": people, "tracks": tracks_eff, "turns": turns, "framing": framing, "captions": caps, "trim": ed.get("trim") or {"in": None, "out": None},
            "locked": {"captions": [c["id"] for c in caps if c.get("locked")], "framing": [[f["s"], f["e"]] for f in framing if not f["auto"]]}}


def follow_range(auto: dict, edits: dict | None, s: float, e: float, cfg: dict | None = None, duration: float | None = None) -> list[dict]:
    """"Ikuti yang ngomong" for s..e: framing_policy on the turns of that range, speaker_fixes applied. 25 fps rounded, covers exactly s..e."""
    ed = edits or default_edits()
    turns = FP.apply_speaker_fixes(auto.get("turns", []), ed.get("speaker_fixes"))
    s, e = r25(s), r25(e)
    blocks = FP.auto_framing(turns, auto.get("people", []), duration if duration is not None else e, cfg, s=s, e=e)
    out = []
    for b in blocks:
        out.append({"s": r25(b["s"]), "e": r25(b["e"]), "target": b["target"], "zoom": b.get("zoom", 1.0)})
    if out:
        out[0]["s"], out[-1]["e"] = s, e
    return [b for b in out if b["e"] - b["s"] >= FRAME - EPS]


# ------------------------------------------------------------------ locked rules (caption_proof, QA fix loop)
def locked_ranges(edits_or_effective: dict) -> list[tuple[float, float]]:
    """Time ranges the user owns: locked captions + user framing blocks (+ speaker fixes)."""
    out = []
    if "captions" in edits_or_effective and edits_or_effective["captions"] and "locked" in (edits_or_effective["captions"][0] if edits_or_effective["captions"] else {}):
        out += [(c["s"], c["e"]) for c in edits_or_effective["captions"] if c.get("locked")]
    else:
        out += [(c["s"], c["e"]) for c in edits_or_effective.get("captions", []) if not c.get("deleted") and "s" in c]
    out += [(f["s"], f["e"]) for f in edits_or_effective.get("framing", []) if not f.get("auto", False)]
    out += [(f["s"], f["e"]) for f in edits_or_effective.get("speaker_fixes", [])]
    sfx = edits_or_effective.get("sfx") or {}                    # a sound the user placed / moved is pinned: the sound plus its tail (a refill suggestion is not locked)
    out += [(it["t"], it["t"] + 1.0) for it in sfx.get("items", []) if isinstance(it.get("t"), (int, float)) and it.get("src") != "refill"]
    if edits_or_effective.get("vfx"):                            # an effect the user placed / moved is pinned for its whole duration
        out += vfx_edit().locked_ranges(edits_or_effective["vfx"])
    return sorted(out)


def qa_fix_allowed(rng: tuple[float, float], locked: list[tuple[float, float]]) -> bool:
    """The QA fix loop may only change a range that does not touch anything the user locked (otherwise: report only)."""
    s, e = rng
    return not any(min(e, b) - max(s, a) > EPS for a, b in locked)


def proof_skip(words: list[dict], locked: list[tuple[float, float]], key=("start", "end")) -> list[dict]:
    """Mark caption words (clip-relative, caption_proof format) that fall in a locked range so the proofreader skips them."""
    out = []
    for w in words:
        w = dict(w)
        a, b = w[key[0]], w[key[1]]
        if any(min(b, y) - max(a, x) > -EPS and (x - EPS <= a < y + EPS or x - EPS < b <= y + EPS) for x, y in locked):
            w["locked"] = True
        out.append(w)
    return out


# ------------------------------------------------------------------ files
def edit_dir_of(file_path: str | Path) -> Path:
    return Path(file_path).parent / "edit"


def read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p: Path, data) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def load_auto(edit_dir: Path) -> dict | None:
    sp = read_json(edit_dir / "speakers.json")
    fa = read_json(edit_dir / "framing_auto.json")
    ca = read_json(edit_dir / "captions_auto.json")
    if sp is None or fa is None or ca is None:
        return None
    faces = read_json(edit_dir / "faces.json", {"tracks": []})
    meta = read_json(edit_dir / "meta.json", {})
    import sfx_edit as SE
    rdir = Path(edit_dir).parent
    baked = bool((meta or {}).get("lite")) or next(rdir.glob("*-nosfx.wav"), None) is None      # no dialogue-only twin: the existing SFX are part of the audio
    import track_fixes as TF
    return {"people": sp.get("people", []), "turns": sp.get("turns", []), "words": sp.get("words", []), "speakers": sp, "faces": faces,
            "framing_auto": fa, "captions_auto": ca, "meta": meta, "seeded": TF.load_seeded(edit_dir),
            "sfx_events": SE.auto_events_for_dir(rdir, lite=baked),
            "vfx_events": [] if (meta or {}).get("lite") else vfx_edit().auto_items_for_dir(rdir),                      # P3 D: <slug>-vfx.json (ids v0..) and <slug>-beats.json (ids b0..)
            "beats": [] if (meta or {}).get("lite") else vfx_edit().auto_beats_for_dir(rdir)}


def ctx_from_auto(auto: dict, duration: float) -> dict:
    people = auto.get("people", [])
    meta = auto.get("meta", {}) or {}
    return {"duration": float(duration), "pids": [p["pid"] for p in people],
            "visual_pids": [p["pid"] for p in people if p.get("visual") not in (None, "null", "")],
            "auto_caption_ids": [c["id"] for c in auto.get("captions_auto", [])],
            "track_ids": [t["track_id"] for t in (auto.get("faces") or {}).get("tracks", [])],
            "tracks": (auto.get("faces") or {}).get("tracks", []), "people_state": people, "seeded": auto.get("seeded"),        # for track_fixes validation (P1)
            "src_w": meta.get("src_w"), "src_h": meta.get("src_h"), "lite": bool(meta.get("lite")),
            "auto_sfx_ids": [e["id"] for e in auto.get("sfx_events", [])],
            "auto_vfx_ids": [e["id"] for e in auto.get("vfx_events", [])], "auto_beat_ids": [b["id"] for b in auto.get("beats", [])],
            "auto_beat_map": {b["id"]: b for b in auto.get("beats", [])}}
