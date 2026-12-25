"""edit_render.py - Edit Video (multi-speaker) render layer, FASE 6 of spec.

    render_edit(clip_id, mode, note="", progress=lambda pct, msg="": None) -> {"rendered_path", "qa", "version"}   mode: 'preview' | 'final'

Design (decided, see CHANGES.md 2026-10-04 "Edit Video render"):
  * The clip's existing render is the BASE.  Its ffmpeg graph (renders\\<slug>\\<slug>-filter.txt + inputs) is replayed untouched; only the
    frame ranges the user edited (framing blocks) are replaced by an overlay of a freshly built picture (face / duo / grid / wide / manual box)
    cut from the same source frames, before grade / badge / hook / stickers.  A clip without edits is therefore the same graph, the same ASS.
  * Captions: the original ASS is patched.  Events of captions the user changed (text, kw, timing, deleted, speaker fix) are dropped and
    regenerated with the template's own writer (podcast v33 / vtuber comic with the speaker colour); every other event stays byte-identical.
  * Time base of ALL edit data (framing_auto, captions_auto, faces samples, turns, proxy.mp4, user edits) = OUTPUT clip seconds (0 = first
    frame of the rendered clip, cuts already applied), 25 fps.  Boxes = [x, y, w, h] in SOURCE pixels (normalised 0..1 boxes are accepted).
  * preview = 540x960 from proxy.mp4 (full-frame 540p of the clip timeline) for the changed ranges +-1 s, concatenated, fast preset.
    preview_height=720 ("Preview 720p" toggle) = 720x1280 from edit/proxy720.mp4, built lazily from the SOURCE video the first time (CRF 21, veryfast).
  * final   = full master + the same final encode as pipeline.py (NVENC with x264 fallback, two-pass loudnorm) + full QA.
  * VFX (P3 C): a render made with a VFX pack carries ONE filter block between the grade and the brand overlay + <slug>-vfx.json (vfx/engine.py).  The final render strips that block
    (vfx.strip_block + the original title lines) and builds it again from the EFFECTIVE items (sidecar items + edits.vfx, vfx.edit.effective): same engine, same scene, same
    faces, so an untouched effect is the same graph byte for byte.  Preview: `preview_window=(a, b)` renders just that window (pts shifted, same chain, n0 = first frame).
  * render_audio(clip_id, mode, progress) = SFX-only render (edit_audio.py): audio remix + `-c:v copy`, seconds.  A picture render whose edits carry `sfx`
    applies them afterwards (edit_audio.apply_sfx_edits_to_render).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FPS = 25
SCALE_FLAGS = "lanczos+accurate_rnd"
DIVIDER_PX = 4
DIVIDER_COLOR = "0x101014"
PALETTE = ["#E5243B", "#1E9BFF", "#F2B01E", "#2BB673", "#9B5DE5", "#FF7A00"]   # distinct for red-green colour blindness (blue/orange/yellow/violet first)
CLOSE, MID, WIDE = "close", "mid", "wide"
SCALE_CLASS = {"face": CLOSE, "manual": CLOSE, "duo": MID, "grid": WIDE, "wide": WIDE}
LOCK_BLOCK_PLAN_KEYS = ("start_s", "end_s", "cold_open", "keep_pauses_at", "keep_pauses")
LOCK_BLOCK_OPT_KEYS = ("tail_extend_s", "ending_mode", "end_tail", "smart_end", "jump_cuts")


GSEP = ";" + chr(10)     # filter graph statement separator used by pipeline.py (";\n")


class EditError(RuntimeError):
    """Raised for anything the API should show to the user (missing data, bad edit)."""


# =====================================================================================================================
# pure logic: grid, merge, captions, locks
# =====================================================================================================================
def snap_frame(t: float, fps: int = FPS) -> int:
    return int(math.floor(float(t) * fps + 0.5))


def snap_t(t: float, fps: int = FPS) -> float:
    return snap_frame(t, fps) / fps


def target_key(target: dict | None) -> str:
    return json.dumps(target, sort_keys=True, separators=(",", ":")) if target else "null"


def normalize_target(target: dict | None) -> dict | None:
    """Validate + canonicalise a framing target.  grid > 6 people -> wide, duo != 2 people -> grid/face (a renderer must never crash on this)."""
    if not isinstance(target, dict):
        return None
    t = str(target.get("type") or "").lower()
    if t == "face":
        return {"type": "face", "pid": str(target.get("pid"))}
    if t == "duo":
        pids = [str(p) for p in (target.get("pids") or [])]
        if len(pids) == 2 and pids[0] != pids[1]:
            return {"type": "duo", "pids": pids}
        return {"type": "face", "pid": pids[0]} if pids else {"type": "wide"}
    if t == "grid":
        pids = [str(p) for p in (target.get("pids") or [])]
        if len(pids) > 6 or len(pids) == 0:
            return {"type": "wide"}
        return {"type": "grid", "pids": pids}
    if t == "manual":
        box = [float(v) for v in (target.get("box") or [])]
        return {"type": "manual", "box": box} if len(box) == 4 and box[2] > 0 and box[3] > 0 else {"type": "wide"}
    return {"type": "wide"}


def merge_framing(auto: list[dict], user: list[dict], total_frames: int, fps: int = FPS) -> list[dict]:
    """framing_auto + user overrides on the 25 fps grid -> contiguous blocks {f0, f1, s, e, target, zoom, origin}.
    Painter order default < auto < user; a user block that equals the auto target+zoom over its whole range stays 'auto' (nothing to re-render), unless force=true.
    Frames no block covers get target None (= whatever the base render shows)."""
    cells: list[tuple | None] = [None] * total_frames

    def paint(blocks, origin):
        for b in blocks or []:
            tgt = normalize_target(b.get("target"))
            if tgt is None:
                continue
            f0, f1 = max(0, snap_frame(b["s"], fps)), min(total_frames, snap_frame(b["e"], fps))
            zoom = float(b.get("zoom") or 1.0)
            force = bool(b.get("force"))
            for f in range(f0, f1):
                prev = cells[f]
                if origin == "user" and not force and prev is not None and prev[0] == "auto" and prev[1] == target_key(tgt) and abs(prev[3] - zoom) < 1e-6:
                    continue    # same as auto: keep auto
                cells[f] = (origin, target_key(tgt), tgt, zoom)
    paint(auto, "auto")
    paint(user, "user")
    out: list[dict] = []
    f = 0
    while f < total_frames:
        c = cells[f]
        g = f
        while g < total_frames and cells[g] == c:
            g += 1
        if c is not None:
            out.append({"f0": f, "f1": g, "s": f / fps, "e": g / fps, "target": c[2], "zoom": c[3], "origin": c[0]})
        f = g
    return out


def word_weight(text: str) -> int:
    return max(1, len(re.sub(r"\W", "", str(text), flags=re.UNICODE)))


def redistribute_words(texts: list[str], s: float, e: float) -> list[tuple[float, float]]:
    """Word timings inside s..e proportional to character length (first word starts at s, last ends at e, contiguous)."""
    if not texts:
        return []
    w = [word_weight(t) for t in texts]
    tot = float(sum(w))
    acc, out = 0.0, []
    for i, wt in enumerate(w):
        a = s + (e - s) * acc / tot
        acc += wt
        b = e if i == len(w) - 1 else s + (e - s) * acc / tot
        out.append((round(a, 3), round(b, 3)))
    return out


def speaker_at(t: float, turns: list[dict], fixes: list[dict] | None = None) -> str | None:
    """pid talking at t: user speaker_fixes win, then the covering non-backchannel turn, then a backchannel one, else None."""
    for f in fixes or []:
        if float(f["s"]) - 1e-6 <= t < float(f["e"]) - 1e-6:
            return str(f["pid"])
    best = None
    for tr in turns or []:
        if float(tr["s"]) - 1e-6 <= t < float(tr["e"]) - 1e-6:
            if not tr.get("backchannel"):
                return str(tr["pid"])
            best = best or str(tr["pid"])
    return best


def _word_items(c: dict) -> list[dict]:
    return [w for w in (c.get("words") or []) if isinstance(w, dict) and str(w.get("w", "")).strip()]


def merge_captions(auto: list[dict], user: list[dict], turns: list[dict] | None = None, fixes: list[dict] | None = None) -> dict:
    """captions_auto + user captions (same id replaces) + speaker fixes.
    -> {"cards": [{id, s, e, pid, words:[{w,s,e,kw}], changed, locked, auto_span}], "removed": [(s, e)]}
    Word timing: keep the auto timing when the word count and the span are unchanged, keep user-given s/e when every word has them,
    otherwise redistribute proportionally to character length inside s..e."""
    u_by = {str(c.get("id")): c for c in (user or []) if c.get("id") is not None}
    used: set[str] = set()
    cards, removed = [], []
    for a in auto or []:
        cid = str(a.get("id"))
        u = u_by.get(cid)
        a_words = _word_items(a)
        card = {"id": cid, "s": float(a["s"]), "e": float(a["e"]), "pid": a.get("pid"), "words": [dict(w) for w in a_words],
                "changed": False, "locked": False, "auto_span": (float(a["s"]), float(a["e"]))}
        if u is not None:
            used.add(cid)
            if u.get("deleted"):
                removed.append((card["s"], card["e"]))
                continue
            card.update(s=float(u.get("s", a["s"])), e=float(u.get("e", a["e"])), pid=u.get("pid", a.get("pid")), changed=True, locked=True)
            if u.get("words"):
                uw = _word_items(u)
                same_span = abs(card["s"] - float(a["s"])) < 1e-6 and abs(card["e"] - float(a["e"])) < 1e-6

                def _meta(x: dict, o: dict | None, timed: bool) -> dict:
                    """Carry the word's `fix` and say where its timing came from (WP9)."""
                    out = {}
                    if x.get("fix"):
                        out["fix"] = dict(x["fix"])
                    src = x.get("ts_src") or ((o or {}).get("ts_src") if not timed else None) or ("user_timed" if timed else None)
                    if src:
                        out["ts_src"] = src
                    return out
                if len(uw) == len(a_words) and same_span and not any("s" in w and "e" in w for w in uw):
                    words = [{"w": str(x["w"]), "s": float(o["s"]), "e": float(o["e"]), "kw": bool(x.get("kw", o.get("kw", False))), **_meta(x, o, False)} for x, o in zip(uw, a_words)]
                elif uw and all("s" in w and "e" in w for w in uw):
                    words = [{"w": str(x["w"]), "s": float(x["s"]), "e": float(x["e"]), "kw": bool(x.get("kw", False)), **_meta(x, None, True)} for x in uw]
                else:
                    tm = redistribute_words([str(x["w"]) for x in uw], card["s"], card["e"])
                    inherit = len(uw) == len(a_words)
                    words = [{"w": str(x["w"]), "s": t0, "e": t1, "kw": bool(x.get("kw", a_words[i].get("kw", False) if inherit else False)), **{k: v for k, v in _meta(x, None, False).items() if k == "fix"}}
                             for i, (x, (t0, t1)) in enumerate(zip(uw, tm))]
                    card["retime"] = "even" if u.get("timing") == "even" else "audio"      # the final render aligns the typed text to the sound (apply_user_alignment)
                card["words"] = words
            elif not same_span_words(card, a):
                tm = redistribute_words([str(x["w"]) for x in card["words"]], card["s"], card["e"])
                card["words"] = [dict(w, s=t0, e=t1) for w, (t0, t1) in zip(card["words"], tm)]
                card["retime"] = "even" if u.get("timing") == "even" else "audio"
        cards.append(card)
    for cid, u in u_by.items():       # captions the user added
        if cid in used or u.get("deleted") or not _word_items(u):
            continue
        uw = _word_items(u)
        s, e = float(u["s"]), float(u["e"])
        retime = None
        if all("s" in w and "e" in w for w in uw):
            words = [{"w": str(x["w"]), "s": float(x["s"]), "e": float(x["e"]), "kw": bool(x.get("kw", False)), "ts_src": x.get("ts_src") or "user_timed",
                      **({"fix": dict(x["fix"])} if x.get("fix") else {})} for x in uw]
        else:
            words = [{"w": str(x["w"]), "s": t0, "e": t1, "kw": bool(x.get("kw", False)), **({"fix": dict(x["fix"])} if x.get("fix") else {})}
                     for x, (t0, t1) in zip(uw, redistribute_words([str(x["w"]) for x in uw], s, e))]
            retime = "even" if u.get("timing") == "even" else "audio"
        cards.append({"id": cid, "s": s, "e": e, "pid": u.get("pid"), "words": words, "changed": True, "locked": True, "auto_span": None, **({"retime": retime} if retime else {})})
    for c in cards:        # speaker fixes recolour (and lock) the captions they cover; an explicit user pid on the caption wins
        explicit = c["id"] in u_by and u_by[c["id"]].get("pid") is not None
        if fixes and not explicit:
            mid = (c["s"] + c["e"]) / 2
            fx = next((f for f in fixes if float(f["s"]) <= mid < float(f["e"])), None)
            if fx is not None and str(fx["pid"]) != str(c.get("pid")):
                c["pid"], c["changed"], c["locked"] = str(fx["pid"]), True, True
        if c.get("pid") is None and turns:
            c["pid"] = speaker_at((c["s"] + c["e"]) / 2, turns, fixes)
    cards.sort(key=lambda c: (c["s"], c["id"]))
    return {"cards": cards, "removed": removed}


def same_span_words(card: dict, a: dict) -> bool:
    return abs(card["s"] - float(a["s"])) < 1e-6 and abs(card["e"] - float(a["e"])) < 1e-6


def locked_ranges(framing_user: list[dict] | None, merged_caps: dict | None, fixes: list[dict] | None = None, fps: int = FPS) -> list[tuple[float, float]]:
    """Output-time ranges the user touched: they are 'locked' (proofread, QA fix loop and the director must not change them)."""
    rs: list[tuple[float, float]] = []
    for b in framing_user or []:
        rs.append((snap_t(b["s"], fps), snap_t(b["e"], fps)))
    for c in (merged_caps or {}).get("cards", []):
        if c.get("locked"):
            rs.append((c["s"], c["e"]))
    rs += [tuple(r) for r in (merged_caps or {}).get("removed", [])]
    for f in fixes or []:
        rs.append((float(f["s"]), float(f["e"])))
    rs = sorted((float(a), float(b)) for a, b in rs if b > a)
    out: list[tuple[float, float]] = []
    for a, b in rs:
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def in_locked(t0: float, t1: float, locked: list[tuple[float, float]]) -> bool:
    return any(t0 < b - 1e-9 and t1 > a + 1e-9 for a, b in locked)


def mark_locked_words(words: list[dict], locked: list[tuple[float, float]], key_s: str = "start", key_e: str = "end") -> list[dict]:
    """Copy of `words` with word["locked"]=True where the word overlaps a locked range (same time base as the ranges)."""
    return [dict(w, locked=True) if in_locked(float(w[key_s]), float(w[key_e]), locked) else dict(w) for w in words]


def guard_fix(user_edits: dict | None, old_opts: dict, old_plan: dict, new_opts: dict, new_plan: dict) -> tuple[dict, dict, list[str]]:
    """For auto_clip's QA fix loop: returns (opts, plan, blocked).  When the clip has locked user edits, every fix that would move the
    timeline (plan start/end/cold open/pauses, cutting options) is refused and REPORTED in `blocked` instead of applied;
    word/caption text is never rewritten here (captions of locked ranges come from the edit layer)."""
    ed = user_edits or {}
    has_lock = bool(ed.get("framing") or ed.get("captions") or ed.get("speaker_fixes") or ed.get("sfx"))
    blocked: list[str] = []
    if not has_lock:
        return new_opts, new_plan, blocked
    opts, plan = dict(new_opts), dict(new_plan)
    for k in LOCK_BLOCK_PLAN_KEYS:
        if plan.get(k) != old_plan.get(k):
            blocked.append(f"plan.{k}: {old_plan.get(k)!r} -> {plan.get(k)!r}")
            if k in old_plan:
                plan[k] = old_plan[k]
            else:
                plan.pop(k, None)
    for k in LOCK_BLOCK_OPT_KEYS:
        if opts.get(k) != old_opts.get(k):
            blocked.append(f"opts.{k}: {old_opts.get(k)!r} -> {opts.get(k)!r}")
            if k in old_opts:
                opts[k] = old_opts[k]
            else:
                opts.pop(k, None)
    return opts, plan, blocked


def locked_failures(findings: list[dict], locked: list[tuple[float, float]]) -> list[dict]:
    """QA findings (dicts with 't') that fall inside locked ranges: reported, never auto-fixed."""
    return [f for f in findings if f.get("t") is not None and in_locked(float(f["t"]) - 0.04, float(f["t"]) + 0.04, locked)]


def rhythm_warnings(blocks: list[dict], min_block_s: float = 1.2, min_scale_gap_s: float = 4.0) -> list[str]:
    """Calm-rhythm safety net (upstream policy enforces it; this only WARNS): blocks < 1.2 s, scale change < 4 s after the previous one."""
    w: list[str] = []
    last_change = None
    prev = None
    for b in blocks:
        cls = SCALE_CLASS.get(b["target"]["type"], WIDE)
        if (b["f1"] - b["f0"]) / FPS < min_block_s - 1e-6 and b.get("origin") == "user":
            w.append(f"blok {b['s']:.2f}-{b['e']:.2f}s < {min_block_s} dtk")
        if prev is not None and cls != prev:
            if last_change is not None and b["s"] - last_change < min_scale_gap_s - 1e-6:
                w.append(f"perubahan skala di {b['s']:.2f}s hanya {b['s'] - last_change:.1f} dtk setelah perubahan sebelumnya (< {min_scale_gap_s:g})")
            last_change = b["s"]
        prev = cls
    return w


def person_color(people: list[dict], pid: str, idx_hint: int = 0) -> str:
    for p in people or []:
        if str(p.get("pid")) == str(pid) and p.get("color"):
            return str(p["color"])
    ids = [str(p.get("pid")) for p in people or []]
    i = ids.index(str(pid)) if str(pid) in ids else idx_hint
    return PALETTE[i % len(PALETTE)]


def apply_people(people: list[dict], edits_people: list[dict] | None) -> list[dict]:
    over = {str(p.get("pid")): p for p in edits_people or []}
    out = []
    for p in people or []:
        q = dict(p)
        if str(p.get("pid")) in over:
            q.update({k: v for k, v in over[str(p["pid"])].items() if k in ("name", "color", "talent_id", "track_id", "visual")})
        out.append(q)
    return out


# =====================================================================================================================
# face tracks -> boxes
# =====================================================================================================================
def _box_px(box, src_w: int, src_h: int):
    b = [float(v) for v in box]
    if max(b) <= 1.5:       # normalised
        b = [b[0] * src_w, b[1] * src_h, b[2] * src_w, b[3] * src_h]
    return b


class Tracks:
    """pid -> samples.  box_at(pid, t) interpolates between valid samples, HOLDS the last valid box when the track is lost (never another face)."""

    def __init__(self, faces: dict | list, people: list[dict], src_w: int, src_h: int, max_gap: float = 0.6, min_conf: float = 0.2):
        tracks = faces.get("tracks", faces) if isinstance(faces, dict) else faces
        self.src_w, self.src_h, self.max_gap = src_w, src_h, max_gap
        by_tid = {}
        for tr in tracks or []:
            by_tid[str(tr.get("track_id"))] = tr
        self.samples: dict[str, list[tuple[float, list[float]]]] = {}
        self.visual: dict[str, str | None] = {}
        for p in people or []:
            pid = str(p["pid"])
            tr = by_tid.get(str(p.get("track_id"))) if p.get("track_id") is not None else None
            if tr is None:
                tr = next((t for t in tracks or [] if str(t.get("pid")) == pid), None)
            self.visual[pid] = p.get("visual") or (tr or {}).get("kind") or (tr or {}).get("visual")     # people[].visual, else the track's kind (face|avatar|tile)
            sm = []
            for s in (tr or {}).get("samples", []):
                if s.get("box") and float(s.get("conf", 1.0)) >= min_conf:
                    sm.append((float(s["t"]), _box_px(s["box"], src_w, src_h)))
            sm.sort(key=lambda x: x[0])
            self.samples[pid] = sm

    def has(self, pid: str) -> bool:
        return bool(self.samples.get(str(pid)))

    def box_at(self, pid: str, t: float):
        sm = self.samples.get(str(pid)) or []
        if not sm:
            return None
        prev = None
        for i, (ts, b) in enumerate(sm):
            if ts >= t:
                if i == 0:
                    return list(b)                      # before the first valid sample: first valid box
                p_t, p_b = sm[i - 1]
                if ts - p_t <= self.max_gap:
                    k = (t - p_t) / max(1e-6, ts - p_t)
                    return [p_b[j] + (b[j] - p_b[j]) * k for j in range(4)]
                return list(p_b)                        # lost between p_t and ts: hold the last valid box
            prev = (ts, b)
        return list(prev[1])                            # after the last sample: hold


def box_to_face(box: list[float]) -> dict:
    """Same convention as pipeline.v4_detect_faces: cy a little below the box centre, fh = 1.08 * height."""
    x, y, w, h = box
    return {"cx": x + w / 2, "cy": y + h / 2 + 0.04 * h, "fh": h * 1.08}


def _median3(xs: list[float]) -> list[float]:
    return [sorted(xs[max(0, k - 1):k + 2])[len(xs[max(0, k - 1):k + 2]) // 2] for k in range(len(xs))]


def _even(v: float) -> int:
    return max(2, int(round(v)) // 2 * 2)


def cover_crop(box: list[float], aspect: float, info: dict, margin: float = 1.0) -> tuple[int, int, int, int]:
    """Crop (w,h,x,y) of aspect w/h that covers `box` (a tile / manual box) as tightly as possible, centred on it, inside the frame."""
    W, H = int(info["width"]), int(info["height"])
    x, y, w, h = box
    cw, ch = w * margin, h * margin
    if cw / ch < aspect:
        cw = ch * aspect
    else:
        ch = cw / aspect
    if cw > W:
        cw, ch = W, W / aspect
    if ch > H:
        ch, cw = H, H * aspect
    cw, ch = _even(cw), _even(ch)
    cx, cy = x + w / 2, y + h / 2
    return cw, ch, int(max(0, min(W - cw, round(cx - cw / 2)))), int(max(0, min(H - ch, round(cy - ch / 2))))


def inscribed_crop(box: list[float], aspect: float, info: dict) -> tuple[int, int, int, int]:
    """Crop (w,h,x,y) of aspect w/h INSIDE `box` (a collab tile: straight from the tile box, never a pixel of the neighbouring tile), centred."""
    W, H = int(info["width"]), int(info["height"])
    x, y, w, h = box
    if w / h > aspect:
        ch, cw = h, h * aspect
    else:
        cw, ch = w, w / aspect
    cw, ch = min(_even(cw), int(w) // 2 * 2), min(_even(ch), int(h) // 2 * 2)
    cx, cy = x + w / 2, y + h / 2
    return cw, ch, int(max(0, min(W - cw, round(cx - cw / 2)))), int(max(0, min(H - ch, round(cy - ch / 2))))


def face_crop(face: dict, info: dict, aspect: float, ratio: float, ypos: float = 0.46, min_h: int = 360) -> tuple[int, int, int, int]:
    """Crop (w,h,x,y) of aspect w/h around a face; the face height is `ratio` of the crop height."""
    W, H = int(info["width"]), int(info["height"])
    ty0, ty1 = int(info.get("crop_min_y") or 0), int(info.get("crop_max_y") or H)
    ch = max(min_h, face["fh"] / ratio)
    cw = ch * aspect
    if cw > W:
        cw, ch = W, W / aspect
    if ch > ty1 - ty0:
        ch, cw = ty1 - ty0, (ty1 - ty0) * aspect
    cw, ch = _even(cw), _even(ch)
    x = int(max(0, min(W - cw, round(face["cx"] - cw / 2))))
    y = int(max(ty0, min(ty1 - ch, round(face["cy"] - ypos * ch))))
    return cw, ch, x, y


# =====================================================================================================================
# filter builders (one per target type).  Geom works in "input pixels" (k = input scale vs source) and output size (ow, oh)
# =====================================================================================================================
class Geom:
    def __init__(self, info: dict, tracks: Tracks, options: dict, k: float = 1.0, out_scale: float = 1.0, final_quality: bool = True):
        self.info, self.tracks, self.options, self.k, self.m, self.hq = info, tracks, options, k, out_scale, final_quality
        self.ratio = float(options.get("target_face_ratio", 0.26))
        self.faces_out: list[dict] = []     # per built block: face boxes in 1080x1920 output px (for the duo caption-vs-face QA)

    # -- helpers
    def _chain_tail(self, w: int, h: int) -> str:
        parts = []
        if self.hq and self.options.get("denoise", True):
            parts.append("hqdn3d=1.2:1.0:2.5:2.5")
        parts.append(f"scale={w}:{h}:flags={SCALE_FLAGS}")
        if self.hq and float(self.options.get("sharpen", 0) or 0) > 0:
            parts.append(f"unsharp=5:5:{float(self.options['sharpen']):.2f}:5:5:0.0")
        parts.append("setsar=1")
        return ",".join(parts)

    def _sample_times(self, t0: float, t1: float, step: float = 0.2) -> list[float]:
        n = max(1, int(math.ceil((t1 - t0) / step)))
        return [t0 + i * (t1 - t0) / n for i in range(n + 1)]

    def _crop_expr(self, pid: str, t0: float, t1: float, cw: int, ch: int, y: int, x_static: int, lo: int, hi: int, follow: bool = True):
        """crop=...:x=<curve over the sub-range>:y=<static> in input px; t is local to the sub-range."""
        k = self.k
        xs_expr = str(int(round(x_static * k)))
        if follow and self.tracks.has(pid):
            ts = self._sample_times(t0, t1)
            cxs = [box_to_face(self.tracks.box_at(pid, t))["cx"] for t in ts]
            sm = _median3(cxs)
            import pipeline as P
            pts = [(round(t - t0, 3), int(round(max(lo, min(hi - cw, c - cw / 2)) * k))) for t, c in zip(ts, sm)]
            if max(x for _, x in pts) - min(x for _, x in pts) > 6 * k:
                xs_expr = P._crop_curve_expr(pts, "t")
            else:
                xs_expr = str(int(round(sorted(x for _, x in pts)[len(pts) // 2])))
        return f"crop={_even(cw * k)}:{_even(ch * k)}:x='{xs_expr}':y={int(round(y * k))}"

    def _median_face(self, pid: str, t0: float, t1: float) -> dict:
        faces = [box_to_face(self.tracks.box_at(pid, t)) for t in self._sample_times(t0, t1)]
        mid = lambda key: sorted(f[key] for f in faces)[len(faces) // 2]
        return {"cx": mid("cx"), "cy": mid("cy"), "fh": mid("fh")}

    def _person_cell(self, pid: str, t0: float, t1: float, ow: int, oh: int, ratio: float, ypos: float, tag: str):
        """One person -> (crop filter string with scale to ow x oh, face box inside the cell in output px or None)."""
        aspect = ow / oh
        vis = self.tracks.visual.get(str(pid))
        if not self.tracks.has(pid):
            return None, None
        box = self.tracks.box_at(pid, (t0 + t1) / 2)
        if vis == "tile":
            cw, ch, x, y = inscribed_crop(box, aspect, self.info)
            cexpr = f"crop={_even(cw * self.k)}:{_even(ch * self.k)}:x={int(round(x * self.k))}:y={int(round(y * self.k))}"
            return f"{cexpr},{self._chain_tail(ow, oh)}", None
        face = self._median_face(pid, t0, t1)
        cw, ch, x, y = face_crop(face, self.info, aspect, ratio, ypos)
        cexpr = self._crop_expr(pid, t0, t1, cw, ch, y, x, 0, int(self.info["width"]))
        s = oh / ch
        fb = [(box[0] - x) * s, (box[1] - y) * s, box[2] * s, box[3] * s]
        return f"{cexpr},{self._chain_tail(ow, oh)}", fb

    # -- targets
    def build(self, lab_in: str, target: dict, zoom: float, t0: float, t1: float, tag: str, scale_out: bool = True):
        """Filter lines turning stream [lab_in] (a sub-range, pts reset) into a 1080x1920 (x m) yuv420p stream [<tag>].  Returns (lines, label, meta)."""
        typ = target["type"]
        W, H = int(round(1080 * self.m)), int(round(1920 * self.m))
        lines: list[str] = []
        meta: dict = {"type": typ}
        if typ == "face" and self.tracks.has(target["pid"]):
            pid = target["pid"]
            if self.tracks.visual.get(pid) == "tile":
                box = self.tracks.box_at(pid, (t0 + t1) / 2)
                cw, ch, x, y = inscribed_crop(box, 9 / 16, self.info)
                cexpr = f"crop={_even(cw * self.k)}:{_even(ch * self.k)}:x={int(round(x * self.k))}:y={int(round(y * self.k))}"
            else:
                import pipeline as P
                face = self._median_face(pid, t0, t1)
                zf = max(1.0, float(zoom or 1.0))
                cw, ch, x, y = P.v2_crop_window(face, self.info, self.ratio, tighten=1.0 / zf, tight_floor=500)
                cexpr = self._crop_expr(pid, t0, t1, cw, ch, y, x, 0, int(self.info["width"]))
            lines.append(f"[{lab_in}]{cexpr},{self._chain_tail(W, H)},format=yuv420p[{tag}]")
            return lines, tag, meta
        if typ == "manual":
            cw, ch, x, y = cover_crop(target["box"] if max(target["box"]) > 1.5 else _box_px(target["box"], int(self.info["width"]), int(self.info["height"])), 9 / 16, self.info)
            cexpr = f"crop={_even(cw * self.k)}:{_even(ch * self.k)}:x={int(round(x * self.k))}:y={int(round(y * self.k))}"
            lines.append(f"[{lab_in}]{cexpr},{self._chain_tail(W, H)},format=yuv420p[{tag}]")
            return lines, tag, meta
        if typ == "duo" and all(self.tracks.has(p) for p in target["pids"]):
            h2 = H // 2
            cells, faces_out = [], []
            lines.append(f"[{lab_in}]split=2[{tag}i0][{tag}i1]")
            for j, pid in enumerate(target["pids"]):
                cexpr, fb = self._person_cell(pid, t0, t1, W, h2, 0.34, 0.46, f"{tag}c{j}")
                lines.append(f"[{tag}i{j}]{cexpr},format=yuv420p[{tag}c{j}]")
                cells.append(f"[{tag}c{j}]")
                if fb:
                    faces_out.append([fb[0] / self.m, fb[1] / self.m + (j * 960), fb[2] / self.m, fb[3] / self.m])
            lines.append("".join(cells) + f"vstack=inputs=2,drawbox=x=0:y={h2 - int(DIVIDER_PX * self.m / 2)}:w={W}:h={max(1, int(DIVIDER_PX * self.m))}:color={DIVIDER_COLOR}:t=fill,format=yuv420p[{tag}]")
            meta["faces_out"] = faces_out
            return lines, tag, meta
        if typ == "grid" and target["pids"] and all(self.tracks.has(p) for p in target["pids"]) and len(target["pids"]) <= 6:
            pids = target["pids"]
            n = len(pids)
            rows = int(math.ceil(n / 2))
            cw_o, ch_o = W // 2, H // rows
            n_cells = rows * 2
            n_blur = n_cells - n
            lines.append(f"[{lab_in}]split={n_cells}" + "".join(f"[{tag}i{j}]" for j in range(n_cells)))
            labels = []
            for j in range(n_cells):
                if j < n:
                    cexpr, _fb = self._person_cell(pids[j], t0, t1, cw_o, ch_o, 0.40, 0.45, f"{tag}c{j}")
                    lines.append(f"[{tag}i{j}]{cexpr},format=yuv420p[{tag}c{j}]")
                else:   # empty cell: blurred frame
                    lines.append(f"[{tag}i{j}]scale={cw_o}:{ch_o}:force_original_aspect_ratio=increase,crop={cw_o}:{ch_o},boxblur=20:2,eq=brightness=-0.04,setsar=1,format=yuv420p[{tag}c{j}]")
                labels.append(f"[{tag}c{j}]")
            row_labels = []
            for r in range(rows):
                lines.append(labels[2 * r] + labels[2 * r + 1] + f"hstack=inputs=2[{tag}r{r}]")
                row_labels.append(f"[{tag}r{r}]")
            stack = "".join(row_labels) + (f"vstack=inputs={rows}" if rows > 1 else "null")
            gap = max(1, int(DIVIDER_PX * self.m))
            boxes = [f"drawbox=x={cw_o - gap // 2}:y=0:w={gap}:h={H}:color={DIVIDER_COLOR}:t=fill"]
            boxes += [f"drawbox=x=0:y={r * ch_o - gap // 2}:w={W}:h={gap}:color={DIVIDER_COLOR}:t=fill" for r in range(1, rows)]
            lines.append(f"{stack},{','.join(boxes)},format=yuv420p[{tag}]")
            meta.update(rows=rows, cell=[cw_o, ch_o], empty=n_blur)
            return lines, tag, meta
        # wide (also the fallback for any target whose track has no data)
        import pipeline as P
        info = self.info
        wide_crop = ""
        fg_h = round(1080 * info["height"] / info["width"])
        if info.get("crop_max_y") or info.get("crop_min_y"):
            cmin, cmax = int(info.get("crop_min_y") or 0), int(info.get("crop_max_y") or info["height"])
            wide_crop = f",crop=iw:{round((cmax - cmin) * self.k)}:0:{round(cmin * self.k)}"
            fg_h = round(1080 * (cmax - cmin) / info["width"])
        lines.append(f"[{lab_in}]{wide_crop.lstrip(',') + ',' if wide_crop else ''}split=2[{tag}bg][{tag}fg]")
        lines.append(P._blur_fill_graph(f"{tag}bg", f"{tag}fg", f"{tag}w", fg_h))
        lines.append(f"[{tag}w]scale={W}:{H}:flags={SCALE_FLAGS},setsar=1,format=yuv420p[{tag}]")
        meta["type"] = "wide" if typ != "wide" else typ
        return lines, tag, meta


# =====================================================================================================================
# timeline of the base render
# =====================================================================================================================
_PIECE_RE = re.compile(r"^\[s(\d+)\]trim=start_frame=(\d+):end_frame=(\d+)", re.M)


def parse_filter_pieces(text: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for _i, a, b in _PIECE_RE.findall(text)]


def eval_ffexpr(expr: str, t: float) -> float:
    """Evaluate the crop-x expressions pipeline.py writes (if/lt/+-*/ and t)."""
    py = expr.replace("if(", "_if(").replace("lt(", "_lt(").replace("gte(", "_gte(")
    env = {"_if": lambda c, a, b: a if c else b, "_lt": lambda a, b: a < b, "_gte": lambda a, b: a >= b, "t": t}
    return float(eval(py, {"__builtins__": {}}, env))  # noqa: S307 - the expression comes from our own renderer


def piece_crop0(line: str, t: float) -> tuple[int, int, float, int] | None:
    m = re.search(r"crop=(\d+):(\d+):x='?(.*?)'?:y=(\d+)[,\[]", line)
    if not m:
        return None
    try:
        return int(m.group(1)), int(m.group(2)), eval_ffexpr(m.group(3), t), int(m.group(4))
    except Exception:  # noqa: BLE001
        return None


def _gray(cmd: list[str], w: int, h: int):
    import numpy as np
    r = subprocess.run(cmd, capture_output=True)
    if len(r.stdout) < w * h:
        return None
    return np.frombuffer(r.stdout[: w * h], dtype=np.uint8).reshape(h, w).astype("float32")


def verify_start(source: Path, vertical: Path, filt_text: str, pieces, start: float, src_fps: float) -> tuple[float, float]:
    """Find the clip start (seconds in the source) whose frames match the rendered clip: search +-3 source frames around `start`.
    Returns (best_start, mean abs diff).  A correct start gives a small diff; large = unverified."""
    line = next((ln for ln in filt_text.split(";\n") if ln.startswith("[s0]")), "")
    k = 3
    t_loc = k / FPS
    pc = piece_crop0(line, t_loc)
    if pc is None or not pieces:
        return start, 99.0
    cw, ch, x, y = pc[0], pc[1], pc[2], pc[3]
    out = _gray(["ffmpeg", "-v", "error", "-ss", f"{k / FPS:.3f}", "-i", str(vertical), "-frames:v", "1", "-vf", "scale=54:96,format=gray", "-f", "rawvideo", "-"], 54, 96)
    if out is None:
        return start, 99.0
    best = (start, 1e9)
    for d in range(-3, 4):
        st = start + d / src_fps
        ts = st + (pieces[0][0] + k) / FPS
        cand = _gray(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, ts):.4f}", "-i", str(source), "-frames:v", "1", "-vf",
                      f"crop={cw}:{ch}:{int(round(x))}:{y},scale=54:96,format=gray", "-f", "rawvideo", "-"], 54, 96)
        if cand is None:
            continue
        diff = float(abs(cand[30:62] - out[30:62]).mean())      # centre rows: captions / hook live elsewhere
        if diff < best[1]:
            best = (st, diff)
    return best


def _slug_parts(slug: str):
    m = re.match(r"^ac-(?P<vid>.+)-(?P<stamp>\d{8}-\d{6})-clip(?P<idx>\d+)(?P<fix>-fix\d+)?$", slug)
    return m.groupdict() if m else None


def resolve_source(slug: str, project_url: str | None = None) -> Path:
    parts = _slug_parts(slug)
    vid = parts["vid"] if parts else None
    if not vid and project_url:
        m = re.search(r"[?&]v=([^&]+)", project_url)
        vid = m.group(1) if m else None
    if vid:
        p = HERE / "sources" / vid / "source.mp4"
        if p.is_file():
            return p
    raise EditError(f"sumber video untuk {slug} tidak ditemukan (sources\\<id>\\source.mp4)")


def report_start(slug: str) -> float | None:
    parts = _slug_parts(slug)
    if not parts:
        return None
    rp = ROOT / "outputs" / parts["vid"] / parts["stamp"] / "report.json"
    try:
        rep = json.loads(rp.read_text(encoding="utf-8"))
        c = next(c for c in rep["clips"] if int(c["index"]) == int(parts["idx"]))
        return float(c["source_start"])
    except Exception:  # noqa: BLE001
        return None


def load_timeline(rdir: Path, source: Path | None = None, start_hint: float | None = None, vertical: Path | None = None, use_cache: bool = True) -> dict:
    """Timeline of a rendered clip: {slug, start, fps, source, src_w, src_h, src_fps, out_total, pieces:[[pa,pb]..], frames, args?, verified_diff}.
    Source: <slug>-timeline.json (written by pipeline.py since the Edit Video update), else rebuilt from <slug>-filter.txt (+ report.json start,
    verified against the rendered frames).  Cached in edit\\timeline.json."""
    rdir = Path(rdir)
    slug = rdir.name
    cache = rdir / "edit" / "timeline.json"
    side = rdir / f"{slug}-timeline.json"
    filt = rdir / f"{slug}-filter.txt"
    if use_cache and cache.is_file() and (not filt.is_file() or cache.stat().st_mtime >= filt.stat().st_mtime):
        return json.loads(cache.read_text(encoding="utf-8"))
    import pipeline as P
    if side.is_file():
        tl = json.loads(side.read_text(encoding="utf-8"))
        src = Path(tl["source"])
        info = P._source_info(src)
        tl.update(src_w=info["width"], src_h=info["height"], src_fps=info["fps"], verified_diff=0.0)
    else:
        if not filt.is_file():
            raise EditError(f"{filt.name} tidak ada: render ini tidak bisa dipakai untuk Edit video")
        text = filt.read_text(encoding="utf-8")
        pieces = parse_filter_pieces(text)
        if not pieces:
            raise EditError("filter graph tanpa potongan")
        src = Path(source) if source else resolve_source(slug)
        info = P._source_info(src)
        st0 = start_hint if start_hint is not None else report_start(slug)
        if st0 is None:
            raise EditError("waktu mulai klip di sumber tidak diketahui")
        if abs(info["fps"] - FPS) < 0.01:
            st0 = math.ceil(st0 * info["fps"] - 1e-6) / info["fps"]
        vid = Path(vertical) if vertical else next(rdir.glob("*-vertical.mp4"))
        best, diff = verify_start(src, vid, text, pieces, st0, info["fps"])
        tl = {"slug": slug, "start": best, "fps": FPS, "source": str(src), "pieces": [list(p) for p in pieces],
              "out_total": sum(b - a for a, b in pieces) / FPS, "src_w": info["width"], "src_h": info["height"], "src_fps": info["fps"],
              "verified_diff": round(diff, 2), "start_guess": st0}
    tl["frames"] = int(round(sum(b - a for a, b in tl["pieces"])))
    out0, acc = [], 0
    for a, b in tl["pieces"]:
        out0.append(acc)
        acc += b - a
    tl["out0"] = out0
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({k: v for k, v in tl.items() if k != "args"}), encoding="utf-8")
    except OSError:
        pass
    return tl


def split_by_pieces(f0: int, f1: int, tl: dict) -> list[tuple[int, int, int]]:
    """Output frames [f0,f1) -> [(src_a, src_b, out_a)] in the clip's 25 fps source-frame domain (one entry per base piece crossed)."""
    res = []
    for (pa, pb), o0 in zip(tl["pieces"], tl["out0"]):
        o1 = o0 + (pb - pa)
        a, b = max(f0, o0), min(f1, o1)
        if b > a:
            res.append((pa + (a - o0), pa + (b - o0), a))
    return res


# =====================================================================================================================
# context: DB row, edit data, user edits
# =====================================================================================================================
def _db():
    import db
    return db


def _edit_data(edit_dir: Path) -> dict:
    need = ("speakers", "faces", "framing_auto", "captions_auto")
    data = {}
    for k in need:
        p = edit_dir / f"{k}.json"
        if not p.is_file():
            raise EditError(f"{p.name} belum ada di {edit_dir} (jalankan prepare-edit dulu)")
        data[k] = json.loads(p.read_text(encoding="utf-8"))
    return data


def read_edits(clip_id: int | None, edit_dir: Path) -> tuple[dict, str]:
    """The user's draft: clip_edits version 0 (DB preferred when it has a row), else renders\\<name>\\edit\\draft.json, else {}."""
    if clip_id is not None:
        try:
            con = _db().connect()
            try:
                r = con.execute("SELECT edits_json FROM clip_edits WHERE clip_id=? AND version=0", (clip_id,)).fetchone()
            finally:
                con.close()
            if r is not None:
                return normalize_edits(json.loads(r[0] or "{}")), "db"
        except Exception:  # noqa: BLE001 - table missing (migration 0003 not applied) -> file fallback
            pass
    p = edit_dir / "draft.json"
    if p.is_file():
        return normalize_edits(json.loads(p.read_text(encoding="utf-8"))), "file"
    return normalize_edits({}), "none"


def normalize_edits(e: dict) -> dict:
    e = e.get("edits", e) if isinstance(e, dict) else {}
    out = {"framing": list(e.get("framing") or []), "captions": list(e.get("captions") or []), "people": list(e.get("people") or []),
           "speaker_fixes": list(e.get("speaker_fixes") or []), "trim": e.get("trim") or {"in": None, "out": None}}
    if isinstance(e.get("sfx"), dict) and (e["sfx"].get("deleted") or e["sfx"].get("items")):
        out["sfx"] = e["sfx"]                 # SFX edits ride along (applied by edit_audio after the picture render, never by the video graph)
    for k_ in ("vfx", "beats"):               # P3: effect / beat edits (same diff model as sfx); an empty block is not stored, so an old clip compares equal
        if isinstance(e.get(k_), dict) and (e[k_].get("deleted") or e[k_].get("items")):
            out[k_] = e[k_]
    try:                                      # keys of edit_schema.json nobody renders yet (texts / track_fixes / commentary): keep them in the stored version instead of dropping them
        import edit_schema as _sch
        for k in _sch.edit_keys():
            if k not in out and k not in ("sfx", "vfx", "beats") and e.get(k):
                out[k] = e[k]
    except Exception:  # noqa: BLE001
        pass
    return out


class Ctx:
    """Everything one render needs (built by load_ctx; tests build it from a directory)."""
    pass


def load_ctx(rdir: Path, clip_id: int | None = None, clip_row=None, edits: dict | None = None) -> Ctx:
    import pipeline as P
    rdir = Path(rdir).resolve()
    c = Ctx()
    c.rdir, c.slug, c.clip_id = rdir, rdir.name, clip_id
    c.edit_dir = rdir / "edit"
    c.vertical = next(iter(sorted(p for p in rdir.glob("*-vertical.mp4") if not p.name.endswith("-clean.mp4"))), None)
    if c.vertical is None:
        raise EditError("render tidak punya *-vertical.mp4")
    c.template = clip_row["template"] if clip_row is not None and "template" in clip_row.keys() else None
    if not c.template:
        try:
            c.template = json.loads(next(rdir.glob("*-meta.json")).read_text(encoding="utf-8")).get("template")
        except Exception:  # noqa: BLE001
            c.template = None
    c.template = c.template or "podcast"
    start_hint = None
    url = None
    if clip_row is not None:
        keys = clip_row.keys()
        start_hint = clip_row["source_start_s"] if "source_start_s" in keys else None
        try:
            con = _db().connect()
            pr = con.execute("SELECT source_url FROM projects WHERE id=?", (clip_row["project_id"],)).fetchone()
            url = pr[0] if pr else None
            con.close()
        except Exception:  # noqa: BLE001
            pass
    src = None
    try:
        src = resolve_source(c.slug, url)
    except EditError:
        pass
    side = rdir / f"{c.slug}-timeline.json"
    if start_hint is not None and not side.is_file():
        rs = report_start(c.slug)
        start_hint = rs if rs is not None else start_hint
    c.tl = load_timeline(rdir, src, start_hint, c.vertical)
    c.data = _edit_data(c.edit_dir)
    c.edits, c.edits_source = (normalize_edits(edits), "arg") if edits is not None else read_edits(clip_id, c.edit_dir)
    c.src = Path(c.tl["source"])
    c.info = {"width": c.tl["src_w"], "height": c.tl["src_h"], "fps": c.tl["src_fps"]}
    bj = HERE / "sources" / c.src.parent.name / "burnin.json"
    try:
        b = json.loads(bj.read_text(encoding="utf-8"))
        for k in ("crop_max_y", "crop_min_y"):
            if b.get(k):
                c.info[k] = int(b[k])
    except Exception:  # noqa: BLE001
        pass
    cand = {"template": c.template, "v2": {**P.V4_AUTO_ON, **P.V4_AUTO_DEFAULTS}}
    c.options = P.v2_options({}, cand)
    c.people = apply_people(c.data["speakers"].get("people", []), c.edits["people"])
    if c.edits.get("track_fixes"):            # P1: merge / split / add_person / assign_speaker on top of faces.json (track_fixes.py = the same pure function as GET /edit)
        import track_fixes as _TF
        _eff = _TF.effective(c.data["faces"], c.people, c.edits["track_fixes"], edit_dir=c.edit_dir)
        c.data["faces"] = {**c.data["faces"], "tracks": _eff["tracks"]}
        _ov = {str(x.get("pid")): x for x in c.edits["people"]}
        c.people = [({**p, "name": _ov[str(p["pid"])]["name"]} if str(p["pid"]) in _ov and _ov[str(p["pid"])].get("name") else p) for p in _eff["people"]]
    c.turns = c.data["speakers"].get("turns", [])
    c.tracks = Tracks(c.data["faces"], c.people, c.info["width"], c.info["height"])
    c.total_frames = c.tl["frames"]
    c.fps = FPS
    load_vfx(c)
    prepare_hook(c)
    c.layer = build_layer(c)
    return c


def hook_meta(rdir: Path) -> dict:
    """What the original render knows about its title: {text, style, layout{top,bottom,panel}, persistent, seconds}."""
    try:
        m = json.loads(next(iter(sorted(Path(rdir).glob("*-meta.json")))).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return {"text": str(m.get("hook") or "").strip(), "style": m.get("hook_style") or "title", "layout": m.get("hook_layout") or {}, "persistent": bool(m.get("hook_persistent")),
            "seconds": m.get("hook_seconds")}


def teaser_audio(graph: str, mute: bool) -> str:
    """Base graph with the opening teaser's audio statement (`[1:a]atrim=...[a0]`, the first piece) silent (`volume=0`) or playing its own sound."""
    gl = graph.split(GSEP)
    for gi, gln in enumerate(gl):
        if gln.startswith("[1:a]atrim=") and gln.endswith("[a0]"):
            body = gln[:-4]
            body = body[:-len(",volume=0")] if body.endswith(",volume=0") else body
            gl[gi] = body + (",volume=0" if mute else "") + "[a0]"
            return GSEP.join(gl)
    raise EditError("graph tidak punya potongan audio pertama yang dikenali (teaser)")


def swipe_blur_graph(graph: str, sigma: float = 10.0) -> str:
    """Add the horizontal motion blur (teaser.swipe_blur_lines) to the swipe of a graph rendered without it.  A graph that already has it is returned unchanged."""
    import teaser as TZ
    if "_mb]" in graph:
        return graph
    gl = graph.split(GSEP)
    for gi, gln in enumerate(gl):
        m = re.match(r"^(\[\w+\]\[swp\]overlay=.*enable='between\(t,([\d.]+),([\d.]+)\)')\[(\w+)\]$", gln)
        if m:
            out = m.group(4)
            gl[gi:gi + 1] = [m.group(1) + f"[{out}pre]"] + TZ.swipe_blur_lines(f"{out}pre", out, float(m.group(2)), float(m.group(3)), sigma)
            return GSEP.join(gl)
    raise EditError("graph tidak punya swipe yang dikenali, jadi motion blur-nya tidak bisa ditambahkan")


def teaser_meta(rdir: Path) -> dict:
    """{on, seconds, muted} of the render's opening teaser ({} when there is none)."""
    try:
        m = json.loads(next(iter(sorted(Path(rdir).glob("*-meta.json")))).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    t = m.get("teaser") or {}
    return {"on": bool(t.get("on")), "seconds": t.get("seconds"), "muted": bool(t.get("muted")), "blur": bool(t.get("motion_blur"))} if t.get("on") else {}


def hook_fade_out(graph: str, secs: float) -> str:
    """Base graph with the title input (`[N:v]...[hk]`) fading out after `secs` seconds (0.25 s fade) so it is only on screen at the start."""
    gl = graph.split(GSEP)
    for gi, gln in enumerate(gl):
        if gln.endswith("[hk]") and re.match(r"^\[\d+:v\]", gln):
            gl[gi] = gln[:-4] + f",fade=t=out:st={max(0.0, secs - 0.25):.3f}:d=0.25:alpha=1[hk]"
    return GSEP.join(gl)


def teaser_assets(rdir: Path) -> dict | None:
    """The opening teaser of a render as pictures + timing, read from the render's own filter graph (so it always matches the file):
    {frames, fps, pattern, hold, swipe_png, reveal, offset, swipe:{t0, dur, frame_w, panel_w}}.  None when the render has no teaser or its pictures are gone."""
    rdir = Path(rdir)
    tdir = rdir / "work" / "teaser"
    frames = sorted(tdir.glob("open-[0-9][0-9][0-9].png"))
    swipe = rdir / "work" / "teaser-swipe.png"
    graph = next(iter(sorted(rdir.glob("*-filter.txt"))), None)
    if not frames or not (tdir / "open-hold.png").is_file() or not swipe.is_file() or graph is None:
        return None
    g = graph.read_text(encoding="utf-8")
    m_rev = re.search(r"\[oseq\]overlay=[^\n;]*enable='lt\(t,([\d.]+)\)'", g)
    m_off = re.search(r"\[ohold\]overlay=[^\n;]*enable='between\(t,([\d.]+),([\d.]+)\)'", g)
    m_sw = re.search(r"\[swp\]overlay=x='([\d.]+)-\(([\d.]+)\+([\d.]+)\)\*pow\(clip\(\(t-([\d.]+)\)/([\d.]+),0,1\)", g)
    if not (m_rev and m_off and m_sw):
        return None
    return {"frames": len(frames), "fps": FPS, "pattern": str(tdir / "open-%03d.png"), "hold": str(tdir / "open-hold.png"), "swipe_png": str(swipe), "reveal": float(m_rev.group(1)),
            "offset": float(m_off.group(2)), "swipe": {"t0": float(m_sw.group(4)), "dur": float(m_sw.group(5)), "frame_w": float(m_sw.group(1)), "panel_w": float(m_sw.group(3))}}


def logo_asset(c: Ctx) -> Path:
    """The square transparent mark of the clip's template (assets/brand/logo-intro-<template>.png)."""
    tpl = c.options.get("tpl")
    tid = (tpl.get("id") if isinstance(tpl, dict) else None) or "podcast"
    f = Path(__file__).resolve().parent / "assets" / "brand" / f"logo-intro-{tid}.png"
    if not f.is_file():
        f = Path(__file__).resolve().parent / "assets" / "brand" / "logo-intro-podcast.png"
    if not f.is_file():
        raise EditError("Gambar logo untuk template ini tidak ada (assets/brand/logo-intro-*.png).")
    return f


def title_anim_graph(graph: str, anim: dict | None, hook_secs: float | None, total_s: float) -> str:
    """The hook title's in / out animation (anim_presets.TITLE_IN / TITLE_OUT) on a graph that carries the title input (`[N:v]...[hk]` + `[vb][hk]overlay=...`).
    Default choice and no hook_secs = the graph as it is.  The title's own fade-in of the original (0.25 s) is replaced by the chosen preset."""
    import anim_presets as AP
    cfg = AP.normalise({"title": (anim or {}).get("title") if isinstance(anim, dict) else None})["title"]
    if cfg == AP.normalise(None)["title"]:
        return graph
    gl = graph.split(GSEP)
    hi = next((i for i, ln in enumerate(gl) if ln.endswith("[hk]") and re.match(r"^\[\d+:v\]", ln)), None)
    oi = next((i for i, ln in enumerate(gl) if "[hk]overlay=" in ln), None)
    if hi is None or oi is None:
        return graph                                                  # a render without a title picture: nothing to animate
    m = re.search(r"enable='gte\(t,([\d.]+)\)'", gl[oi])
    t_in = float(m.group(1)) if m else 0.0
    t_out = float(hook_secs) if hook_secs else (float(total_s) if cfg["out"] != "none" else None)
    in_id, out_id = cfg["in"], cfg["out"]
    fade, y = AP.title_overlay_expr(in_id, out_id, t_in, t_out)
    if hook_secs and out_id == "none":                                  # legacy: a fixed number of seconds on screen fades out
        fade = (fade + "," if fade else "") + f"fade=t=out:st={max(0.0, float(hook_secs) - 0.25):.3f}:d=0.25:alpha=1"
    src = re.match(r"^(\[\d+:v\])", gl[hi]).group(1)
    gl[hi] = f"{src}format=rgba" + ("," + fade if fade else "") + "[hk]"
    if y != "0":
        gl[oi] = gl[oi].replace("[hk]overlay=0:0:", f"[hk]overlay=0:y='{y}':", 1)
    return GSEP.join(gl)


def prepare_hook(c: Ctx) -> None:
    """edits.hook -> c.hook_png (a new title picture, same panel / margins as the original) and c.hook_secs (seconds on screen, None = as the original).  Only the plain
    'title' hook can be re-typed; number cards / opening-caption hooks (other templates) are refused with a clear message."""
    import pipeline as P
    c.hook_png, c.hook_secs = None, None
    hk = c.edits.get("hook")
    if not hk:
        return
    m = hook_meta(c.rdir)
    c.hook_secs = hk.get("seconds")
    text = (hk.get("text") or "").strip()
    if not text or text.upper() == (m.get("text") or "").upper():
        return                                                 # only the duration changes: the original picture stays
    if m.get("style") not in (None, "title") or not m.get("text"):
        raise EditError(f"Hook gaya '{m.get('style')}' belum bisa diganti teksnya di editor.")
    lay = m.get("layout") or {}
    opts = c.options
    gtop = max(int(1920 * float(opts.get("hook_top_frac", 0.085))) + 4, 160)
    panel = dict(opts.get("hook_panel") or {}) if lay.get("panel") else None
    min_size = int(opts.get("hook_min_size", 52)) if opts.get("auto_captions") else 52
    bottom = lay.get("bottom")
    hdir = c.edit_dir / "hook"
    hdir.mkdir(parents=True, exist_ok=True)
    ref = P.v2_make_hook_png(m["text"], hdir / "_ref.png", top=gtop, bottom=bottom, min_size=min_size, panel=panel)
    top = gtop + (int(lay["top"]) - int(ref["top"]) if lay.get("top") is not None else 0)       # land on the exact margin the original title had
    tag = hashlib.sha1(json.dumps([text.upper(), top, bottom, bool(panel), min_size]).encode()).hexdigest()[:10]
    dest = hdir / f"hook-{tag}.png"
    info = P.v2_make_hook_png(text, dest, top=top, bottom=bottom, min_size=min_size, panel=panel)
    x0, _y0, x1, _y1 = info["text_bbox"]
    if x1 - x0 > 1050:
        raise EditError("Teks hook terlalu panjang untuk muat di layar. Persingkat teksnya.")
    c.hook_png = dest


# =====================================================================================================================
# VFX replay (P3 C): strip the render's effect block, build it again from the effective items
# =====================================================================================================================
def _VE():
    """vfx\\edit.py (merge of the sidecar items with edits.vfx), through edit_core so a half-built vfx package never breaks the editor."""
    import edit_core as EC
    return EC.vfx_edit()


def load_vfx(c: Ctx) -> None:
    """c.vfx_side (the render's <slug>-vfx.json, {} for a render without one), c.vfx_auto (its items as the editor sees them), c.vfx_items (effective list = auto + edits.vfx).
    Any problem reading them leaves the clip as an old clip (no effects, nothing replayed)."""
    c.vfx_side, c.vfx_auto, c.vfx_items, c.vfx_ok = {}, [], [], True
    try:
        VE = _VE()
        c.vfx_side = VE.sidecar(c.rdir) or {}
        c.vfx_auto = VE.auto_items_for_dir(c.rdir)
        c.vfx_items = VE.effective(c.vfx_auto, c.edits.get("vfx"))
    except Exception:  # noqa: BLE001
        c.vfx_ok = False
        if c.edits.get("vfx"):
            raise


def _same_vfx(e: dict, s: dict | None) -> bool:
    """An effective item equals the sidecar item of the same id (time, preset, intensity, length, params): nothing to re-render."""
    if s is None or e.get("preset") != s.get("preset") or int(e.get("intensity") or 2) != int(s.get("intensity") or 2):
        return False
    return abs(float(e["t"]) - float(s["t"])) < 0.005 and abs(float(e["end"]) - float(s["end"])) < 0.005 and (e.get("params") or {}) == (s.get("params") or {})


def vfx_diff(c: Ctx) -> list[dict]:
    """What the user changed against the render's own effects: [{id, kind: 'deleted'|'added'|'changed', preset, t, end}] (old AND new window of a moved / changed one)."""
    side = {i["id"]: i for i in (c.vfx_side.get("items") or []) if isinstance(i, dict) and i.get("id")}
    eff = {e["id"]: e for e in c.vfx_items}
    out = []
    for i, s in side.items():
        if i not in eff:
            out.append({"id": i, "kind": "deleted", "preset": s["preset"], "t": s["t"], "end": s["end"]})
        elif not _same_vfx(eff[i], s):
            out.append({"id": i, "kind": "changed", "preset": s["preset"], "t": s["t"], "end": s["end"]})
            out.append({"id": i, "kind": "changed", "preset": eff[i]["preset"], "t": eff[i]["t"], "end": eff[i]["end"]})
    for i, e in eff.items():
        if i not in side:
            out.append({"id": i, "kind": "added", "preset": e["preset"], "t": e["t"], "end": e["end"]})
    return out


def _subtract(a: float, b: float, cuts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """[a, b) minus the union of `cuts` (seconds)."""
    segs = [(a, b)]
    for x0, x1 in cuts:
        nxt = []
        for s0, s1 in segs:
            if x1 <= s0 or x0 >= s1:
                nxt.append((s0, s1))
                continue
            if x0 > s0:
                nxt.append((s0, x0))
            if x1 < s1:
                nxt.append((x1, s1))
        segs = nxt
    return [(x, y) for x, y in segs if y - x > 1e-6]


def face_box_out(c: Ctx, target: dict, zoom: float, t0: float, t1: float) -> dict | None:
    """Face {cx, cy, h} in 1080x1920 output px that a user framing block shows over [t0, t1], None when it shows no single face (wide / grid / lost track).
    face -> the crop of Geom.build; duo -> the first person's cell (top half)."""
    import pipeline as P
    geom = Geom(c.info, c.tracks, c.options, k=1.0, out_scale=1.0, final_quality=False)
    typ = (target or {}).get("type")
    if typ == "face" and c.tracks.has(target["pid"]) and c.tracks.visual.get(target["pid"]) != "tile":
        face = geom._median_face(target["pid"], t0, t1)
        zf = max(1.0, float(zoom or 1.0))
        cw, ch, x, y = P.v2_crop_window(face, c.info, geom.ratio, tighten=1.0 / zf, tight_floor=500)
        s = 1920.0 / ch
        return {"cx": (face["cx"] - x) * s, "cy": (face["cy"] - y) * s, "h": face["fh"] / 1.08 * s}
    if typ == "duo" and target.get("pids") and c.tracks.has(target["pids"][0]):
        _f, fb = geom._person_cell(target["pids"][0], t0, t1, 1080, 960, 0.34, 0.46, "d")
        if fb:
            return {"cx": fb[0] + fb[2] / 2, "cy": fb[1] + fb[3] / 2, "h": fb[3]}
    return None


def scene_for_edit(c: Ctx) -> dict:
    """The render's scene (sidecar) with the faces of the user's framing blocks: piece_geo is cut around each block and the block's own face box goes first.
    The block's captions are laid out again by the edit renderer, so caption boxes of the original stay as a conservative guide."""
    import copy
    scene = copy.deepcopy(c.vfx_side.get("scene") or {})
    tl = getattr(c, "tl", None) or {}
    if scene.get("out_total") is None and tl.get("frames"):
        scene["out_total"] = round(tl["frames"] / FPS, 3)              # impact / stamp length need the end of the clip (KUALITAS WP9)
    hp = getattr(c, "hook_png", None)
    if hp:                                                                   # the user retyped the title: the word slam must slam THAT picture, not the old one
        scene["title_png"] = str(hp)
    blocks = c.layer["user_blocks"]
    if not blocks:
        return scene
    scene["cut_times"] = sorted({round(float(x), 3) for x in list(scene.get("cut_times") or []) + [v for b in blocks for v in (b["s"], b["e"])] if 0.0 < float(x) < float(scene.get("out_total") or 1e9)})
    cuts = [(b["s"], b["e"]) for b in blocks]
    geo = []
    for g in scene.get("piece_geo") or []:
        for a, b in _subtract(float(g.get("t0", 0.0)), float(g.get("t1", 1e9)), cuts):
            geo.append({**g, "t0": a, "t1": b})
    new = []
    for b in blocks:
        f = face_box_out(c, b["target"], b.get("zoom") or 1.0, b["s"], b["e"])
        fb = [f["cx"] - 0.45 * f["h"], f["cy"] - f["h"] / 2, f["cx"] + 0.45 * f["h"], f["cy"] + f["h"] / 2] if f else None
        new.append({"t0": b["s"], "t1": b["e"], "box": None, "fbox": fb})
    scene["piece_geo"] = new + geo
    return scene


def _overlaps_user_block(c: Ctx, t0: float, t1: float) -> bool:
    return any(t0 < b["e"] - 1e-6 and t1 > b["s"] + 1e-6 for b in c.layer["user_blocks"])


def _box_hit(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def _impact_tail_s(c: Ctx, scene: dict, it: dict) -> float:
    """An impact (re)placed by the user so close to the end that its hold + release (1.0 / 0.25 s at intensity 2) would not fit: it is a FINAL impact (zoom kept, stamp not faded
    to the end of the picture).  The value is the freeze the render really has at its end (meta end_hold_frames / 25), at least 0.04 s because the engine only reads "> 0"."""
    import vfx as V
    pr = (V.presets.get("impact_flash") or {}).get("intensity") or {}
    lv = pr.get(str(int(it.get("intensity") or 2))) or pr.get("2") or {}
    need = float(lv.get("hold_s", 1.0)) + 0.25 + 0.04
    total = float(scene.get("out_total") or ((getattr(c, "tl", None) or {}).get("frames") or 0) / FPS or 0.0)
    if not total or total - float(it["t"]) >= need:
        return 0.0
    try:
        hold = int(json.loads(next(iter(sorted(c.rdir.glob("*-meta.json")))).read_text(encoding="utf-8")).get("end_hold_frames") or 0) / FPS
    except Exception:  # noqa: BLE001
        hold = 0.0
    return round(max(hold, 0.04), 3)


def chain_items(c: Ctx, scene: dict) -> tuple[list[dict], list[str]]:
    """Effective items -> the dicts build_chain takes.  An untouched effect keeps the sidecar's own numbers (t, end, params, face), so its filter statements are the render's own.
    Inside a re-framed range the face comes from the new framing; an auto effect that needs a face and has none there is dropped with a warning."""
    import vfx as V
    side = {i["id"]: i for i in (c.vfx_side.get("items") or []) if isinstance(i, dict) and i.get("id")}
    items, warns = [], []
    for e in c.vfx_items:
        s = side.get(e["id"])
        if s is not None and _same_vfx(e, s):
            it = {"id": e["id"], "t": s["t"], "end": s["end"], "preset": s["preset"], "intensity": s["intensity"], "params": dict(s.get("params") or {}), "face": s.get("face"),
                  "beat_id": s.get("beat_id"), "beat_role": s.get("beat_role"), "pinned": bool(e.get("pinned"))}
        else:
            it = {"id": e["id"], "t": e["t"], "end": e["end"], "preset": e["preset"], "intensity": e["intensity"], "params": dict(e.get("params") or {}), "face": None,
                  "beat_id": e.get("beat_id"), "beat_role": e.get("beat_role"), "pinned": bool(e.get("pinned"))}
        if it["preset"] == "impact_flash" and "tail_hold_s" not in it["params"] and not (s is not None and _same_vfx(e, s)):      # only what the user added / moved: the render's own impacts stay as they were
            tail = _impact_tail_s(c, scene, it)
            if tail:
                it["params"]["tail_hold_s"] = tail
        if _overlaps_user_block(c, it["t"], it["end"]):
            from vfx.engine import face_at
            it["face"] = face_at(scene, it["t"])
            pr = V.presets.get(V.presets.canonical(it["preset"])) or {}
            if pr.get("needs_face") and it["face"] is None:
                if it["pinned"]:
                    warns.append(f"VFX {it['preset']} di {it['t']:.2f}s: framing baru tidak menampilkan satu wajah (efek tetap dipasang karena kamu yang menaruhnya)")
                else:
                    warns.append(f"VFX {it['preset']} di {it['t']:.2f}s dibuang: framing diubah dan tidak ada wajah untuk disorot")
                    continue
        items.append(it)
    return items, warns


def vfx_needs_rebuild(c: Ctx, have_args: bool) -> bool:
    """False = leave the render's own block exactly as it is (nothing edited, nothing sensitive to a new framing, and the ffmpeg inputs are known)."""
    if not c.vfx_side and not c.vfx_items:
        return False
    if vfx_diff(c):
        return True
    if c.vfx_side.get("n_inputs") and not have_args:
        return True                              # the PNG inputs of the block cannot be read back from the graph: build the block again (same numbers, same graph)
    if getattr(c, "hook_png", None) and any(e.get("preset") == "word_slam" for e in c.vfx_items):
        return True                              # the slam's picture sequence is made of the title: a retyped title needs a new sequence
    import vfx as V
    for e in c.vfx_items:
        pr = V.presets.get(V.presets.canonical(e["preset"])) or {}
        if _overlaps_user_block(c, e["t"], e["end"]) and (pr.get("needs_face") or pr.get("footprint") or e["preset"] in ("shockwave", "comic_burst", "freeze_desat")):
            return True
    return False


def _split_stmts(text: str) -> list[str]:
    return text.split(GSEP)


def restore_title(graph: str, side: dict) -> str:
    """strip_block leaves the word-slam title lines in place: put the pipeline's own plain title statements (sidecar title.orig) back."""
    t = (side or {}).get("title") or {}
    orig = t.get("orig")
    if not orig or len(orig) != 2:
        return graph
    gl = _split_stmts(graph)
    hi = next((i for i, ln in enumerate(gl) if ln.rstrip().endswith("[hk]") and re.match(r"^\[\d+:v\]", ln)), None)
    oi = next((i for i, ln in enumerate(gl) if "[hk]overlay=" in ln), None)
    if hi is None or oi is None:
        return graph
    lab = str((side or {}).get("label_in") or "vz")
    gl[hi], gl[oi] = orig[0], orig[1].replace("[vx]", f"[{lab}]")
    return GSEP.join(gl)


def _strip_graph_text(graph: str, side: dict) -> str:
    """The graph without the VFX block: statements (split on the pipeline's own ";\n") whose outputs all start with `fx` or are `vx` are removed, readers of [vx] go back to the
    block's input label.  vfx.strip_block does the same but also rewrites every ';' inside a multi-statement line to ";\n"; this keeps the other lines byte for byte."""
    from vfx.engine import _parse
    lab = str(side.get("label_in") or "vz")
    keep = []
    for st in _split_stmts(graph):
        _i, _c, outs = _parse(st)
        if outs and all(o.startswith("fx") or o == "vx" for o in outs):
            continue
        keep.append(st.replace("[vx]", f"[{lab}]"))
    return GSEP.join(keep)


def vfx_strip(c: Ctx, graph: str, args: list[str] | None) -> tuple[str, list[str] | None]:
    """The render's graph (and ffmpeg args when known) without its VFX block: block statements out, its inputs out (vfx.strip_block), [vx] readers back on the block's input, plain
    title back (sidecar title.orig)."""
    import vfx as V
    side = c.vfx_side
    g2 = restore_title(_strip_graph_text(graph, side), side)
    if args is None:
        return g2, None
    return g2, V.strip_block("", list(args), side)[1]                 # the last n_inputs input groups of the arguments


def _insert_block(graph: str, lines: list[str], label_in: str) -> str:
    """Put the VFX lines right after the statement that makes [label_in] and point every reader of [label_in] at [vx] (the block's own input is added afterwards)."""
    gl = _split_stmts(graph)
    prod = [i for i, ln in enumerate(gl) if re.search(r"\[" + re.escape(label_in) + r"\]$", ln.rstrip())]
    if not prod:
        raise EditError(f"graph tanpa pernyataan yang menghasilkan [{label_in}]: blok VFX tidak bisa dipasang")
    rd = re.compile(r"^((?:\[[^\]]+\])+)")

    def repoint(ln: str) -> str:
        m = rd.match(ln)
        return (m.group(1).replace(f"[{label_in}]", "[vx]") + ln[m.end():]) if m else ln
    out = [repoint(ln) for ln in gl]
    out[prod[-1] + 1:prod[-1] + 1] = lines
    return GSEP.join(out)


def vfx_apply(c: Ctx, graph: str, args: list[str]) -> tuple[str, list[str], dict | None]:
    """Build the effective VFX block into `graph` (already stripped) / `args`.  Returns (graph, args, report) with report = {"sidecar": dict, "title": bool, "warnings": [...],
    "dropped": [...], "timeline": vfx_report}; None when the clip has no effects at all (no sidecar and no edits.vfx)."""
    import vfx as V
    import pipeline as P
    side = c.vfx_side or {}
    scene = scene_for_edit(c)
    items, warns = chain_items(c, scene)
    label_in = str(side.get("label_in") or ("vg" if "[vg]" in graph else "vz"))
    work = c.rdir / "work" / "vfx"
    W_, H_ = int(side.get("W") or 1080), int(side.get("H") or 1920)
    dropped: list[dict] = []
    for _ in range(2):                                  # second pass only when an auto effect has to go because of the new framing
        lines, inputs, lab, vrep = V.build_chain(items, scene, W=W_, H=H_, label_in=label_in, work=work)
        bad = []
        for r in vrep.get("items", []):
            fp = r.get("footprint")
            src = next((x for x in items if x.get("id") == r.get("id")), {})
            if not fp or not _overlaps_user_block(c, r["t"], r["end"]):
                continue
            f = r.get("face") or src.get("face")
            hit = bool(f) and _box_hit(fp, [f["cx"] - 0.45 * f["h"], f["cy"] - f["h"] / 2, f["cx"] + 0.45 * f["h"], f["cy"] + f["h"] / 2]) > 0.05 * (0.9 * f["h"] * f["h"])
            if hit:
                bad.append((r, src))
        if not bad:
            break
        keep = []
        drop_ids = set()
        for r, src in bad:
            if src.get("pinned"):
                warns.append(f"VFX {r['preset']} di {r['t']:.2f}s menutupi wajah setelah framing diubah (tetap dipasang: kamu yang menaruhnya)")
            else:
                warns.append(f"VFX {r['preset']} di {r['t']:.2f}s dibuang: menutupi wajah setelah framing diubah")
                drop_ids.add(r["id"])
                dropped.append({"id": r["id"], "preset": r["preset"], "why": "covers_face_after_framing"})
        if not drop_ids:
            break
        items = [x for x in items if x.get("id") not in drop_ids]
    n_in = sum(1 for a in args if a == "-i")
    first = n_in
    flat = []
    for a in inputs:
        flat += list(a)
    lines = [V.substitute_inputs(ln, first) for ln in lines]
    V.assert_no_placeholders(GSEP.join(lines))
    if lines:
        graph = _insert_block(graph, lines, label_in)
    args = list(args) + flat
    title_info = None
    if vrep.get("title"):
        hm = hook_meta(c.rdir)
        lay = hm.get("layout") or {}
        cy = (side.get("title") or {}).get("cy") or ((float(lay["top"]) + float(lay["bottom"])) / 2.0 if lay.get("top") is not None and lay.get("bottom") is not None else 1920 * 0.17)
        new_graph, title_info = P.v7_vfx_title_rewrite(graph, vrep["title"], float(cy))
        if title_info:
            graph = new_graph
            vrep["title"] = {**vrep["title"], **title_info}
        else:
            vrep["title"] = None
            vrep.setdefault("rejected", []).append({"preset": "word_slam", "why": "no_title_in_graph"})
            warns.append("VFX word_slam tidak dipasang: klip ini tidak punya judul di graph")
    if c.edits.get("anim") and (c.edits["anim"].get("title")) and vrep.get("title"):
        warns.append("Word slam menggantikan animasi judul dari tab Animasi (satu judul, satu animasi).")
    # sidecar of THIS render (QA reads it)
    by_id = {x["id"]: x for x in c.vfx_items}
    sel = {"items": [{"id": x["id"], "beat_id": x.get("beat_id"), "beat_role": x.get("beat_role"), "pinned": bool(by_id.get(x["id"], {}).get("pinned")),
                      "zoom_legacy": bool(next((o_.get("zoom_legacy") for o_ in (side.get("items") or []) if o_.get("id") == x["id"]), False))} for x in items],
           "rejected": list(side.get("rejected") or []) + [{"beat_id": None, "preset": d["preset"], "why": d["why"], "stage": "edit"} for d in dropped],
           "pairs": [{"vfx": i["id"], "t": i["pair_sfx"].get("t"), "kind": i["pair_sfx"].get("role")} for i in (side.get("items") or []) if i.get("pair_sfx") and i["id"] in by_id]}
    sc_out = {k: v for k, v in scene.items()}
    data = V.report.build(sel, sc_out, vrep, label_in=label_in, first_input=first, n_inputs=len(inputs), pack=side.get("pack") or {}, W=W_, H=H_, fps=FPS,
                         legacy_dropped=side.get("legacy_zoom_dropped"))
    tl_rep = {"sidecar": f"{c.slug}-vfx.json", "pack": (side.get("pack") or {}).get("pack"), "label_in": label_in, "label_out": vrep.get("label_out", label_in), "first_input": first,
              "n_inputs": len(inputs), "n_items": len(data["items"]), "rejected": len(data["rejected"]), "pairs": sel["pairs"], "title": bool(vrep.get("title")), "edited": bool(vfx_diff(c)),
              "dropped": dropped}
    if not side and not data["items"]:
        return graph, args, None
    warns = list(dict.fromkeys(warns))
    return graph, args, {"sidecar": data, "title": bool(vrep.get("title")), "warnings": warns, "dropped": dropped, "timeline": tl_rep}


def write_vfx_outputs(c: Ctx, out_dir: Path, rep: dict | None, args: list[str]) -> None:
    """<slug>-vfx.json and <slug>-timeline.json (vfx_report + the final ffmpeg inputs) of the new version; the beats of the render are copied as they are."""
    if rep is None:
        return
    out_dir = Path(out_dir)
    (out_dir / f"{c.slug}-vfx.json").write_text(json.dumps(rep["sidecar"], ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    try:
        tl = {k: v for k, v in c.tl.items() if k not in ("args", "frames", "out0", "src_w", "src_h", "src_fps", "verified_diff", "start_guess")}
        tl.update(args=list(args), vfx_report=rep["timeline"])
        (out_dir / f"{c.slug}-timeline.json").write_text(json.dumps(tl, default=str), encoding="utf-8")
        bj = next(iter(sorted(c.rdir.glob("*-beats.json"))), None)
        if bj is not None:
            shutil.copyfile(bj, out_dir / f"{c.slug}-beats.json")
    except OSError:
        pass


ALIGN_FN = None          # tests inject a fake aligner here; None = caption_asr.align_user_text (GPU aligner, lazy import)


def _align_fn():
    if ALIGN_FN is not None:
        return ALIGN_FN
    import caption_asr
    return caption_asr.align_user_text


def apply_user_alignment(c: Ctx, log=print) -> list[dict]:
    """KUALITAS WP9: a card whose text the user typed (`retime == "audio"`: different word count / new card / moved span, no s/e given) is aligned to the
    SOUND with caption_asr.align_user_text instead of being spread by character length.  Words that get a time are `ts_src: "user_aligned"`; a word the aligner cannot place stays on
    the spread time and is marked `user_unaligned` (a warning, never silently even).  Needs one continuous source stretch per card (a jump cut inside a card = spread + warning).
    Mutates c.layer["captions"]["cards"] in place; returns the report rows [{id, status, n, unaligned}]."""
    import edit_prepare as EP
    rep: list[dict] = []
    pieces = [tuple(p) for p in c.tl["pieces"]]
    start = float(c.tl["start"])
    for cd in c.layer["captions"]["cards"]:
        if cd.get("retime") != "audio":
            continue
        row = {"id": cd["id"], "status": "even", "n": len(cd["words"]), "unaligned": []}
        rep.append(row)
        spans = EP.clip_to_src(cd["s"], cd["e"], pieces, start)
        if len(spans) != 1:
            c.layer["warnings"].append(f"Caption {cd['id']}: teksnya melewati potongan jump-cut, waktunya dibagi rata (tidak disejajarkan dengan suara).")
            for w in cd["words"]:
                w["ts_src"] = "user_unaligned"
            row["status"], row["unaligned"] = "jump_cut", [w["w"] for w in cd["words"]]
            continue
        a, b = spans[0]
        try:
            got = _align_fn()(c.src, a, b, " ".join(str(w["w"]) for w in cd["words"]))
        except Exception as exc:  # noqa: BLE001 - the aligner is optional: the spread timing stays and the card says so
            log(f"caption align {cd['id']}: {type(exc).__name__}: {str(exc)[:120]}")
            got = None
        if not got or len(got) != len(cd["words"]):
            c.layer["warnings"].append(f"Caption {cd['id']}: penyejajaran dengan suara gagal, waktu kata dibagi rata.")
            for w in cd["words"]:
                w["ts_src"] = "user_unaligned"
            row["status"], row["unaligned"] = "failed", [w["w"] for w in cd["words"]]
            continue
        out_w = []
        for w, g in zip(cd["words"], got):
            if g.get("s") is None or g.get("e") is None:
                out_w.append({**w, "ts_src": "user_unaligned"})
                row["unaligned"].append(w["w"])
                continue
            s_o = round(cd["s"] + (float(g["s"]) - a), 3)
            e_o = round(cd["s"] + (float(g["e"]) - a), 3)
            s_o = min(max(s_o, cd["s"]), cd["e"] - 0.04)
            e_o = max(min(e_o, cd["e"]), s_o + 0.04)
            out_w.append({**w, "s": s_o, "e": e_o, "ts_src": "user_aligned"})
        prev = cd["s"]
        for w in out_w:                      # strictly increasing, never overlapping
            if w["s"] < prev:
                w["s"] = round(prev, 3)
            if w["e"] < w["s"] + 0.04:
                w["e"] = round(w["s"] + 0.04, 3)
            prev = w["e"]
        cd["words"] = out_w
        row["status"] = "aligned" if not row["unaligned"] else "partial"
        if row["unaligned"]:
            c.layer["warnings"].append(f"Caption {cd['id']}: kata {', '.join(row['unaligned'])} tidak bisa disejajarkan dengan suara, waktunya diperkirakan.")
    c.caption_align = rep
    return rep


def write_caption_outputs(c: Ctx, out_dir: Path) -> None:
    """<slug>-captions.json of the new version: the render's own sidecar (when it has one) with the cards the user changed written over it (words, ts_src, fix), so QA
    (captions.timing_source) and the review sheet read what is really on screen.  Nothing to write when no card was touched and the render had no sidecar."""
    try:
        base = {}
        src = c.rdir / f"{c.slug}-captions.json"
        if src.is_file():
            base = json.loads(src.read_text(encoding="utf-8"))
        cards = [cd for cd in c.layer["captions"]["cards"] if cd.get("changed") and cd.get("locked")]
        if not base and not cards:
            return
        base.setdefault("version", 1)
        base["slug"] = c.slug
        words = list(base.get("words") or [])
        for cd in cards:
            words = [w for w in words if not (cd["s"] - 0.05 <= float(w.get("s", -9)) <= cd["e"] + 0.05)]
            for w in cd["words"]:
                words.append({"t": w["w"], "s": round(float(w["s"]), 3), "e": round(float(w["e"]), 3), "ts_src": w.get("ts_src") or "user_timed", "ragu": [], "p": None,
                              "said": (w.get("fix") or {}).get("from") or w["w"], "alt": [], "user": True, **({"fix": w["fix"]} if w.get("fix") else {})})
        words.sort(key=lambda x: float(x.get("s", 0)))
        base["words"] = words
        ts = {}
        for w in words:
            ts[str(w.get("ts_src"))] = ts.get(str(w.get("ts_src")), 0) + 1
        meta = dict(base.get("meta") or {})
        meta.update(ts_src_counts=ts, edited_cards=[cd["id"] for cd in cards], user_align=getattr(c, "caption_align", []))
        base["meta"] = meta
        (Path(out_dir) / f"{c.slug}-captions.json").write_text(json.dumps(base, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    except (OSError, ValueError):
        pass


def build_layer(c: Ctx) -> dict:
    """The merged edit layer (pure data): framing blocks, captions, locked ranges, warnings, changed windows."""
    e = c.edits
    blocks = merge_framing(c.data["framing_auto"], e["framing"], c.total_frames)
    caps = merge_captions(c.data["captions_auto"], e["captions"], c.turns, e["speaker_fixes"])
    locked = locked_ranges(e["framing"], caps, e["speaker_fixes"])
    user_blocks = [b for b in blocks if b["origin"] == "user"]
    vchg = _VE().changed_windows(c.vfx_auto, e.get("vfx")) if (e.get("vfx") and getattr(c, "vfx_ok", False)) else []     # moved / added / deleted / re-set effects
    for ch in vfx_diff(c) if vchg else []:               # a kinetic keyword lives in the caption card: that card is drawn again (same layout, new pop)
        if ch["preset"] == "kinetic_keyword":
            for cd in caps["cards"]:
                if cd["s"] - 0.02 <= ch["t"] <= cd["e"] + 0.02:
                    cd["changed"] = True
    for cd in caps["cards"]:        # captions under a re-framed range are laid out again (new faces / seam), text and timing untouched, not locked
        if not cd["changed"] and any(cd["s"] < b["e"] - 1e-6 and cd["e"] + 0.35 > b["s"] + 1e-6 for b in user_blocks):   # +0.35: a card stays on screen after its last word
            cd["changed"], cd["relayout"] = True, True
    changes = [(b["s"], b["e"]) for b in user_blocks] + [(x["s"], x["e"]) for x in caps["cards"] if x["changed"]] + list(caps["removed"])
    changes += [(max(0.0, a - 0.3), b + 0.3) for a, b in vchg]
    if e.get("hook"):
        changes.append((0.0, float(e["hook"].get("seconds") or c.tl.get("out_total") or 4.0)))
    if e.get("teaser") is not None:
        changes.append((0.0, 3.5))
    if e.get("anim"):
        changes.append((0.0, float(c.tl.get("out_total") or 60.0)))
    if e.get("logo"):
        changes.append((float(e["logo"].get("at", 0.0)), float(e["logo"].get("at", 0.0)) + float(e["logo"].get("seconds", 1.2))))
    warns = rhythm_warnings(blocks)
    for b in blocks:       # a pid without track data falls back to wide: say so
        t = b["target"]
        pids = [t["pid"]] if t["type"] == "face" else (t.get("pids") or [])
        for pid in pids:
            if not c.tracks.has(pid) and b["origin"] == "user":
                warns.append(f"{pid} tidak punya data wajah di {b['s']:.2f}-{b['e']:.2f}s: pakai wide")
    return {"blocks": blocks, "user_blocks": user_blocks, "captions": caps, "locked": locked, "changes": changes, "warnings": warns,
            "edited": bool(user_blocks or caps["removed"] or any(x["changed"] for x in caps["cards"]) or e.get("hook") or e.get("teaser") is not None or e.get("anim") or e.get("logo") or vchg)}


# =====================================================================================================================
# captions -> ASS patch
# =====================================================================================================================
def _ass_parts(text: str) -> tuple[str, list[tuple[float, str]]]:
    head, ev = [], []
    in_ev = False
    for ln in text.splitlines():
        if ln.startswith("Dialogue:"):
            m = re.match(r"Dialogue:\s*\d+,(\d+):(\d+):(\d+)\.(\d+),", ln)
            t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 100.0 if m else 0.0
            ev.append((t, ln))
            in_ev = True
        elif not in_ev:
            head.append(ln)
    return "\n".join(head) + "\n", ev


def _is_vtuber(c: Ctx) -> bool:
    tpl = c.options.get("tpl")
    return bool(isinstance(tpl, dict) and tpl.get("layout", {}).get("engine") == "vtuber")


def _card_geo(c: Ctx, geom: Geom, cards: list[dict]) -> list[dict]:
    """Per-block geometry for v4_layout_cards (face box rows, closeup flag); duo -> fixed middle."""
    geo = []
    for b in c.layer["blocks"]:
        g = {"t0": b["s"], "t1": b["e"], "box": None, "closeup": False}
        t = b["target"]
        if t["type"] == "face" and c.tracks.has(t["pid"]) and c.tracks.visual.get(t["pid"]) != "tile":
            import pipeline as P
            bx = c.tracks.box_at(t["pid"], (b["s"] + b["e"]) / 2)
            face = box_to_face(bx)
            cw, ch, x0, y0 = P.v2_crop_window(face, c.info, geom.ratio)
            s_ = 1920.0 / ch
            g["box"] = ((face["cy"] - 0.62 * face["fh"] - y0) * s_, (face["cy"] + 0.66 * face["fh"] - y0) * s_)
            g["closeup"] = face["fh"] / ch > 0.33
        geo.append(g)
    return geo


def build_ass(c: Ctx, geom: Geom, dest: Path, base_ass: Path | None) -> dict:
    """Patch base_ass: drop events of changed/removed captions, add regenerated ones.  No change -> byte copy of base_ass."""
    caps = c.layer["captions"]
    changed = [x for x in caps["cards"] if x["changed"]]
    if base_ass is None or not base_ass.is_file():
        raise EditError("ASS asli tidak ada")
    base_text = base_ass.read_text(encoding="utf-8")
    anim_cap = (c.edits.get("anim") or {}).get("caption")
    if anim_cap and not _is_vtuber(c):          # a caption animation preset changes EVERY card: all of them are drawn again, the original events are not kept
        head, _events = _ass_parts(base_text)
        tmp = dest.with_suffix(".new.ass")
        _podcast_ass(c, geom, [x for x in caps["cards"] if x.get("words")], tmp)
        _h, nev = _ass_parts(tmp.read_text(encoding="utf-8"))
        tmp.unlink(missing_ok=True)
        dest.write_text(head + "\n".join(ln for _t, ln in sorted(nev, key=lambda x: x[0])) + "\n", encoding="utf-8")
        return {"changed": len(caps["cards"]), "removed": len(caps["removed"]), "kept": 0, "added": len(nev), "anim": True}
    if not changed and not caps["removed"]:
        dest.write_text(base_text, encoding="utf-8")
        return {"changed": 0, "removed": 0}
    head, events = _ass_parts(base_text)
    keep = [(t, ln) for t, ln in events if not _event_dropped(ln, caps)]
    new_events: list[tuple[float, str]] = []
    if changed:
        tmp = dest.with_suffix(".new.ass")
        if _is_vtuber(c):
            _vtuber_ass(c, changed, tmp)
        else:
            _podcast_ass(c, geom, changed, tmp)
        _h, nev = _ass_parts(tmp.read_text(encoding="utf-8"))
        new_events = nev
        tmp.unlink(missing_ok=True)
    allev = sorted(keep + new_events, key=lambda x: x[0])
    dest.write_text(head + "\n".join(ln for _t, ln in allev) + "\n", encoding="utf-8")
    return {"changed": len(changed), "removed": len(caps["removed"]), "kept": len(keep), "added": len(new_events)}


def _event_dropped(line: str, caps: dict) -> bool:
    """An ASS event belongs to the auto caption it overlaps most (spans widened by the comic lead 0.1 s / the 0.18 s hold); it goes away when that
    caption was changed or deleted.  Events of unchanged captions are kept byte for byte."""
    try:
        e0, e1 = _event_times(line)
    except Exception:  # noqa: BLE001
        return False
    best, best_o, best_gone = None, 0.0, False
    spans = [(x["auto_span"], x["changed"]) for x in caps["cards"] if x["auto_span"]] + [(r, True) for r in caps["removed"]]
    for (a, b), gone in spans:
        o = min(e1, b + 0.2) - max(e0, a - 0.1)
        if o > best_o:
            best, best_o, best_gone = (a, b), o, gone
    # A very short first event (< 0.12 s, the comic lead) overlaps the previous card's widened span as much as its own card, and the tie went to the
    # earlier card: the old event survived next to the redrawn one (Gofar: 'GUE AJAKNYA KAGUM' flashed over 'GUE AJA NGGAK KAGUM').  The card that
    # CONTAINS the event start owns it.
    own = [(ab, gone) for ab, gone in spans if ab[0] - 0.03 <= e0 < ab[1] - 1e-6]
    if own:
        best, best_gone = min(own, key=lambda x: abs(e0 - x[0][0]))      # a first event starts at its card's start (+- one frame)
    return bool(best and best_gone)


def _ass_clock(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    sc, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{sc:02d}.{c:02d}"


def _block_at(c: Ctx, t: float):
    for b in c.layer["blocks"]:
        if b["s"] - 1e-6 <= t < b["e"] - 1e-6:
            return b
    return None


def _seam_class(b: dict | None) -> bool:
    return bool(b and b["target"]["type"] in ("duo", "grid"))


_BS = chr(92)
_POP_RESET = [(re.compile(_BS * 2 + r"fscx\d+" + _BS * 2 + r"fscy\d+" + _BS * 2 + r"t\(0,\d+," + _BS * 2 + "fscx100" + _BS * 2 + r"fscy100\)"), _BS + "fscx100" + _BS + "fscy100"),
              (re.compile(_BS * 2 + r"alpha&H[0-9A-Fa-f]{2}&" + _BS * 2 + r"t\(0,\d+," + _BS * 2 + r"alpha&H00&\)"), _BS + "alpha&H00&")]


def _no_pop(line: str) -> str:
    """The second half of an event cut at a layout edge continues the card: no pop-in again."""
    for rx, rep in _POP_RESET:
        line = rx.sub(lambda m, rep=rep: rep, line)
    return line


def _with_times(line: str, a: float, b: float) -> str:
    m = re.match(r"(Dialogue:\s*\d+,)[^,]+,[^,]+(,.*)", line)
    return m[1] + _ass_clock(a) + "," + _ass_clock(b) + m[2]


def _event_times(line: str) -> tuple[float, float]:
    m = re.match(r"Dialogue:\s*\d+,(\d+):(\d+):(\d+)\.(\d+),(\d+):(\d+):(\d+)\.(\d+),", line)
    return (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 100.0, int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8]) / 100.0)


def merge_variants(c: Ctx, ev_face: list[tuple[float, str]], ev_seam: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Same events twice (caption at its normal place / on the seam).  Every event is cut where the layout switches between 'seam' (duo, grid)
    and 'normal' and each piece takes the variant of its layout, so a card that crosses a layout edge is never over a face on either side."""
    edges = []
    bl = c.layer["blocks"]
    for b0, b1 in zip(bl, bl[1:]):
        if _seam_class(b0) != _seam_class(b1) and abs(b0["e"] - b1["s"]) < 1e-6:
            edges.append(b1["s"])
    out = []
    for (t, la), (_t2, lb) in zip(ev_face, ev_seam):
        s0, e0 = _event_times(la)
        cuts = [e for e in edges if s0 + 0.02 < e < e0 - 0.02]
        pts = [s0] + cuts + [e0]
        for k, (p0, p1) in enumerate(zip(pts, pts[1:])):
            src = lb if _seam_class(_block_at(c, (p0 + p1) / 2)) else la
            piece = _with_times(src, p0, p1)
            out.append((p0, _no_pop(piece) if k else piece))
    return sorted(out, key=lambda x: x[0])


def _podcast_ass(c: Ctx, geom: Geom, cards_in: list[dict], dest: Path) -> None:
    import pipeline as P
    cards = []
    for x in cards_in:
        ws = []
        for w in x["words"]:
            shown = P._v2_clean_token(w["w"], False)
            if not shown:
                continue
            ws.append({"text": w["w"], "shown": shown, "raw": w["w"], "start": w["s"], "end": w["e"], "start_out": w["s"], "end_out": max(w["e"], w["s"] + 0.06),
                       "sentence_end": bool(re.search(r"[.?!]$", w["w"])), "kw": bool(w.get("kw"))})
        if not ws:
            continue
        kws = {i for i, w in enumerate(ws) if w["kw"]}
        cards.append({"words": ws, "keyword": min(kws) if kws else None, "keywords": kws, "start": ws[0]["start"], "end": ws[-1]["end"], "speaker": x.get("pid"), "_src": x})
    opts = dict(c.options)
    if (c.edits.get("anim") or {}).get("caption"):
        opts["caption_anim"] = c.edits["anim"]["caption"]                 # word / card in / card out presets (anim_presets.CAPTION_*)
    kin = [x for x in getattr(c, "vfx_items", []) if x.get("preset") == "kinetic_keyword"]
    if kin:                                                               # kinetic keywords: ASS tags of the effective items (also the untouched ones of a card drawn again)
        import vfx as _V
        _V.mark_cards(cards, kin)
    geo = _card_geo(c, geom, cards)
    P.v4_layout_cards(cards, geo, opts)
    P.v2_write_ass(cards, dest, opts)             # variant 1: normal placement
    for cd in cards:                              # variant 2: on the seam of duo / grid (just above the divider for 2-up)
        hc = cd["size"] * 1.12 * len(cd["lines"]) + 20
        blk = next((b for b in c.layer["blocks"] if _seam_class(b) and b["s"] < cd["words"][-1]["end_out"] and b["e"] > cd["words"][0]["start_out"]), None)
        if blk is not None and blk["target"]["type"] == "grid":
            n_rows = int(math.ceil(len(blk["target"]["pids"]) / 2))
            cd["y"] = int(1920 // n_rows) if n_rows > 1 else 960
        else:
            cd["y"] = int(958 - hc / 2 - 6)
    seam = dest.with_suffix(".seam.ass")
    P.v2_write_ass(cards, seam, opts)
    _h1, ev1 = _ass_parts(dest.read_text(encoding="utf-8"))
    _h2, ev2 = _ass_parts(seam.read_text(encoding="utf-8"))
    seam.unlink(missing_ok=True)
    if any(_seam_class(b) for b in c.layer["blocks"]) and len(ev1) == len(ev2):
        merged = merge_variants(c, ev1, ev2)
        dest.write_text(_h1 + GSEP[1:].join(ln for _t, ln in merged) + GSEP[1:], encoding="utf-8")


def _vtuber_ass(c: Ctx, cards_in: list[dict], dest: Path) -> None:
    import template_render as TR
    vt = TR.vtuber_module()
    if vt is None or not hasattr(vt, "render_comic_captions"):
        raise EditError("vtuber_layout.py tidak punya render_comic_captions")
    tpl = c.options["tpl"]
    names, cues = {}, []
    ids = [str(p["pid"]) for p in c.people]
    for x in cards_in:
        pid = str(x.get("pid") if x.get("pid") is not None else "p?")
        names[pid] = person_color(c.people, pid, ids.index(pid) if pid in ids else 0)     # outline colour = the speaker's colour
        cues.append({"start": float(x["s"]), "end": float(x["e"]) + 0.18, "text": " ".join(w["w"] for w in x["words"]), "speaker": pid})
    fam = tpl["captions"]["font"]["family"]
    style = {"font": fam if fam in getattr(vt, "FONT_FILES", {}) else "Bangers", "max_words": max(4, int(tpl["captions"]["words_per_card"]) + 1)}
    lays = []
    for b in c.layer["blocks"]:
        if b["target"]["type"] in ("duo", "grid"):
            lays.append({"start": b["s"], "end": b["e"], "mode": "stacked", "panels": [], "caption": {"zone": (0.43, 0.45), "avoid": [], "pin": True}, "notes": []})
    dest.write_text(vt.render_comic_captions(cues, names, style, layouts=lays or None), encoding="utf-8")


# =====================================================================================================================
# graph assembly (final)
# =====================================================================================================================
def reconstruct_inputs(c: Ctx, graph: str) -> tuple[list[str], float]:
    """ffmpeg input args of the base render (everything before -filter_complex_script) and its output duration."""
    rdir, slug, tl = c.rdir, c.slug, c.tl
    out_total = tl["frames"] / FPS
    if tl.get("args"):
        args = list(tl["args"])
        return args, out_total
    work = rdir / "work"
    need_t = max(b for _a, b in tl["pieces"]) / FPS + 0.7
    clean_ = work / "src_clean.mp4"                  # P5 v4 (F): the render's timecode-free copy of the picture (starts at the clip start); the graph has no delogo for it
    pic_ss, pic_src = (0.0, clean_) if clean_.is_file() else (float(tl["start"]), c.src)
    args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-filter_threads", "4", "-filter_complex_threads", "4",
            "-ss", f"{pic_ss:.3f}", "-t", f"{need_t:.3f}", "-i", str(pic_src), "-i", str(rdir / f"{slug}-dialogue-processed.wav")]
    n_in = 2
    if "[2:a]asetpts" in graph:
        sfx = next((p for p in (rdir / f"{slug}-sfx-meme.wav", rdir / f"{slug}-sfx.wav") if p.is_file()), None)
        if sfx is None:
            raise EditError("graph memakai SFX tapi file sfx tidak ada")
        args += ["-i", str(sfx)]
        n_in = 3
    nums = sorted({int(m) for m in re.findall(r"\[(\d+):v\]", graph) if int(m) >= n_in})
    for n in nums:
        ln = next(x for x in graph.split(";\n") if x.startswith(f"[{n}:v]"))
        if "[brand]" in ln:
            f = next(iter(sorted(work.glob("*brand-overlay.png"))), None)
            args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{out_total:.3f}", "-i", str(f)]
        elif "[hk]" in ln:
            f = getattr(c, "hook_png", None) or (work / "hook-v2.png")
            f = f if Path(f).is_file() else work / "opening-hook-overlay.png"
            args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{out_total:.3f}", "-i", str(f)]
        elif re.search(r"\[tl\d+\]", ln):
            li = int(re.search(r"\[tl(\d+)\]", ln).group(1))
            nxt = next((x for x in graph.split(GSEP) if f"[tl{li}]" in x and not x.startswith(f"[{n}:v]")), "")
            name = "tpl-ticker.png" if "x='-w*" in nxt else ("tpl-end.png" if "d=0.25" in ln else "tpl-footer.png")
            args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{out_total:.3f}", "-i", str(work / name)]
        elif re.search(r"\[sk\d+\]", ln):
            i = int(re.search(r"\[sk(\d+)\]", ln).group(1))
            args += ["-framerate", str(FPS), "-start_number", "0", "-i", str(work / f"stk{i}_%03d.png")]
        elif re.match(r"^\[\d+:v\]fps=\d+,split=", ln):          # the opening teaser's own copy of the source: its pieces are cut from here
            args += ["-ss", f"{pic_ss:.3f}", "-t", f"{need_t:.3f}", "-i", str(pic_src)]
        elif "[oseq]" in ln or "[ohold]" in ln or "[swp]" in ln:      # the teaser's headline pop-in frames / held headline / branded swipe
            tz = teaser_assets(rdir)
            if tz is None:
                raise EditError("gambar teaser render ini hilang (work/teaser), jadi Edit video tidak bisa menyusun ulang inputnya")
            if "[oseq]" in ln:
                args += ["-framerate", str(FPS), "-start_number", "0", "-i", tz["pattern"]]
            elif "[ohold]" in ln:
                args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{tz['offset'] + 0.5:.3f}", "-i", tz["hold"]]
            else:
                args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{out_total:.3f}", "-i", tz["swipe_png"]]
        else:
            raise EditError(f"input [{n}:v] tidak dikenali di graph")
    return args, out_total


def is_base_join(ln: str) -> bool:
    """The line that joins every video piece of the original graph ([p0][p1]...concat=n=K:v=1:a=0[vz]); K counts the main pieces AND the teaser's own pieces."""
    return ln.startswith("[p0]") and re.search(r"concat=n=\d+:v=1:a=0\[vz\]$", ln) is not None


def _edit_graph(c: Ctx, geom: Geom, graph: str, progress=None) -> tuple[str, list[dict], list[dict]]:
    """Base graph + overlays of the user blocks.  Returns (graph text, boundaries, duo face info)."""
    lines = graph.split(";\n")
    blocks = c.layer["user_blocks"]
    first = lines[0]
    m = re.match(r"^\[0:v\]fps=(\d+),split=(\d+)(.*)$", first)
    if not m:
        raise EditError("graph dasar tidak dikenali (split)")
    n0 = int(m.group(2))
    extra_labels: list[str] = []
    new: list[str] = []
    overlays: list[str] = []
    cur = "vzbase"
    duo_info = []
    for bi, b in enumerate(blocks):
        parts = split_by_pieces(b["f0"], b["f1"], c.tl)
        outs = []
        for pj, (sa, sb, oa) in enumerate(parts):
            tag = f"eb{bi}p{pj}"
            lab = f"{tag}s"
            extra_labels.append(lab)
            new.append(f"[{lab}]trim=start_frame={sa}:end_frame={sb},setpts=PTS-STARTPTS[{tag}t]")
            t0, t1 = oa / FPS, (oa + (sb - sa)) / FPS
            ls, outl, meta = geom.build(f"{tag}t", b["target"], b["zoom"], t0, t1, f"{tag}o", scale_out=False)
            new += ls
            outs.append(f"[{outl}]")
            if meta.get("faces_out"):
                duo_info.append({"t0": t0, "t1": t1, "faces": meta["faces_out"]})
        if len(outs) > 1:
            new.append("".join(outs) + f"concat=n={len(outs)}:v=1:a=0[eb{bi}c]")
            lab_b = f"eb{bi}c"
        else:
            lab_b = outs[0].strip("[]")
        nxt = f"vzov{bi}"
        # The block stream must exist from t = 0: with a stream that starts at f0, ffmpeg's overlay keeps every frame of the main video until the block's first frame
        # shows up (thousands of 1080p frames per late block, per stage: out of memory with a few blocks).  A black lead-in of f0 frames (never visible: the overlay is
        # enabled only inside the block) makes the overlay run frame by frame.
        if b["f0"] > 0:
            new.append(f"[{lab_b}]setpts=PTS-STARTPTS,format=yuv420p,setsar=1[eb{bi}x]")
            new.append(f"color=c=black:s=1080x1920:r={FPS}:d={b['f0'] / FPS:.4f},format=yuv420p,setsar=1[eb{bi}k]")
            new.append(f"[eb{bi}k][eb{bi}x]concat=n=2:v=1:a=0[eb{bi}f]")
        else:
            new.append(f"[{lab_b}]setpts=PTS-STARTPTS[eb{bi}f]")
        new.append(f"[{cur}][eb{bi}f]overlay=0:0:format=yuv420:eof_action=pass:enable='between(n,{b['f0']},{b['f1'] - 1})'[{nxt}]")
        cur = nxt
    lines[0] = f"[0:v]fps={m.group(1)},split={n0 + len(extra_labels)}{m.group(3)}" + "".join(f"[{x}]" for x in extra_labels)
    done = False
    for i, ln in enumerate(lines):
        # the join of all pieces: the main pieces (the split of [0:v], n0 of them) PLUS the pieces of the opening teaser, which can be more than one when the framing
        # changes inside its 3 seconds: so the count is read from the line itself, not assumed to be n0
        if is_base_join(ln):
            lines[i] = ln[:-len("[vz]")] + "[vzbase]"
            done = True
    if not done:
        raise EditError("graph dasar tanpa concat video yang dikenali")
    new.append(f"[{cur}]null[vz]")
    return ";\n".join(lines + new), duo_info


def boundaries_of(c: Ctx) -> list[float]:
    """Seconds where the picture layout changes because of a user block (start and end of each, merged)."""
    bs = []
    for b in c.layer["user_blocks"]:
        for t in (b["s"], b["e"]):
            if 0.05 < t < c.tl["out_total"] - 0.05:
                bs.append(round(t, 3))
    return sorted(set(bs))


def layout_info(c: Ctx, duo_info: list[dict]) -> dict:
    return {"blocks": [{"s": b["s"], "e": b["e"], "type": b["target"]["type"], "origin": b["origin"]} for b in c.layer["blocks"]],
            "boundaries": boundaries_of(c), "duo_faces": duo_info, "locked": [list(r) for r in c.layer["locked"]],
            "warnings": c.layer["warnings"], "duration": c.tl["out_total"]}


# =====================================================================================================================
# QA
# =====================================================================================================================
def add_layout_gates(g, layout: dict, video: Path, ass: Path | None, dur: float, out_dir: Path) -> None:
    """Called by clip_qa.analyze(layout=...): blink_check at every layout boundary + caption-vs-face in duo.  `g` = clip_qa.Gates."""
    out_dir = Path(out_dir)
    bnd = [float(t) for t in layout.get("boundaries") or []]
    if bnd:
        try:
            import blink_check
            res = blink_check.run_check(video, ass, outdir=out_dir, tag="layout", quiet=True)
            near = [f for f in res["findings"] if f["severity"] == "high" and any(abs(f["t"] - t) <= 0.16 for t in bnd)]
            g.add("layout.blink_boundary", "No blink at layout boundaries (close-up / 2-up / grid)", True, not near,
                  f"{len(near)} high finding(s) within 4 frames of {len(bnd)} boundaries", "0",
                  detail="; ".join(f"{f['t']:.2f}s {f['type']}" for f in near[:6]))
        except Exception as exc:  # noqa: BLE001
            g.add("layout.blink_boundary", "No blink at layout boundaries", True, True, f"skipped ({type(exc).__name__})", "0", skip=True)
    else:
        g.add("layout.blink_boundary", "No blink at layout boundaries", True, True, "no user layout boundary", "0", skip=True)
    duo = layout.get("duo_faces") or []
    if duo and ass is not None and Path(ass).is_file():
        try:
            import clip_qa
            masks = clip_qa.render_ass_masks(Path(ass), dur, out_dir)
            bad = []
            for seg in duo:
                for t, mk in masks:
                    if not (seg["t0"] <= t < seg["t1"]):
                        continue
                    for fx, fy, fw, fh in seg["faces"]:
                        x0, y0, x1, y1 = int(fx / 2), int(fy / 2), int((fx + fw) / 2), int((fy + fh) / 2)
                        x0, y0 = max(0, x0), max(0, y0)
                        reg = mk[y0:y1, x0:x1]
                        if reg.size and float(reg.mean()) > 0.06:
                            bad.append(round(t, 2))
                            break
            g.add("layout.duo_caption_face", "Captions do not cover faces in 2-up", True, not bad, f"{len(bad)} sampled frames", "0",
                  detail="at " + ", ".join(map(str, bad[:8])))
        except Exception as exc:  # noqa: BLE001
            g.add("layout.duo_caption_face", "Captions do not cover faces in 2-up", True, True, f"skipped ({type(exc).__name__})", "0", skip=True)


def run_clip_qa(video: Path, ass: Path, layout: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lp = out_dir / "layout.json"
    lp.write_text(json.dumps(layout), encoding="utf-8")
    cmd = [sys.executable, str(HERE / "clip_qa.py"), str(video), "--out", str(out_dir), "--no-ai", "--ass", str(ass), "--layout", str(lp)]
    subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    rp = out_dir / "qa_report.json"
    if not rp.is_file():
        return {"hard_pass": False, "error": "clip_qa tidak menghasilkan laporan"}
    rep = json.loads(rp.read_text(encoding="utf-8"))
    return {"hard_pass": rep.get("hard_pass"), "n_fail": rep.get("n_fail"), "n_warn": rep.get("n_warn"),
            "gates": [{k: g.get(k) for k in ("id", "status", "value", "detail")} for g in rep.get("gates", []) if g.get("status") in ("FAIL", "WARN") or g["id"].startswith("layout.")],
            "lufs": (rep.get("audio") or {}).get("lufs"), "duration_s": (rep.get("audio") or {}).get("duration_s"), "report": str(rp)}


# =====================================================================================================================
# render: final
# =====================================================================================================================
def _tick(progress, pct, msg=""):
    try:
        progress(pct, msg)
    except Exception:  # noqa: BLE001
        pass


def render_final_ctx(c: Ctx, out_dir: Path, progress=lambda pct, msg="": None, run_qa: bool = True, log=print) -> dict:
    import pipeline as P
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_path = c.rdir / f"{c.slug}-filter.txt"
    graph = graph_path.read_text(encoding="utf-8")
    tl_args = c.tl.get("args")
    vfx_rebuild = bool(getattr(c, "vfx_ok", False)) and vfx_needs_rebuild(c, bool(tl_args))
    args_stripped = None
    if vfx_rebuild:                                           # the render's effect block goes; the effective one is built again after the user's framing (vfx_apply)
        graph, args_stripped = vfx_strip(c, graph, list(tl_args) if tl_args else None)
    base_graph = graph
    out_label = _final_label(base_graph)
    geom = Geom(c.info, c.tracks, c.options, k=1.0, out_scale=1.0, final_quality=True)
    duo_info: list[dict] = []
    if c.layer["user_blocks"]:
        graph, duo_info = _edit_graph(c, geom, graph)
    base_ass = c.rdir / f"{c.slug}.ass"
    ass = out_dir / f"{c.slug}.ass"
    if any(cd.get("retime") == "audio" for cd in c.layer["captions"]["cards"]):
        _tick(progress, 4, "Caption disejajarkan dengan suara")
        apply_user_alignment(c, log=log)
    ass_info = build_ass(c, geom, ass, base_ass)
    write_caption_outputs(c, out_dir)
    _tick(progress, 8, "Caption disiapkan")
    if args_stripped is not None:
        args, out_total = args_stripped, c.tl["frames"] / FPS
    else:
        args, out_total = reconstruct_inputs(c, base_graph)
    if getattr(c, "hook_png", None):                          # args kept from the original render still point at the old title picture
        args = [str(c.hook_png) if (isinstance(a, str) and a.replace("\\", "/").endswith(("/hook-v2.png", "/opening-hook-overlay.png"))) else a for a in args]
    vfx_rep = None
    if vfx_rebuild:
        graph, args, vfx_rep = vfx_apply(c, graph, args)
    elif getattr(c, "vfx_side", None):                        # nothing to change: the render's own block stays; its sidecar travels with the new version
        vfx_rep = {"sidecar": c.vfx_side, "timeline": c.tl.get("vfx_report") or {}, "title": bool(c.vfx_side.get("title")), "warnings": [], "dropped": []}
    write_vfx_outputs(c, out_dir, vfx_rep, args)
    slam = bool(vfx_rep and vfx_rep.get("title"))
    tz_edit = c.edits.get("teaser")
    if tz_edit is not None:                                   # the opening teaser's own sound on / off
        if not teaser_meta(c.rdir):
            raise EditError("Klip ini tidak punya teaser di awal, jadi suaranya tidak bisa diatur.")
        if "mute" in tz_edit:
            graph = teaser_audio(graph, bool(tz_edit["mute"]))
        if tz_edit.get("blur"):
            graph = swipe_blur_graph(graph)
    if c.edits.get("anim") and not slam:                      # text animation presets (anim_presets.py): the title's in / out; captions are in the ASS (build_ass).  A word slam owns the title.
        graph = title_anim_graph(graph, c.edits["anim"], getattr(c, "hook_secs", None), out_total)
    elif getattr(c, "hook_secs", None):                       # title only for the first N seconds: it fades out (0.25 s) instead of staying for the whole clip
        graph = hook_fade_out(graph, float(c.hook_secs))
    lg = c.edits.get("logo")
    if lg and lg.get("style", "none") != "none":                 # logo intro (anim_presets.LOGO): one more looped picture input, overlaid on the finished picture
        import anim_presets as AP
        n_in = sum(1 for a_ in args if a_ == "-i")
        gl = graph.split(GSEP)
        gl += AP.logo_graph(n_in, out_label, lg, out="vlogo")
        graph = GSEP.join(gl)
        out_label = "vlogo"
        args = list(args) + ["-loop", "1", "-framerate", str(FPS), "-t", f"{out_total:.3f}", "-i", str(logo_asset(c))]
    vt_ass_cmd = None
    if _is_vtuber(c):
        import template_render as TR
        vt = TR.vtuber_module()
        vt_ass_cmd = vt.ass_filter(ass.resolve()) if vt is not None and hasattr(vt, "ass_filter") else None
    ass_flt = vt_ass_cmd or f"ass={ass.name}"
    burn_later = "ass=" not in graph
    if not burn_later:       # old non-auto render: ASS burned inside the graph
        graph = re.sub(r"ass=[^\[;]*", lambda _m: ass_flt, graph, count=1)
    script = out_dir / f"{c.slug}-filter.txt"
    script.write_text(graph, encoding="utf-8")
    master = out_dir / f"{c.slug}-master.mkv"
    opts = c.options
    auto_loud = "loudnorm" not in graph
    nth = str(int(opts.get("ffmpeg_threads", 6)))
    a = list(args) + ["-filter_complex_script", str(script), "-map", f"[{out_label}]", "-map", "[aout]",
                      "-t", f"{out_total:.3f}", "-threads", nth, "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv420p",
                      "-r", str(FPS), "-c:a", "pcm_f32le" if auto_loud else "pcm_s16le", "-ar", "48000", str(master)]
    if "[acatraw]" in graph:        # the base graph splits the dialogue (asplit) into a no-SFX twin: the twin MUST be mapped, or ffmpeg stops with 'asplit has an unconnected output'
        a += ["-map", "[acatraw]", "-t", f"{out_total:.3f}", "-c:a", "pcm_f32le", "-ar", "48000", str(out_dir / f"{c.slug}-nosfx-master.wav")]
    t0 = time.time()
    _tick(progress, 12, "Render master (ffmpeg)")
    P._run(a, cwd=out_dir)
    t_master = time.time() - t0
    _tick(progress, 60, "Encode akhir")
    fade_start = max(0.0, out_total - max(0.02, float(opts.get("end_fade_s", 0.12))))
    end_fade = max(0.02, float(opts.get("end_fade_s", 0.12)))
    limiter = f"alimiter=limit={10 ** ((float(opts['true_peak']) - 0.3) / 20):.3f}:attack=5:release=80:level=0"
    af_args = []
    if auto_loud:
        t_i, t_tp = float(opts["target_lufs"]), float(opts["true_peak"])
        lm = P.v4_measure_loudness(master, t_i, t_tp)
        if lm:
            chain = (f"loudnorm=I={t_i:g}:TP={t_tp:g}:LRA=11:measured_I={lm['input_i']:.2f}:measured_LRA={lm['input_lra']:.2f}:"
                     f"measured_TP={lm['input_tp']:.2f}:measured_thresh={lm['input_thresh']:.2f}:offset={lm['target_offset']:.2f}:linear=true")
        else:
            chain = f"loudnorm=I={t_i:g}:TP={t_tp:g}:LRA=11:linear=true"
        af_args = ["-af", f"{chain},afade=t=out:st={fade_start:.3f}:d={end_fade:.3f},{limiter}"]
    vf = [ass_flt] if burn_later else []
    trim = c.edits.get("trim") or {}
    t_in, t_out = trim.get("in"), trim.get("out")
    final_total = out_total
    if t_in is not None or t_out is not None:
        ti, to = float(t_in or 0.0), float(t_out if t_out is not None else out_total)
        final_total = max(0.1, to - ti)
        vf.append(f"trim=start={ti:.3f}:end={to:.3f},setpts=PTS-STARTPTS")
        extra = f"atrim=start={ti:.3f}:end={to:.3f},asetpts=PTS-STARTPTS,afade=t=out:st={max(0.0, final_total - 0.12):.3f}:d=0.12"
        af_args = ["-af", (af_args[1] + "," + extra) if af_args else extra]
    vf_args = ["-vf", ",".join(vf)] if vf else []
    use_nv = P.v4_nvenc_wanted(opts)
    crf = int(opts.get("nvenc_cq", 23)) if use_nv else int(opts.get("crf", 16))
    video = out_dir / f"{c.slug}-vertical.mp4"
    while True:
        tmp = out_dir / f"{c.slug}-vertical.tmp.mp4"
        if use_nv:
            venc = ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-spatial-aq", "1", "-temporal-aq", "1",
                    "-rc-lookahead", "32", "-b:v", "0", "-maxrate", "9M", "-bufsize", "18M", "-profile:v", "high"]
        else:
            venc = ["-c:v", "libx264", "-preset", str(opts.get("preset", "slow")), "-crf", str(crf), "-profile:v", "high",
                    "-maxrate", str(opts.get("maxrate", "10M")), "-bufsize", str(opts.get("bufsize", "20M")), "-threads", nth]
        try:
            P._run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(master), *vf_args, *af_args, *venc, "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-r", str(FPS), "-c:a", "aac",
                    "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(tmp)], cwd=out_dir)
        except RuntimeError as exc:
            if use_nv:
                log(f"NVENC gagal ({str(exc)[:100]!r}); x264")
                use_nv, crf = False, int(opts.get("crf", 16))
                continue
            raise
        size_mb = tmp.stat().st_size / 1e6
        tmp.replace(video)
        cap_mb = float(opts.get("max_mb") or 0)                                     # 0 = no size cap: one encode at the chosen quality
        if cap_mb <= 0 or size_mb <= cap_mb or crf >= (36 if use_nv else 26):
            break
        crf += 1
    t_enc = time.time() - t0 - t_master
    try:
        master.unlink()
    except OSError:
        pass
    info = layout_info(c, duo_info)
    info["duration"] = final_total
    if vfx_rep is not None:
        info["vfx_sidecar"] = str(out_dir / f"{c.slug}-vfx.json")        # for the QA gates (flash safety / budget) that read the effect windows
    (out_dir / "layout.json").write_text(json.dumps(info), encoding="utf-8")
    qa: dict = {}
    t_qa0 = time.time()
    if run_qa:
        _tick(progress, 75, "QA penuh")
        qa = run_clip_qa(video, ass, info, out_dir / "qa")
    vw = list(vfx_rep.get("warnings") or []) if vfx_rep else []
    if vfx_rep is not None:
        qa["vfx"] = {"items": len(vfx_rep["sidecar"].get("items") or []), "rebuilt": vfx_rebuild, "word_slam": slam, "dropped": vfx_rep.get("dropped") or [], "sidecar": f"{c.slug}-vfx.json"}
    qa.update(warnings=list(c.layer["warnings"]) + vw, locked=[list(r) for r in c.layer["locked"]], encoder="h264_nvenc" if use_nv else "libx264",
              timings={"master_s": round(t_master, 1), "encode_s": round(t_enc, 1), "qa_s": round(time.time() - t_qa0, 1)}, ass=ass_info)
    _tick(progress, 100, "Selesai")
    return {"video": video, "ass": ass, "qa": qa, "layout": info}


def _final_label(graph: str) -> str:
    """Video label pipeline.py maps to the output: the last label produced by a video filter line of the base graph."""
    cand = [ln for ln in graph.split(GSEP) if ":a]" not in ln and "[aout]" not in ln and not ln.startswith(("[a", "[acat"))]
    m = re.search(r"\[([A-Za-z0-9_]+)\]$", cand[-1]) if cand else None
    return m.group(1) if m else "vz"


# =====================================================================================================================
# render: preview (540x960 from proxy.mp4, changed ranges +-1 s)
# =====================================================================================================================
def preview_windows(changes: list[tuple[float, float]], total: float, pad: float = 1.0, fallback_len: float = 4.0) -> list[tuple[int, int]]:
    ws = sorted((max(0.0, a - pad), min(total, b + pad)) for a, b in changes)
    merged: list[list[float]] = []
    for a, b in ws:
        if merged and a <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:
        merged = [[0.0, min(total, fallback_len)]]
    return [(snap_frame(a), snap_frame(b)) for a, b in merged if snap_frame(b) > snap_frame(a)]


def _probe_video(p: Path) -> tuple[int, float] | None:
    """(height, duration s) of a video file, None when ffprobe cannot read it (corrupt / half written)."""
    try:
        out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height:format=duration", "-of", "json", str(p)],
                                      text=True, stderr=subprocess.DEVNULL, timeout=60)
        j = json.loads(out)
        return int(j["streams"][0]["height"]), float((j.get("format") or {}).get("duration") or 0)
    except Exception:  # noqa: BLE001
        return None


def ensure_proxy720(c: Ctx, progress=lambda pct, msg="": None) -> Path:
    """edit/proxy720.mp4: the full source frame at 720p on the clip's timeline, built lazily from the SOURCE video (not upscaled from the 540p proxy) the first time
    a 720p preview is asked (CRF 21, veryfast: edit_prepare.make_proxy).  A leftover that does not probe as 720p / the right length (killed run) is rebuilt."""
    dest = c.edit_dir / "proxy720.mp4"
    want = float(c.tl["out_total"])
    if dest.is_file():
        info = _probe_video(dest)
        if info and info[0] == 720 and abs(info[1] - want) < 1.0:
            return dest
        try:
            dest.unlink()
        except OSError:
            pass
    if not Path(c.tl["source"]).is_file():
        raise EditError("video sumber tidak ada, proxy 720p tidak bisa dibuat. Pakai Preview 540p.")
    _tick(progress, 3, "Membuat proxy 720p dari video sumber (sekali saja)")
    import edit_prepare as EP
    EP.make_proxy({"pieces": [tuple(p) for p in c.tl["pieces"]], "start": c.tl["start"], "source": c.tl["source"], "mp4": c.vertical}, dest, height=720)
    return dest


class _NoBase(Exception):
    """The original render graph has a shape the preview cannot reuse: fall back to the framing_auto based preview."""


def _orig_graph_lines(c: Ctx) -> list[str] | None:
    """Statements of the ORIGINAL render's filter graph when its pieces line up with the timeline (so the preview can reuse the real framing), else None."""
    try:
        text = (c.rdir / f"{c.slug}-filter.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    pcs = [list(x) for x in parse_filter_pieces(text)]
    if not pcs or not pieces_match(pcs, [list(x) for x in (c.tl.get("pieces") or [])]) or len(c.tl.get("out0") or []) != len(pcs):
        return None
    return text.split(GSEP)


def pieces_match(graph_pieces: list[list[int]], tl_pieces: list[list[int]]) -> bool:
    """The pieces of the graph and of the timeline are the same list; the LAST piece may differ by one frame in its end (the timeline counts the final frame, the graph's
    trim ends one frame earlier on some renders), which must not make the preview throw the real framing away."""
    if len(graph_pieces) != len(tl_pieces) or not graph_pieces:
        return False
    if graph_pieces[:-1] != tl_pieces[:-1]:
        return False
    (a0, a1), (b0, b1) = graph_pieces[-1], tl_pieces[-1]
    return a0 == b0 and abs(a1 - b1) <= 1


def orig_piece_chain(lines: list[str], i: int, o0: int, n: int, src_w: int, src_h: int, ow: int, oh: int, uid: str, a: int, b: int, out_label: str) -> list[str] | None:
    """Original render piece `i` (output frames o0..o0+n of the proxy, upscaled back to source size so the original crop numbers apply) -> [out_label] at preview size,
    keeping only clip frames a..b.  The crop / zoom statements are the ORIGINAL ones, so the preview frames the picture exactly like the render being edited."""
    rx = re.compile(r"\[((?:s|bg|fg|w|p)%d(?:_[A-Za-z0-9]+)?)\]" % i)
    pl = [ln for ln in lines if rx.search(ln) and "concat=n=" not in ln and not re.match(r"^\[\d+:v\]fps=\d+,split=", ln)]     # the split statement and the final concat list every [sN] / [pN]: not part of one piece
    if not pl:
        return None
    out = []
    for k, ln in enumerate(pl):
        ln = rx.sub(lambda m: f"[pv{uid}_{m.group(1)}]", ln)
        ln = ln.replace("hqdn3d=1.2:1.0:2.5:2.5,", "")
        ln = re.sub(r",unsharp=[0-9:.]+", "", ln)                      # preview: no denoise / sharpen (speed)
        if k == 0:
            m = re.match(rf"^\[pv{uid}_s{i}\]trim=start_frame=\d+:end_frame=\d+,setpts=PTS-STARTPTS", ln)
            if not m:
                return None
            ln = f"[0:v]trim=start_frame={o0}:end_frame={b},setpts=PTS-STARTPTS,scale={src_w}:{src_h}:flags=bilinear" + ln[m.end():]       # only up to the last frame needed (t stays piece-local)
        out.append(ln)
    raw = f"[pv{uid}_p{i}]"
    if not out[-1].endswith(raw):
        return None
    out.append(f"{raw}trim=start_frame={a - o0}:end_frame={b - o0},setpts=PTS-STARTPTS,scale={ow}:{oh}:flags=bilinear,setsar=1,format=yuv420p[{out_label}]")
    return out


def preview_sequence(c: Ctx, fa: int, fb: int, use_base: bool) -> list[tuple[int, int, str, object]]:
    """Window [fa, fb) as [(sa, sb, 'geom'|'orig', payload)].  With the original graph: only the user's own framing blocks are re-framed (geom), everything else is
    the render's real framing (orig).  Without it (old behaviour): every block incl. the automatic ones, gaps = wide."""
    seq: list[tuple[int, int, str, object]] = []
    cur = fa
    if use_base:
        for b in sorted(c.layer["user_blocks"], key=lambda x: x["f0"]):
            if b["f1"] <= fa or b["f0"] >= fb:
                continue
            if b["f0"] > cur:
                seq.append((cur, b["f0"], "orig", None))
            seq.append((max(cur, b["f0"]), min(fb, b["f1"]), "geom", (b["target"], b["zoom"])))
            cur = min(fb, b["f1"])
        if cur < fb:
            seq.append((cur, fb, "orig", None))
        return seq
    for b in c.layer["blocks"]:
        if b["f1"] <= fa or b["f0"] >= fb:
            continue
        if b["f0"] > cur:
            seq.append((cur, min(b["f0"], fb), "geom", ({"type": "wide"}, 1.0)))
        seq.append((max(cur, b["f0"]), min(fb, b["f1"]), "geom", (b["target"], b["zoom"])))
        cur = min(fb, b["f1"])
    if cur < fb:
        seq.append((cur, fb, "geom", ({"type": "wide"}, 1.0)))
    return seq


def preview_overlays(c: Ctx, base_text_has: dict[str, bool]) -> list[tuple[Path, float | None]]:
    """Pictures the final puts over the video and the preview should show too: the channel badge and the title.  [(png, seconds on screen or None = whole clip)]."""
    work = c.rdir / "work"
    out: list[tuple[Path, float | None]] = []
    if base_text_has.get("brand"):
        b = next(iter(sorted(work.glob("*brand-overlay.png"))), None)
        if b is not None:
            out.append((b, None))
    if base_text_has.get("hk"):
        f = getattr(c, "hook_png", None) or (work / "hook-v2.png")
        f = Path(f) if Path(f).is_file() else work / "opening-hook-overlay.png"
        if f.is_file():
            hm = hook_meta(c.rdir)
            secs = getattr(c, "hook_secs", None) or (None if hm.get("persistent") else (hm.get("seconds") or None))
            out.append((f, float(secs) if secs else None))
            c.preview_hook_png = f
    return out


def preview_window_frames(c: Ctx, window) -> tuple[int, int]:
    """(fa, fb) frames of a "Render potongan ini" window: both ends rounded to the 25 fps grid and clamped to the clip.  EditError when nothing is left."""
    total = int(c.tl["frames"])
    fa, fb = snap_frame(max(0.0, float(window[0]))), snap_frame(float(window[1]))
    fa, fb = max(0, min(fa, total)), max(0, min(fb, total))
    if fb <= fa:
        raise EditError("jendela pratinjau kosong atau di luar klip")
    return fa, fb


def _scale_scene(scene: dict, m: float) -> dict:
    """The sidecar scene (1080x1920 px) at preview size: every box / the title zone / the face scaled by m (the engine reads them as output pixels)."""
    import copy
    sc = copy.deepcopy(scene or {})
    if m == 1.0:
        return sc
    for g in sc.get("captions") or []:
        if g.get("box"):
            g["box"] = [float(v) * m for v in g["box"]]
    for g in sc.get("piece_geo") or []:
        if g.get("fbox"):
            g["fbox"] = [float(v) * m for v in g["fbox"]]
    if sc.get("title_zone"):
        sc["title_zone"] = [float(v) * m for v in sc["title_zone"]]
    if isinstance(sc.get("face"), dict):
        sc["face"] = {k: float(v) * m for k, v in sc["face"].items()}
    return sc


def preview_vfx_items(c: Ctx, scene: dict, m: float) -> list[dict]:
    """chain items (see chain_items) at preview size: the faces they carry are scaled by m."""
    items, _w = chain_items(c, scene)
    for it in items:
        if it.get("face"):
            it["face"] = {k: float(v) * m for k, v in it["face"].items()}
    return items


def render_preview_ctx(c: Ctx, out_dir: Path, progress=lambda pct, msg="": None, height: int = 540, preview_window=None) -> dict:
    import pipeline as P
    import anim_presets as AP
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    height = 720 if int(height or 540) == 720 else 540
    proxy = c.edit_dir / "proxy.mp4"
    if height == 720:
        proxy = ensure_proxy720(c, progress)
    if not proxy.is_file():
        raise EditError("proxy.mp4 belum ada (prepare-edit)")
    ph = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height", "-of", "csv=p=0", str(proxy)], text=True).strip().splitlines()[0])
    k = ph / c.info["height"]
    m = height / 1080.0
    geom = Geom(c.info, c.tracks, c.options, k=k, out_scale=m, final_quality=False)
    ow, oh = int(round(1080 * m / 2) * 2), int(round(1920 * m / 2) * 2)
    if preview_window is not None:                                  # "Render potongan ini": exactly this window (25 fps grid), not the changed ranges
        wins = [preview_window_frames(c, preview_window)]
    else:
        wins = preview_windows(c.layer["changes"], c.tl["out_total"])
    vfx_on = bool(getattr(c, "vfx_ok", False)) and bool(c.vfx_items)
    scene_full = scene_for_edit(c) if vfx_on else None
    vfx_scene = _scale_scene(scene_full, m) if vfx_on else None
    vfx_items = preview_vfx_items(c, scene_full, m) if vfx_on else []
    vfx_work = out_dir / "vfx"
    vfx_rep: dict = {}
    geo_full = Geom(c.info, c.tracks, c.options, k=1.0)
    ass = out_dir / "preview.ass"
    ass_info = build_ass(c, geo_full, ass, c.rdir / f"{c.slug}.ass")
    import template_render as TR
    vt = TR.vtuber_module() if _is_vtuber(c) else None
    ass_flt = vt.ass_filter(ass.resolve()) if vt is not None and hasattr(vt, "ass_filter") else f"ass={ass.name}"
    base_lines = _orig_graph_lines(c)
    gtext = GSEP.join(base_lines) if base_lines else ""
    overlays = preview_overlays(c, {"brand": "[brand]" in gtext, "hk": "[hk]" in gtext}) if base_lines else []
    uid_n = [0]

    def build(use_base: bool):
        parts: list[str] = []
        vlabels, alabels, extra_in = [], [], []
        n_part = 0
        for wi, (fa, fb) in enumerate(wins):
            outs = []
            for si, (sa, sb, kind, payload) in enumerate(preview_sequence(c, fa, fb, use_base)):
                if sb <= sa:
                    continue
                tag = f"pv{wi}x{si}"
                if kind == "geom":
                    tgt, zm = payload
                    parts.append(f"[0:v]trim=start_frame={sa}:end_frame={sb},setpts=PTS-STARTPTS[{tag}t]")
                    ls, lab, _m = geom.build(f"{tag}t", tgt, zm, sa / FPS, sb / FPS, f"{tag}o")
                    parts += ls
                    outs.append(f"[{lab}]")
                    continue
                for (pi, o0, n, a, b) in [(i, o0_, (pb - pa), max(sa, o0_), min(sb, o0_ + (pb - pa))) for i, ((pa, pb), o0_) in enumerate(zip(c.tl["pieces"], c.tl["out0"]))]:
                    if b <= a:
                        continue
                    uid_n[0] += 1
                    lab = f"{tag}q{pi}"
                    ch = orig_piece_chain(base_lines, pi, o0, n, c.info["width"], c.info["height"], ow, oh, f"{uid_n[0]}", a, b, lab)
                    if ch is None:
                        raise _NoBase(f"piece {pi}")
                    parts += ch
                    outs.append(f"[{lab}]")
            if not outs:
                continue
            cur = f"vwr{wi}"
            parts.append("".join(outs) + f"concat=n={len(outs)}:v=1:a=0,setpts=PTS+{fa / FPS:.4f}/TB[{cur}]")
            slam_t = None
            its = [x for x in vfx_items if int(round(float(x["end"]) * FPS)) > fa and int(round(float(x["t"]) * FPS)) < fb] if vfx_on else []
            if its:                                                                      # the effect block of the window: same engine, pts shifted, n0 = first frame of the window
                import vfx as _V
                vl, vin, cur, vr = _V.build_chain(its, vfx_scene, W=ow, H=oh, label_in=cur, uid=f"w{wi}", n0=fa, work=vfx_work)
                first_in = 2 + len(extra_in)                                             # inputs: 0 proxy, 1 audio, then the extras in order
                parts += [_V.substitute_inputs(ln, first_in) for ln in vl]
                extra_in += [("vfxin", list(a_)) for a_ in vin]
                slam_t = vr.get("title")
                vfx_rep[wi] = {"items": len(vr.get("items") or []), "inputs": len(vin)}
            for oi, (png, secs) in enumerate(overlays if use_base else []):
                extra_in.append(png)
                idx = 1 + len(extra_in)                                          # inputs: 0 proxy, 1 audio, then one looped picture per use
                is_hook = png == getattr(c, "preview_hook_png", None)                    # the title picture: it appears AFTER the opening teaser (t_in), like the render
                is_title = is_hook and bool(c.edits.get("anim"))
                t_in = float((teaser_meta(c.rdir) or {}).get("seconds") or 0.0) if (teaser_meta(c.rdir) or {}).get("on") else 0.0
                fade, ty = AP.title_overlay_expr(*(AP.normalise(c.edits["anim"])["title"][k] for k in ("in", "out")), t_in, float(secs) if secs else float(c.tl["out_total"])) if is_title else ("", "0")
                parts.append(f"[{idx}:v]format=rgba" + (("," + fade) if fade else "") + f",scale={ow}:{oh}:flags=bilinear[ovp{wi}_{oi}]")
                nxt = f"vwo{wi}_{oi}"
                if is_hook and t_in > 0:
                    en = f":enable='gte(t,{t_in:.3f})" + (f"*lt(t,{secs:.3f})" if secs else "") + "'"
                elif secs and not is_title:
                    en = f":enable='lt(t,{secs:.3f})'"
                else:
                    en = ""
                ypos = f"y='({ty})*{m:.4f}'" if ty != "0" else "y=0"
                if is_hook and slam_t:                                                   # word slam: the engine's own title lines at preview size (the picture is rescaled by the slam scale)
                    import vfx as _V
                    cy_ = (c.vfx_side.get("title") or {}).get("cy") or 1920 * 0.17
                    en_expr = en[len(":enable='"):-1] if en else None
                    parts.pop()                                                          # the plain scaled copy of the title is not used
                    parts += _V.title_lines(idx, cur, slam_t, {"cy": float(cy_) * m, "enable": en_expr}, W=ow, H=oh, out_label=nxt, hk_label=f"hkw{wi}")
                    cur = nxt
                    continue
                parts.append(f"[{cur}][ovp{wi}_{oi}]overlay=x=0:{ypos}:format=auto:eof_action=pass:shortest=1{en}[{nxt}]")
                cur = nxt
            tz_a = teaser_assets(c.rdir) if use_base and "[oseq]" in gtext else None
            if tz_a:                                                                            # the opening teaser: headline pop-in, held headline, branded swipe
                sw = tz_a["swipe"]
                extra_in.append(("seq", tz_a["pattern"]))
                i_seq = 1 + len(extra_in)
                extra_in.append(Path(tz_a["hold"]))
                i_hold = 1 + len(extra_in)
                extra_in.append(Path(tz_a["swipe_png"]))
                i_sw = 1 + len(extra_in)
                parts.append(f"[{i_seq}:v]format=rgba,setpts=PTS-STARTPTS,scale={ow}:{oh}:flags=bilinear[tzs{wi}]")
                parts.append(f"[{cur}][tzs{wi}]overlay=0:0:format=auto:eof_action=pass:enable='lt(t,{tz_a['reveal']:.3f})'[tzv{wi}a]")
                parts.append(f"[{i_hold}:v]format=rgba,scale={ow}:{oh}:flags=bilinear[tzh{wi}]")
                parts.append(f"[tzv{wi}a][tzh{wi}]overlay=0:0:format=auto:eof_action=pass:enable='between(t,{tz_a['reveal']:.3f},{tz_a['offset']:.3f})'[tzv{wi}b]")
                pp = f"clip((t-{sw['t0']:.3f})/{max(0.05, sw['dur']):.3f},0,1)"
                parts.append(f"[{i_sw}:v]format=rgba,scale=-2:{oh}:flags=bilinear[tzw{wi}]")
                parts.append(f"[tzv{wi}b][tzw{wi}]overlay=x='({sw['frame_w']:g}-({sw['frame_w']:g}+{sw['panel_w']:g})*pow({pp},2)*(3-2*{pp}))*{m:.4f}':y=0:format=auto:eof_action=pass:"
                             f"enable='between(t,{sw['t0']:.3f},{sw['t0'] + sw['dur']:.3f})'[tzv{wi}]")
                cur = f"tzv{wi}"
            if use_base and (c.edits.get("logo") or {}).get("style", "none") != "none":      # the logo intro, also in the server preview
                extra_in.append(logo_asset(c))
                parts += AP.logo_graph(1 + len(extra_in), cur, c.edits["logo"], out=f"vwl{wi}", W=ow, H=oh)
                cur = f"vwl{wi}"
            vl = f"pvw{wi}"
            parts.append(f"[{cur}]{ass_flt},setpts=PTS-STARTPTS[{vl}]")
            parts.append(f"[1:a]atrim=start={fa / FPS:.4f}:end={fb / FPS:.4f},asetpts=PTS-STARTPTS[pa{wi}]")
            vlabels.append(f"[{vl}]")
            alabels.append(f"[pa{wi}]")
            n_part += 1
        return parts, vlabels, alabels, extra_in, n_part

    used_base = base_lines is not None
    try:
        parts, vlabels, alabels, extra_in, n_part = build(used_base)
    except _NoBase:
        used_base = False
        parts, vlabels, alabels, extra_in, n_part = build(False)
    inter = "".join(f"{v}{a}" for v, a in zip(vlabels, alabels))
    parts.append(f"{inter}concat=n={n_part}:v=1:a=1[pv][pa]")
    # NB: [0:v] is used once per trim -> ffmpeg auto-inserts splits
    script = out_dir / "preview-filter.txt"
    script.write_text(";\n".join(parts), encoding="utf-8")
    tag = hashlib.sha1(json.dumps([c.edits, c.layer["changes"], "pv2" if used_base else "pv1"] + ([height] if height != 540 else []) + ([list(wins)] if preview_window is not None else [])
                                  + (["vfx", [i.get("id") for i in vfx_items]] if vfx_on else []), sort_keys=True, default=str).encode()).hexdigest()[:8]
    dest = out_dir / f"preview-{tag}.mp4"
    for old in sorted(out_dir.glob("preview-*.mp4"), key=lambda q: q.stat().st_mtime)[:-2]:     # keep the 2 newest previews
        try:
            old.unlink()
        except OSError:
            pass
    _tick(progress, 20, "Render preview")
    audio_src = c.vertical
    extra_args: list[str] = []
    for png in extra_in:
        if isinstance(png, tuple) and png[0] == "vfxin":                 # the effect block's own input (arguments exactly as the engine made them)
            extra_args += list(png[1])
        elif isinstance(png, tuple):                                     # an image sequence (the teaser's headline pop-in), not a looped picture
            extra_args += ["-framerate", str(FPS), "-start_number", "0", "-i", str(png[1])]
        else:
            extra_args += ["-loop", "1", "-framerate", str(FPS), "-t", f"{float(c.tl['out_total']):.3f}", "-i", str(png)]
    P._run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(proxy), "-i", str(audio_src), *extra_args, "-filter_complex_script", str(script),
            "-map", "[pv]", "-map", "[pa]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(dest)], cwd=out_dir)
    # cheap QA: warnings + locked ranges (no clip_qa pass in preview)
    qa = {"mode": "preview", "height": height, "warnings": c.layer["warnings"], "locked": [list(r) for r in c.layer["locked"]],
          "windows": [[a / FPS, b / FPS] for a, b in wins], "ass": ass_info, "framing": "original" if used_base else "auto",
          **({"vfx": {"windows": vfx_rep, "items": len(vfx_items)}} if vfx_on else {}), **({"window": [wins[0][0] / FPS, wins[0][1] / FPS]} if preview_window is not None else {})}
    _tick(progress, 100, "Preview siap")
    return {"video": dest, "qa": qa}


# =====================================================================================================================
# public API
# =====================================================================================================================
def _commit_version(clip_id: int, edits: dict, note: str, rendered: Path, qa: dict, sha: str) -> int:
    """clip_edits row for the new final render: version = max+1, is_active moves here.  File fallback when the table is missing."""
    try:
        d = _db()
        con = d.connect()
        try:
            r = con.execute("SELECT COALESCE(MAX(version),0) FROM clip_edits WHERE clip_id=?", (clip_id,)).fetchone()
            ver = int(r[0]) + 1
            par = con.execute("SELECT version FROM clip_edits WHERE clip_id=? AND is_active=1 AND version>0", (clip_id,)).fetchone()
            con.execute("UPDATE clip_edits SET is_active=0 WHERE clip_id=?", (clip_id,))
            con.execute("INSERT INTO clip_edits(clip_id, version, parent_version, edits_json, note, created_at, rendered_path, qa_json, is_active, file_sha256) "
                        "VALUES(?,?,?,?,?,?,?,?,1,?)", (clip_id, ver, par[0] if par else None, json.dumps(edits, ensure_ascii=False), note, d.now_iso(),
                                                       str(rendered), json.dumps(qa, ensure_ascii=False, default=str), sha))
            con.commit()
            return ver
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return 0


def _file_version(edit_dir: Path) -> int:
    vs = [int(m.group(1)) for p in (edit_dir / "versions").glob("v*") if (m := re.match(r"v(\d+)$", p.name))] if (edit_dir / "versions").is_dir() else []
    return max(vs or [0]) + 1


def merge_sfx_qa(qa: dict, sq: dict | None) -> dict:
    """The picture's full QA runs on the audio BEFORE the user's SFX edits are mixed in, so its sfx.* gates (and loudness) judge a file that no longer exists
    (found by the real E2E: a final whose SFX measures +1.7 dB was stored with hard_pass False because the pre-remix sfx.audible said 'boing at 10.0 s lift -0.4 dB').
    The remix measured the REAL final: its sfx gates replace the picture's, counts and hard_pass are recomputed; the pre-remix verdict is kept under gates_before_sfx."""
    inner = [g for g in ((sq or {}).get("gates") or []) if str(g.get("id", "")).startswith("sfx.")]
    if not inner or not isinstance(qa.get("gates"), list):
        return qa
    qa["gates_before_sfx"] = [g for g in qa["gates"] if str(g.get("id", "")).startswith("sfx.")]
    qa["gates"] = [g for g in qa["gates"] if not str(g.get("id", "")).startswith("sfx.")] + inner
    qa["n_fail"] = sum(1 for g in qa["gates"] if g.get("status") == "FAIL")
    qa["n_warn"] = sum(1 for g in qa["gates"] if g.get("status") == "WARN")
    qa["hard_pass"] = qa["n_fail"] == 0
    for k in ("lufs", "true_peak"):
        if sq.get(k) is not None:
            qa[k] = sq[k]
    return qa


def render_edit_dir(rdir: Path, mode: str, note: str = "", progress=lambda pct, msg="": None, clip_id: int | None = None, clip_row=None,
                    edits: dict | None = None, run_qa: bool = True, preview_height: int = 540, preview_window=None) -> dict:
    """Same as render_edit but starting from a render directory (tests / fixtures).  Versioning: DB when clip_id is given, else folders edit\\versions\\vN."""
    if mode not in ("preview", "final"):
        raise EditError("mode harus 'preview' atau 'final'")
    c = load_ctx(Path(rdir), clip_id, clip_row, edits)
    if mode == "preview":
        out = render_preview_ctx(c, c.edit_dir / "preview", progress, height=preview_height, preview_window=preview_window)
        return {"rendered_path": str(out["video"]), "qa": out["qa"], "version": 0}
    ver_guess = _file_version(c.edit_dir)
    if clip_id is not None:
        try:
            con = _db().connect()
            ver_guess = int(con.execute("SELECT COALESCE(MAX(version),0) FROM clip_edits WHERE clip_id=?", (clip_id,)).fetchone()[0]) + 1
            con.close()
        except Exception:  # noqa: BLE001
            pass
    out_dir = c.edit_dir / "versions" / f"v{ver_guess}"
    res = render_final_ctx(c, out_dir, progress, run_qa=run_qa)
    if clip_id is not None and c.edits.get("sfx"):          # the user's SFX edits (moved / deleted / added sounds) go onto the finished picture: audio remix + -c:v copy
        import edit_audio
        sq = edit_audio.apply_sfx_edits_to_render(clip_id, Path(res["video"]), c.edits, progress)
        if sq:
            res["qa"]["sfx_edit"] = sq
            merge_sfx_qa(res["qa"], sq)
    sha = hashlib.sha256(Path(res["video"]).read_bytes()).hexdigest()
    version = ver_guess
    if clip_id is not None:
        v = _commit_version(clip_id, c.edits, note, Path(res["video"]), res["qa"], sha)
        if v:
            version = v
            if v != ver_guess:       # raced with another writer: move the files to the right folder name
                dst = c.edit_dir / "versions" / f"v{v}"
                if not dst.exists():
                    out_dir.rename(dst)
                    res["video"] = dst / Path(res["video"]).name
    (c.edit_dir / "versions").mkdir(parents=True, exist_ok=True)
    try:
        (Path(res["video"]).parent / "edits.json").write_text(json.dumps({"edits": c.edits, "note": note, "version": version, "sha256": sha}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return {"rendered_path": str(res["video"]), "qa": res["qa"], "version": version}


def render_edit(clip_id: int, mode: str, note: str = "", progress: Callable[[float, str], None] = lambda pct, msg="": None, preview_height: int = 540,
                preview_window=None) -> dict:
    """API contract.  Reads the clip row (db.py), renders\\<slug>\\edit\\*.json + proxy.mp4 and the user's draft (clip_edits version 0, or
    edit\\draft.json).  preview -> edit\\preview\\preview-<hash>.mp4 (version 0, nothing written to the DB); final -> edit\\versions\\v<N>\\<slug>-vertical.mp4
    AND a new clip_edits row (version = max+1, is_active=1, qa_json, file_sha256) written HERE; the caller must not insert it again."""
    d = _db()
    con = d.connect()
    try:
        row = con.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise EditError(f"klip {clip_id} tidak ada")
    rdir = d.renders_dir() / row["slug"]
    if not rdir.is_dir():
        rdir = Path(row["file_path"]).parent
    return render_edit_dir(rdir, mode, note, progress, clip_id=clip_id, clip_row=row, run_qa=os.environ.get("CLIPLAB_EDIT_QA", "on").lower() != "off", preview_height=preview_height,
                           preview_window=preview_window if mode == "preview" else None)


def render_audio(clip_id: int, mode: str, progress: Callable[[float, str], None] = lambda pct, msg="": None, note: str = "") -> dict:
    """SFX-only render (seconds, no picture work): the final event list (auto events minus the user's deletes, with moves, plus the user's own) is mixed over the stored
    dialogue-only twin with the same closed-loop loudness chain and muxed into the existing picture with `-c:v copy`.  mode 'preview' -> edit/preview\audio-<hash>.mp4;
    'final' -> a new clip_edits version (max+1, is_active=1, qa_json with sfx.present / sfx.audible / sfx.too_loud, file_sha256); a final REJECTS sounds without a clear
    licence (edit_audio.AudioError, code 'sfx_licence').  Implementation: edit_audio.py."""
    import edit_audio
    return edit_audio.render_audio(clip_id, mode, progress, note=note)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Edit Video render")
    ap.add_argument("target", help="clip id or render directory")
    ap.add_argument("--mode", default="preview", choices=["preview", "final"])
    ap.add_argument("--no-qa", action="store_true")
    a = ap.parse_args()
    cb = lambda p, m="": print(f"{p:5.0f}% {m}", flush=True)
    if a.target.isdigit():
        print(json.dumps(render_edit(int(a.target), a.mode, "", cb), indent=1, default=str))
    else:
        print(json.dumps(render_edit_dir(Path(a.target), a.mode, "", cb, run_qa=not a.no_qa), indent=1, default=str))
