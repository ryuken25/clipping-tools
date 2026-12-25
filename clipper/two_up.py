"""two_up: stacked two-person layout (speaker A on top, speaker B below) for stretches where two people talk to each other.

    framing.two_up = auto | off      (template; CLI `auto_clip.py --range ... --two-up auto|off`; `off` = the old single-crop behaviour)

Why it exists: the v4 framing picks ONE speaker per camera shot (mouth motion x loudness over the whole shot).  In a close two-shot of a
dialogue that lands on the same, more animated person every time, so the other one never appears.  This module
  1. finds who talks when from the VOICES (ECAPA windows, 2-means started from the two biggest voices of the source diarization) and maps the
     two voices to the left / right person with the mouth motion of the two faces (12.5 fps YuNet landmarks),
  2. finds "dialogue runs": a change of speaker within `turn_s` opens a window of `hold_s` before and after the turn; touching windows merge,
     so a monologue after a short exchange is not two-up,
  3. cuts the render pieces where a run starts / ends (in a pause) and plans every piece: two (stacked panels) / group (both people in one crop of
     a wide shot) / single (the person who talks) / keep (old behaviour); the calm-rhythm rule (at most one two-up change per min_dwell_s) is solved
     globally with a small dynamic programme; the panel order is fixed per run (who spoke first is on top),
  4. builds the crop geometry of each 1080x960 panel (9:8, face about 30 % of the panel height, never contains part of the other face, keeps the
     title band clear).
Everything except `voice_labels` / `mouth_activity` is pure (no I/O) and unit tested without video: tests/test_two_up.py.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

PANEL_W, PANEL_H = 1080, 960            # two panels = 1080x1920
FACE_HALF_W = 0.45                      # face half width = 0.45 * fh (the face_src box of the pipeline)
FACE_TOP, FACE_BOT = 0.62, 0.66         # face box above / below the face centre, in units of fh

DEFAULTS = {
    "mode": "off",                      # auto | off
    "min_face_h": 170.0,                # source px: smaller faces would be upscaled > ~3x in a panel -> the old layout (or a group crop)
    "min_size_ratio": 0.55,             # the smaller face must be at least this fraction of the bigger one (same camera distance)
    "turn_s": 3.0,                      # speaker change within this many seconds = rapid exchange
    "hold_s": 2.5,                      # how much of the turn before / after a change stays in the exchange window
    "min_active_s": 0.5,                # a voice must hold this long to count as a turn (a laugh or a one-word "oke" is not)
    "min_run_s": 2.0,                   # a two-up stretch shorter than this (output seconds) is dropped (no flash layouts)
    "min_dwell_s": 4.0,                 # calm rhythm: at most one two-up <-> other change per this many output seconds
    "min_piece_s": 1.0,                 # no piece shorter than this is made by a layout cut
    "face_ratio": 0.30,                 # face height / panel height
    "repick": True,                     # single pieces inside a two-person shot follow the person who talks when the evidence is clear
    "voice_win_s": 1.0,                 # ECAPA window
    "voice_hop_s": 0.25,
    "max_voice_cos": 0.90,              # cosine of the two voice centroids above this = one voice (nothing to alternate)
    "min_map_conf": 0.05,               # voice -> side mapping confidence below this keeps the old layout
}


def cfg_of(options: dict | None) -> dict:
    """Plan config from the render options (`two_up` = auto | off, optional `two_up_<key>` overrides) over DEFAULTS."""
    o = options or {}
    out = dict(DEFAULTS)
    mode = str(o.get("two_up") or "off").lower()
    out["mode"] = mode if mode in ("auto", "off") else "off"
    for k in DEFAULTS:
        if k != "mode" and o.get("two_up_" + k) is not None:
            out[k] = type(DEFAULTS[k])(o["two_up_" + k])
    return out


# ------------------------------------------------------------------------------------------------------------------------ geometry
def _even(v: float) -> int:
    return int(v) // 2 * 2


def face_box(f: dict) -> tuple[float, float, float, float]:
    """Face box in source px (x0, y0, x1, y1) from {cx, cy, fh}."""
    return (f["cx"] - FACE_HALF_W * f["fh"], f["cy"] - FACE_TOP * f["fh"], f["cx"] + FACE_HALF_W * f["fh"], f["cy"] + FACE_BOT * f["fh"])


def panel_crop(face: dict, other: dict | None, info: dict, ypos: float = 0.46, ratio: float = 0.30, min_h: int = 360, min_top: float | None = None) -> dict | None:
    """Crop window of one 1080x960 panel around `face` (aspect 9:8).  The window never contains any part of `other`'s face box and keeps the whole
    face box (with a margin) inside.  Tries tighter face ratios until it fits; None when it cannot (the caller keeps the old layout).
    `min_top` (panel output px): the face box must start at least this low (room for the title band above it); a tighter crop is tried when the frame
    edge stops the face from sitting low enough.
    Returns {x0, y0, cw, ch, ratio, scale, fbox} with fbox = the face box in panel output px (0..1080 x 0..960)."""
    W, H = int(info["width"]), int(info["height"])
    ty0, ty1 = int(info.get("crop_min_y") or 0), int(info.get("crop_max_y") or H)
    fx0, fy0, fx1, fy1 = face_box(face)
    fx0, fx1 = min(fx0, face.get("cx_lo", face["cx"]) - FACE_HALF_W * face["fh"]), max(fx1, face.get("cx_hi", face["cx"]) + FACE_HALF_W * face["fh"])      # the whole sway stays in the panel
    for r in (ratio, ratio + 0.04, ratio + 0.08, ratio + 0.12, ratio + 0.16, ratio + 0.20):
        ch = max(float(min_h), face["fh"] / r)
        ch = min(ch, float(ty1 - ty0), W * PANEL_H / PANEL_W)
        cw = ch * PANEL_W / PANEL_H
        cw, ch = _even(cw), _even(ch)
        if cw < 2 or ch < 2:
            continue
        x0 = (fx0 + fx1) / 2 - cw / 2
        if other is not None:
            ox0, _oy0, ox1, _oy1 = head_box(other)
            gap = 0.03 * cw
            if other["cx"] > face["cx"]:
                x0 = min(x0, ox0 - gap - cw)          # crop right edge stays left of the other face
            else:
                x0 = max(x0, ox1 + gap)               # crop left edge stays right of the other face
        x0 = max(0.0, min(float(W - cw), x0))
        y0 = face["cy"] - ypos * ch
        if min_top is not None:
            y0 = min(y0, fy0 - min_top * ch / PANEL_H)          # start the crop higher so the face box sits under the title band
        y0 = max(float(ty0), min(float(ty1 - ch), y0))
        mx, my = 0.04 * cw, 0.03 * ch
        if fx0 < x0 + mx or fx1 > x0 + cw - mx or fy0 < y0 + my or fy1 > y0 + ch - my:
            continue                                   # the face box would touch the crop edge
        if other is not None:
            ox0, oy0, ox1, oy1 = head_box(other)
            if ox0 < x0 + cw and ox1 > x0 and oy0 < y0 + ch and oy1 > y0:
                continue                               # the other face leaks into this panel
        s = PANEL_H / ch
        if min_top is not None and (fy0 - y0) * s < min_top - 1.5:
            continue                                   # the title band would touch the face
        return {"x0": int(round(x0)), "y0": int(round(y0)), "cw": cw, "ch": ch, "ratio": round(r, 3), "scale": round(s, 3),
                "fbox": ((fx0 - x0) * s, (fy0 - y0) * s, (fx1 - x0) * s, (fy1 - y0) * s)}
    return None


def head_box(f: dict) -> tuple[float, float, float, float]:
    """The other person's head with the nose / ear / hair a face detector does not box (a profile sticks out sideways): wider than face_box."""
    lo, hi = f.get("cx_lo", f["cx"]), f.get("cx_hi", f["cx"])            # people lean and sway: the box covers where the head was during the shot
    return (min(lo, f["cx"]) - 0.65 * f["fh"], f["cy"] - 0.70 * f["fh"], max(hi, f["cx"]) + 0.65 * f["fh"], f["cy"] + 0.66 * f["fh"])


def clear_ypos(title_bottom: float | None, fh_out: float, base: float = 0.46, max_ypos: float = 0.64) -> float:
    """Face-centre fraction of the TOP panel so the face box starts below the title band (`title_bottom` = output px, None = no band)."""
    if not title_bottom:
        return base
    need = float(title_bottom) + FACE_TOP * fh_out + 14.0
    return max(base, min(max_ypos, need / PANEL_H))


def pair_of(people: list[dict], info: dict, cfg: dict, ypos_top: float = 0.46, ypos_bot: float = 0.46, top_min: float | None = None) -> dict | None:
    """The two usable people of a shot: {"left": p, "right": q, "crops": {(side, slot): crop}} or None.
    Usable = the two biggest faces, both >= min_face_h, similar size, and both panels fit in both slots (see panel_crop)."""
    cand = sorted([p for p in people if p["fh"] >= cfg["min_face_h"]], key=lambda p: -p["fh"])[:2]
    if len(cand) < 2:
        return None
    if min(p["fh"] for p in cand) < cfg["min_size_ratio"] * max(p["fh"] for p in cand):
        return None
    left, right = sorted(cand, key=lambda p: p["cx"])
    crops = {}
    for side, p, o in (("left", left, right), ("right", right, left)):
        for slot, yp in (("top", ypos_top), ("bottom", ypos_bot)):
            c = panel_crop(p, o, info, yp, cfg["face_ratio"], min_top=top_min if slot == "top" else None)
            if c is None:
                return None
            crops[(side, slot)] = c
    return {"left": left, "right": right, "crops": crops}


def group_face(people: list[dict], info: dict) -> dict | None:
    """One 9:16 crop that holds the two biggest faces of a wide shot (face dict for the single-crop code path), None when it does not fit."""
    cand = sorted(people, key=lambda p: -p["fh"])[:2]
    if len(cand) < 2:
        return None
    H = int(info["height"])
    cmin, cmax = int(info.get("crop_min_y") or 0), int(info.get("crop_max_y") or H)
    xs0 = min(p["cx"] - 1.0 * p["fh"] for p in cand)         # a handheld wide shot drifts: room on both sides
    xs1 = max(p["cx"] + 1.0 * p["fh"] for p in cand)
    need = (xs1 - xs0) * 1.12 * 16 / 9
    if need > 0.95 * (cmax - cmin):
        return None
    return {"cx": (xs0 + xs1) / 2, "cy": sum(p["cy"] for p in cand) / 2, "fh": max(p["fh"] for p in cand), "crop_h": int(max(600, need)), "min_h": 300,
            "n": min(p["n"] for p in cand), "faces_in_shot": 2, "conf": 0.6, "fallback": "group", "tile": None, "others": [], "static": True}


# ------------------------------------------------------------------------------------------------------------------------ speaker timeline
def voice_timeline(labels: list[tuple[float, int | None]], hop_s: float) -> list[dict]:
    """labels = [(t_centre, 0 | 1 | None)] on a regular grid (None = no speech).  A 3-window median removes single-window flips; returns
    [{"s", "e", "who": 0 | 1 | None}] (who = voice index, mapped to a screen side later by `map_voices`)."""
    lab = [l for _t, l in labels]
    sm = list(lab)
    for i in range(1, len(lab) - 1):
        if lab[i] is not None and lab[i - 1] is not None and lab[i - 1] == lab[i + 1] and lab[i - 1] != lab[i]:
            sm[i] = lab[i - 1]
    segs: list[dict] = []
    for (t, _), l in zip(labels, sm):
        a, b = t - hop_s / 2, t + hop_s / 2
        if segs and segs[-1]["who"] == l and a - segs[-1]["e"] < 1e-6:
            segs[-1]["e"] = b
        else:
            segs.append({"s": a, "e": b, "who": l})
    return segs


def map_voices(segs: list[dict], act: dict[str, list[tuple[float, float]]]) -> tuple[dict[int, str], float]:
    """Which voice sits on which side?  For each voice, the mean mouth motion of the left face and of the right face while that voice talks (each
    person's motion normalised by its own median).  The assignment with the larger total contrast wins.  -> ({voice: side}, confidence 0..1);
    a small confidence = the mouths do not tell (the caller keeps the old layout)."""
    base = {}
    for side, ser in act.items():
        vals = sorted(v for _t, v in ser)
        base[side] = max(1e-4, vals[len(vals) // 2]) if vals else 1.0

    def mean_motion(side, v):
        xs = [m / base[side] for t, m in act.get(side, []) if any(sg["who"] == v and sg["s"] <= t < sg["e"] for sg in segs)]
        return sum(xs) / len(xs) if xs else None
    m = {(v, side): mean_motion(side, v) for v in (0, 1) for side in ("left", "right")}
    if any(x is None for x in m.values()):
        return {0: "right", 1: "left"}, 0.0
    sa = (m[(0, "right")] - m[(0, "left")]) + (m[(1, "left")] - m[(1, "right")])      # A: voice 0 right, voice 1 left
    tot = abs(m[(0, "right")]) + abs(m[(0, "left")]) + abs(m[(1, "left")]) + abs(m[(1, "right")])
    conf = min(1.0, abs(sa) / max(1e-6, tot))
    return ({0: "right", 1: "left"} if sa >= 0 else {0: "left", 1: "right"}), float(conf)


def sided(segs: list[dict], mapping: dict[int, str]) -> list[dict]:
    """The voice timeline with `who` = "left" | "right" | None."""
    return [{"s": sg["s"], "e": sg["e"], "who": mapping.get(sg["who"]) if sg["who"] is not None else None} for sg in segs]


def active_spans(segs: list[dict], min_active_s: float) -> list[dict]:
    """Merge the timeline into talking spans of one person: [{"s","e","who"}]; blips shorter than min_active_s dropped (a laugh or a one-word
    "oke" is not a turn), gaps of silence (None) shorter than 0.4 s between two spans of the same person bridged."""
    out: list[dict] = []
    for sg in segs:
        if sg["who"] is None:
            continue
        if out and out[-1]["who"] == sg["who"] and sg["s"] - out[-1]["e"] <= 0.4:
            out[-1]["e"] = sg["e"]
        else:
            out.append(dict(sg))
    return [sp for sp in out if sp["e"] - sp["s"] >= min_active_s]


def dialogue_runs(spans: list[dict], cfg: dict) -> list[dict]:
    """Stretches of rapid exchange.  Every change of speaker (consecutive spans of DIFFERENT people with a gap <= turn_s) opens a window around the
    turn: the last hold_s of the first span plus the first hold_s of the reply.  Windows that touch are merged into one run, so a long monologue
    that follows a short exchange is NOT shown as two-up.  Each run: {"s", "e", "first": side that spoke first (goes on top), "turns": n}."""
    hold = cfg["hold_s"]
    events = []
    for prev, sp in zip(spans, spans[1:]):
        if prev["who"] != sp["who"] and sp["s"] - prev["e"] <= cfg["turn_s"]:
            events.append({"s": max(prev["s"], prev["e"] - hold), "e": min(sp["e"], sp["s"] + hold), "first": prev["who"]})
    runs: list[dict] = []
    for ev in events:
        if runs and ev["s"] <= runs[-1]["e"] + 0.6:
            runs[-1]["e"] = max(runs[-1]["e"], ev["e"])
            runs[-1]["turns"] += 1
        else:
            runs.append({"s": ev["s"], "e": ev["e"], "first": ev["first"], "turns": 1})
    return runs


def single_pick(segs: list[dict], t0: float, t1: float, cfg: dict) -> tuple[str | None, float]:
    """Who owns [t0, t1] when it is a one-person stretch: ("left" | "right" | None, share of the span).  None = not clear."""
    tot = {"left": 0.0, "right": 0.0}
    for sg in segs:
        a, b = max(t0, sg["s"]), min(t1, sg["e"])
        if b > a and sg["who"] in tot:
            tot[sg["who"]] += b - a
    span = max(1e-6, t1 - t0)
    who = max(("left", "right"), key=lambda s: tot[s])
    other = "right" if who == "left" else "left"
    if tot[who] >= max(0.5, 0.25 * span) and tot[who] >= 2.0 * tot[other]:
        return who, tot[who] / span
    return None, 0.0


# ------------------------------------------------------------------------------------------------------------------------ plan
def split_at_runs(pieces: list[tuple], shots: dict, fps: float, cfg: dict, db: list[float] | None = None, hop: float = 0.02) -> tuple[list[tuple], list[int]]:
    """Cut the pieces (pa, pb, shot, ...; frames of the clip timeline) where a dialogue run of their shot starts or ends, so a long piece is two-up
    only where the exchange really is.  A cut moves (at most 0.4 s) to the quietest instant of `db` (loudness per `hop` s) so it lands in a pause,
    and never leaves a sliver shorter than min_piece_s.  -> (new pieces, origin index of every new piece)."""
    out, origin = [], []
    min_f = max(2, round(cfg["min_piece_s"] * fps))
    for idx, pc in enumerate(pieces):
        pa, pb, shot = pc[0], pc[1], pc[2]
        sh = shots.get(shot) or {}
        cuts: list[int] = []
        for r in (sh.get("runs") or []) if sh.get("pair") else []:
            for edge in (r["s"], r["e"]):
                f = round(edge * fps)
                if pa + min_f <= f <= pb - min_f:
                    if db:
                        lo, hi = max(pa + min_f, f - round(0.4 * fps)), min(pb - min_f, f + round(0.4 * fps))
                        best, bv = f, 1e9
                        for g in range(lo, hi + 1):
                            i0 = int(g / fps / hop)
                            seg = db[max(0, i0 - 2):i0 + 3]
                            v = sum(seg) / len(seg) if seg else 0.0
                            if v < bv - 1e-9:
                                best, bv = g, v
                        f = best
                    cuts.append(f)
        keep: list[int] = []
        for f in sorted(set(cuts)):
            if (not keep or f - keep[-1] >= min_f) and pb - f >= min_f and f - pa >= min_f:
                keep.append(f)
        edges = [pa] + keep + [pb]
        for a, b in zip(edges, edges[1:]):
            out.append((a, b) + tuple(pc[2:]))
            origin.append(idx)
    return out, origin


def _gain(layout: int, want: bool, dur: float) -> float:
    if layout == 1:
        return dur if want else -0.5 * dur           # two-up where nobody alternates is a small loss
    return 0.0 if want else 0.25 * dur               # single where one person talks is the old, fine behaviour


def plan_pieces(pieces: list[dict], shots: dict, cfg: dict) -> list[dict]:
    """Decide the layout of every piece.
    pieces: [{"t0","t1": clip seconds (before cuts), "o0","o1": output seconds, "shot": index, "react": bool, "fixed": bool}]
    shots:  {shot_index: {"pair": pair_of(...) or None, "kind": "pair" | "group", "segs", "spans", "runs"}}
    Returns one dict per piece: {"mode": "two" | "single" | "group" | "keep", "top": side, "bottom": side, "pick": side | None, "why": str}.
      two    = stacked panels (needs a usable pair and a dialogue run over the piece)
      group  = both people small in one wide shot during an exchange: one crop that holds both (the pipeline builds it)
      single = a two-person shot without exchange: the person who talks (voice) is framed when clear, else the old pick
      keep   = nothing known: the old framing
    The calm-rhythm rule is solved globally (dynamic programming): at most one two-up <-> other change per min_dwell_s, maximising the time that is
    two-up where the speakers really alternate; stretches that cannot be two-up (a one-face camera angle) stay as they are."""
    n = len(pieces)
    plan = [{"mode": "keep", "top": None, "bottom": None, "pick": None, "why": "off"} for _ in range(n)]
    if cfg.get("mode") != "auto" or n == 0:
        return plan
    want, can, first, base = [], [], [], []
    for p in pieces:
        sh = shots.get(p["shot"])
        runs = (sh or {}).get("runs") or []
        hit = next((r for r in runs if r["e"] > p["t0"] + 0.15 and r["s"] < p["t1"] - 0.15), None)
        free = not p.get("react") and not p.get("fixed")
        usable = bool(sh and sh.get("pair")) and free
        can.append(usable)
        want.append(bool(hit) and usable)
        first.append(hit["first"] if hit else None)
        if not sh:
            base.append({"mode": "keep", "pick": None, "why": "no two-person data"})
        elif hit and not usable:
            ok = sh.get("kind") == "group" and free
            base.append({"mode": "group" if ok else "keep", "pick": None, "why": f"exchange ({hit['turns']} turns) in a shot without a usable pair"})
        elif sh.get("pair") and not hit and cfg.get("repick") and free:
            who, share = single_pick(sh.get("segs") or [], p["t0"], p["t1"], cfg)
            base.append({"mode": "single", "pick": who, "why": f"one speaker {who} ({share:.0%})" if who else "speaker unclear"})
        else:
            base.append({"mode": "keep", "pick": None, "why": "no exchange"})

    def drop_short(flags: list[bool]) -> None:
        i = 0
        while i < n:
            if flags[i]:
                j = i
                while j + 1 < n and flags[j + 1]:
                    j += 1
                if pieces[j]["o1"] - pieces[i]["o0"] < cfg["min_run_s"]:
                    for k in range(i, j + 1):
                        flags[k] = False
                i = j + 1
            else:
                i += 1
    drop_short(want)
    dwell = cfg["min_dwell_s"]
    states: dict[tuple[int, float | None], tuple[float, list[int]]] = {}
    d0 = pieces[0]["o1"] - pieces[0]["o0"]
    for L in (0, 1):
        if L == 1 and not can[0]:
            continue
        states[(L, None)] = (_gain(L, want[0], d0), [L])
    for i in range(1, n):
        dur = pieces[i]["o1"] - pieces[i]["o0"]
        nxt: dict[tuple[int, float | None], tuple[float, list[int]]] = {}
        for (L, tc), (val, path) in states.items():
            for L2 in (0, 1):
                if L2 == 1 and not can[i]:
                    continue
                tc2 = tc
                if L2 != L:
                    if tc is not None and pieces[i]["o0"] - tc < dwell - 1e-6:
                        continue
                    tc2 = pieces[i]["o0"]
                cand = (val + _gain(L2, want[i], dur), path + [L2])
                if (L2, tc2) not in nxt or cand[0] > nxt[(L2, tc2)][0]:
                    nxt[(L2, tc2)] = cand
        states = nxt
    layout = list(max(states.values(), key=lambda v: v[0])[1]) if states else [0] * n
    flags = [x == 1 for x in layout]
    drop_short(flags)                                     # a stretch the rhythm shortened below min_run_s goes too
    order = None
    for i in range(n):
        if flags[i]:
            if i == 0 or not flags[i - 1]:
                order = first[i] if first[i] in ("left", "right") else (order or "right")
            top = order or "right"
            plan[i] = {"mode": "two", "top": top, "bottom": "left" if top == "right" else "right", "pick": None,
                       "why": "exchange" if want[i] else "kept two-up through a short gap (rhythm)"}
        else:
            b = base[i]
            plan[i] = {"mode": b["mode"], "top": None, "bottom": None, "pick": b.get("pick"), "why": b["why"] + ("; rhythm: not two-up" if want[i] else "")}
    return plan


# ------------------------------------------------------------------------------------------------------------------------ video / audio side (not unit tested)
def mouth_activity(source: Path, start: float, spans: list[tuple[float, float]], people: list[dict], W: int, H: int, fps: float = 12.5) -> dict[int, list[tuple[float, float]]]:
    """Mouth motion per person (index into `people`) at `fps`, decoded only inside `spans` (clip seconds).  -> {idx: [(t_clip, motion)]}.
    A person is the face nearest to its median position (people do not move far inside a shot)."""
    import cv2
    import numpy as np
    import pipeline as P
    det = P.v4_yunet(W, H)
    out: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(people))}
    if det is None or not people:
        return out
    merged: list[list[float]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1] + 0.5:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in merged:
        a = max(0.0, a)
        proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start + a:.3f}", "-t", f"{b - a:.3f}", "-i", str(source), "-an",
                                 "-vf", f"fps={fps:g}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=P._LOW_PRIORITY, bufsize=W * H * 3 * 2)
        prev: dict[int, object] = {}
        k = 0
        try:
            while True:
                raw = proc.stdout.read(W * H * 3)
                if len(raw) < W * H * 3:
                    break
                frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                t = a + k / fps
                k += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = P.v4_detect_faces(det, frame, min_score=0.7)
                for i, p in enumerate(people):
                    near = [f for f in faces if math.hypot(f["cx"] - p["cx"], f["cy"] - p["cy"]) < 0.7 * p["fh"]]
                    patch = P._v4_mouth_patch(gray, min(near, key=lambda f: math.hypot(f["cx"] - p["cx"], f["cy"] - p["cy"]))) if near else None
                    if patch is not None and prev.get(i) is not None:
                        out[i].append((float(t), float(cv2.absdiff(patch, prev[i]).mean()) / 255.0))
                    prev[i] = patch
        finally:
            try:
                proc.stdout.close()
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
    return out


def voice_labels(source: Path, t0: float, t1: float, cfg: dict, diar: dict | None = None, log=print) -> list[tuple[float, int | None]] | None:
    """Voice index (0 | 1 | None = no speech) of the audio in [t0, t1] (SOURCE seconds) on a regular grid -> [(t_centre, label)] (t in source seconds).
    ECAPA windows of voice_win_s, a 2-means started from the two biggest voices of the source diarization (sources/<id>/speakers_diar.json) when given.
    None when the two voices are not separable (cosine of the centroids above max_voice_cos = one voice) or ECAPA is unavailable."""
    S = None
    _dev0 = None
    try:
        import numpy as np
        import speakers as S
        # ECAPA runs on the CPU here: loading torch's cuDNN next to CTranslate2 (Whisper) in the render process aborts the whole process natively
        # ("Could not load symbol cudnnGetLibConfig"), which no try/except can catch.  220 one-second windows are cheap on the CPU.
        _dev0 = S._device
        S._device = lambda: "cpu"
        m_ = S._ecapa.get("model")
        if m_ is not None and S._ecapa.get("device") != "cpu":
            m_.device = "cpu"
            m_.mods.to("cpu")
            S._ecapa["device"] = "cpu"
        t0 = max(0.0, t0)
        wav = S.decode_audio(source, t0, t1 - t0)
        if len(wav) < S.SR * 2:
            return None
        mask, fr = S.vad_mask(wav)
        win, hop = int(cfg["voice_win_s"] * S.SR), int(cfg["voice_hop_s"] * S.SR)
        starts = np.arange(0, max(1, len(wav) - win), hop)
        em = S.embed_windows(wav, starts, win)

        def voiced(s):
            a, b = int(s / S.SR / fr), int((s + win) / S.SR / fr)
            return bool(b > a and float(mask[a:b].mean()) > 0.6)
        speech = np.array([voiced(int(s)) for s in starts])
        if speech.sum() < 8:
            return None
        init = None
        if diar and diar.get("speakers"):
            top = sorted(diar["speakers"], key=lambda x: -float(x.get("seconds", 0)))[:2]
            if len(top) == 2 and all(x.get("centroid") for x in top):
                init = np.stack([np.array(x["centroid"], dtype=np.float32) for x in top])
                init /= np.linalg.norm(init, axis=1, keepdims=True) + 1e-9
        if init is None:                                       # no diarization: the two speech windows farthest apart
            sp = em[speech]
            a = sp[0]
            b = sp[int(np.argmin(sp @ a))]
            c = sp[int(np.argmin(sp @ b))]
            init = np.stack([c, b])
        C = init.copy()
        lab = np.argmax(em @ C.T, axis=1)
        for _ in range(6):
            cc = []
            for k in (0, 1):
                m = speech & (lab == k)
                cc.append(em[m].mean(0) if m.sum() >= 3 else C[k])
            C = np.stack(cc)
            C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
            lab = np.argmax(em @ C.T, axis=1)
        cos = float(C[0] @ C[1])
        if cos > cfg["max_voice_cos"] or min(int((speech & (lab == k)).sum()) for k in (0, 1)) < 4:
            log(f"two_up: voices not separable (centroid cosine {cos:.2f})")
            return None
        return [(t0 + (int(s) + win / 2) / S.SR, (int(l) if sp_ else None)) for s, l, sp_ in zip(starts, lab, speech)]
    except Exception as exc:  # noqa: BLE001 - the layout is an extra, never a reason to fail a render
        log(f"two_up: voice analysis failed ({type(exc).__name__}: {str(exc)[:100]})")
        return None
    finally:
        if S is not None and _dev0 is not None:
            S._device = _dev0


def analyze_shots(source: Path, start: float, bounds: list[float], notes: list[dict], kept: list[tuple[float, float]], info: dict, cfg: dict,
                  diar: dict | None = None, title_bottom: float | None = None, log=print) -> dict:
    """Per shot with two or more faces that appears in the kept material: the usable pair (with panel crops for both slots) or, for a wide shot with
    two small faces, the people (kind "group"); the speaker timeline and the dialogue runs.  `kept` = kept clip-time intervals (source seconds relative to
    `start`).  -> {shot_index: {...}}; {} when two_up is off, nothing qualifies, the voices are not separable or the voice -> side mapping is not
    trustworthy (the old layout is then kept everywhere)."""
    if cfg.get("mode") != "auto":
        return {}
    ypos_top = clear_ypos(title_bottom, cfg["face_ratio"] * PANEL_H)
    cand: dict[int, dict] = {}
    for si, (a, b) in enumerate(zip(bounds, bounds[1:])):
        ov = [(max(a, x), min(b, y)) for x, y in kept if min(b, y) > max(a, x) + 0.2]
        people = (notes[si].get("people") if si < len(notes) else None) or []
        if not ov or len(people) < 2:
            continue
        pair = pair_of(people, info, cfg, ypos_top, 0.46, (title_bottom + 8.0) if title_bottom else None)
        if pair is not None:
            cand[si] = {"kind": "pair", "pair": pair, "ov": ov, "people": people}
        else:
            two = sorted(people, key=lambda p: -p["fh"])[:2]
            if group_face(people, info) is not None and min(p["fh"] for p in two) >= 0.55 * max(p["fh"] for p in two):
                cand[si] = {"kind": "group", "pair": None, "ov": ov, "people": people}
            else:
                log(f"two_up: shot {a:.2f}-{b:.2f} has no usable pair (faces {[round(p['fh']) for p in people]})")
    if not cand:
        return {}
    t_lo = min(x for c in cand.values() for x, _ in c["ov"])
    t_hi = max(y for c in cand.values() for _, y in c["ov"])
    labels = voice_labels(source, start + t_lo - 0.5, start + t_hi + 0.5, cfg, diar, log)
    if labels is None:
        return {}
    labels = [(t - start, l) for t, l in labels]                         # clip seconds
    segs_v = voice_timeline(labels, cfg["voice_hop_s"])
    act_all: dict[str, list[tuple[float, float]]] = {"left": [], "right": []}
    for si, c in cand.items():
        if c["kind"] != "pair":
            continue
        pl = [c["pair"]["left"], c["pair"]["right"]]
        act = mouth_activity(source, start, [(x - 0.3, y + 0.3) for x, y in c["ov"]], pl, int(info["width"]), int(info["height"]))
        act_all["left"] += act[0]
        act_all["right"] += act[1]
    mapping, conf = map_voices(segs_v, act_all)
    log(f"two_up: voice -> side {mapping} (mouth-motion confidence {conf:.2f}); {sum(1 for c in cand.values() if c['kind'] == 'pair')} two-person shot(s), "
        f"{sum(1 for c in cand.values() if c['kind'] == 'group')} wide")
    if conf < cfg["min_map_conf"]:
        log("two_up: the mouths do not tell which voice is which person: the old layout stays")
        return {}
    segs = sided(segs_v, mapping)
    out = {}
    for si, c in cand.items():
        a, b = bounds[si], bounds[si + 1]
        sg = [dict(x, s=max(x["s"], a), e=min(x["e"], b)) for x in segs if x["e"] > a and x["s"] < b]
        spans = active_spans(sg, cfg["min_active_s"])
        out[si] = {"kind": c["kind"], "pair": c["pair"], "people": c["people"], "segs": sg, "spans": spans, "runs": dialogue_runs(spans, cfg),
                   "map_conf": round(conf, 3), "mapping": mapping}
    return out
