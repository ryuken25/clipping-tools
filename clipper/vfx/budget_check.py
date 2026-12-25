"""vfx.budget_check - pure checks for the QA gates `vfx.budget` (HARD for auto items, WARN when pinned items cause it)
and `vfx.calm_scale` (WARN).  No I/O, no ffmpeg; not wired into clip_qa.py yet.

Input = the render sidecar `<slug>-vfx.json` (design 2.3), or just its `items` list plus its `pack` dict.  Item keys used:
  t, end (output seconds; f0/f1 + fps are the fallback), preset, weight ("heavy" | "light" | "ambient"), pinned (bool),
  beat_id, scale_dz (float), at_cut (bool, optional), id.
Pack keys used: pack (name), budget_heavy_per_10s (float b), max_per_clip (int).

check_budget(sidecar_or_items, pack=None) -> dict
  {"skip": bool,                      # True when there is no sidecar / no items to judge
   "ok": bool,                        # no HARD violation
   "hard": [violation, ...],          # auto (non-pinned) items broke a rule -> gate FAIL
   "warn": [violation, ...],          # a rule is broken only because of pinned items -> gate WARN
   "limits": {"pack", "per_10s", "per_30s", "max_per_clip"},
   "n_heavy": int, "label": str}      # label = text for g.add (e.g. "Efek berat sesuai paket hype (<= 2/10 dtk, <= 6/30 dtk)")
  violation = {"kind": "window10"|"window30"|"max_per_clip"|"one_heavy_per_beat"|"heavy_overlap",
               "t": float, "count": int, "limit": int, "ids": [...], "pinned": bool}

check_density_max(sidecar_or_items, pack=None) -> dict      (KUALITAS WP6, gate `vfx.density_max`)
  {"skip", "ok", "hard": [violation], "warn": [violation], "limit": int, "max_per_10s": float, "label"}
  Every sliding 10 s window (starting at an effect onset) holds at most `window_limit(pack.max_per_10s)` effects: the mandatory ones and the kinetic keywords COUNT (ambient items
  do not).  A window that only the pinned items push over the limit is a WARN; one that needs an auto item is HARD (the selector should have refused it).
  violation = {"kind": "max_per_10s", "t", "count", "limit", "ids", "pinned"}.

check_calm_scale(items, measured_zoom_events=(), min_gap=4.0) -> dict
  {"skip": bool, "ok": bool, "starts": [seconds], "gaps": [{"t0", "t1", "gap"}...]  # gaps shorter than min_gap
   "label": str}
  starts = item.t of every item with scale_dz >= 0.04 that is not at_cut, plus measured zoom events (QA rhythm.zoom_events,
  floats or {"t": s} dicts).  A measured event within 0.6 s of an item start is the same zoom (QA detects VFX zooms too) and
  is merged, not double counted.
"""
from __future__ import annotations

import math

SCALE_MIN = 0.04            # |Z-1| from which an effect counts as a scale change (QA zoom_scale 1.05 / 2)
SCALE_GAP = 4.0             # minimum seconds between two scale-change starts
MERGE_EPS = 0.6             # measured zoom event this close to an item start = same event
SHARE_BEAT_OK = frozenset({"speed_ramp"})   # design 5.2: a speed ramp may share a beat with the final impact
_EPS = 1e-6


def _unpack(src, pack):
    """sidecar dict | items list -> (items, pack dict)."""
    if src is None:
        return [], pack or {}
    if isinstance(src, dict):
        return list(src.get("items") or []), pack or src.get("pack") or {}
    return list(src), pack or {}


def limits_for(b: float) -> tuple:
    """budget_heavy_per_10s = b -> (max heavy per 10 s window, max heavy per 30 s window) = (ceil(b), floor(3b + 0.5))."""
    b = max(0.0, float(b))
    return int(math.ceil(b - _EPS)), int(math.floor(3.0 * b + 0.5 + _EPS))


def _span(it, fps=25.0):
    t = it.get("t")
    if t is None and it.get("f0") is not None:
        t = it["f0"] / fps
    t = float(t or 0.0)
    e = it.get("end")
    if e is None and it.get("f1") is not None:
        e = it["f1"] / fps
    return t, float(e if e is not None else t)


def _is_heavy(it) -> bool:
    return it.get("weight") == "heavy"


def _window_hits(starts, ids, win, limit):
    """Sorted (t, id) heavy starts; every window [x, x+win) that begins at a start and holds > limit items -> violation tuples."""
    out = []
    for i, (t0, _) in enumerate(starts):
        grp = [(t, k) for t, k in starts[i:] if t < t0 + win - _EPS]
        if len(grp) > limit:
            out.append((t0, len(grp), [k for _, k in grp]))
    return out


def budget_ok(items, b: float) -> bool:
    """True when the non-pinned heavy items fit `b` (<= ceil(b) per 10 s and <= round(3b) per 30 s window)."""
    heavy = sorted((_span(i)[0], i.get("id", n)) for n, i in enumerate(items) if _is_heavy(i) and not i.get("pinned"))
    l10, l30 = limits_for(b)
    return not _window_hits(heavy, None, 10.0, l10) and not _window_hits(heavy, None, 30.0, l30)


def check_budget(src, pack: dict | None = None) -> dict:
    items, pk = _unpack(src, pack)
    items = [i for i in items if isinstance(i, dict)]
    b = float(pk.get("budget_heavy_per_10s", 1.0)) if pk else 1.0
    name = pk.get("pack", "?") if pk else "?"
    l10, l30 = limits_for(b)
    mpc = int(pk.get("max_per_clip", 0) or 0) if pk else 0
    res = {"skip": False, "ok": True, "hard": [], "warn": [], "limits": {"pack": name, "per_10s": l10, "per_30s": l30, "max_per_clip": mpc},
           "n_heavy": 0, "label": f"Efek berat sesuai paket {name} (<= {l10}/10 dtk, <= {l30}/30 dtk)"}
    if not items or not pk:
        res["skip"] = True
        return res
    ident = lambda n, i: i.get("id", f"#{n}")
    heavy_all = [(n, i) for n, i in enumerate(items) if _is_heavy(i)]
    res["n_heavy"] = len(heavy_all)

    def add(kind, t, count, limit, ids, pinned):
        (res["warn"] if pinned else res["hard"]).append({"kind": kind, "t": round(t, 3), "count": count, "limit": limit, "ids": ids, "pinned": pinned})

    # sliding windows: auto items alone decide HARD; if only the pinned ones tip it over, WARN
    auto = sorted((_span(i)[0], ident(n, i)) for n, i in heavy_all if not i.get("pinned"))
    every = sorted((_span(i)[0], ident(n, i)) for n, i in heavy_all)
    for kind, win, lim in (("window10", 10.0, l10), ("window30", 30.0, l30)):
        for t0, c, ids in _window_hits(auto, None, win, lim):
            add(kind, t0, c, lim, ids, False)
        if not res["hard"] or all(v["kind"] != kind for v in res["hard"]):
            for t0, c, ids in _window_hits(every, None, win, lim):
                add(kind, t0, c, lim, ids, True)

    # max_per_clip counts non-pinned, non-ambient items only (matches the selector)
    if mpc:
        n_auto = [ident(n, i) for n, i in enumerate(items) if not i.get("pinned") and i.get("weight") != "ambient"]
        if len(n_auto) > mpc:
            add("max_per_clip", 0.0, len(n_auto), mpc, n_auto, False)

    # one heavy per beat (pinned involvement -> WARN)
    by_beat = {}
    for n, i in heavy_all:
        if i.get("beat_id") and i.get("preset") not in SHARE_BEAT_OK:
            by_beat.setdefault(i["beat_id"], []).append((n, i))
    for bid, grp in by_beat.items():
        if len(grp) > 1:
            add("one_heavy_per_beat", min(_span(i)[0] for _, i in grp), len(grp), 1, [ident(n, i) for n, i in grp], any(i.get("pinned") for _, i in grp))

    # two heavy windows must not overlap
    hv = sorted(((_span(i), n, i) for n, i in heavy_all), key=lambda x: x[0][0])
    for k in range(len(hv) - 1):
        (a0, a1), na, ia = hv[k]
        (b0, b1), nb, ib = hv[k + 1]
        if b0 < a1 - _EPS:
            add("heavy_overlap", b0, 2, 1, [ident(na, ia), ident(nb, ib)], bool(ia.get("pinned") or ib.get("pinned")))

    res["ok"] = not res["hard"]
    return res


def check_density_max(src, pack: dict | None = None) -> dict:
    items, pk = _unpack(src, pack)
    items = [i for i in items if isinstance(i, dict) and i.get("weight") != "ambient"]
    mx = float(pk.get("max_per_10s") or 0.0) if pk else 0.0
    limit = max(1, int(math.floor(mx + _EPS))) if mx > 0 else 0
    res = {"skip": False, "ok": True, "hard": [], "warn": [], "limit": limit, "max_per_10s": mx, "label": f"Efek per jendela 10 dtk <= {limit} (paket {pk.get('pack', '?') if pk else '?'})"}
    if not items or not limit:
        res["skip"] = True
        return res
    ident = lambda n, i: i.get("id", f"#{n}")
    rows = sorted(((_span(i)[0], ident(n, i), bool(i.get("pinned"))) for n, i in enumerate(items)), key=lambda x: x[0])
    seen = set()
    for k, (t0, _, _) in enumerate(rows):
        grp = [r for r in rows[k:] if r[0] < t0 + 10.0 - _EPS]
        if len(grp) <= limit:
            continue
        ids = tuple(r[1] for r in grp)
        if ids in seen:
            continue
        seen.add(ids)
        pinned_only = sum(1 for r in grp if r[2]) > limit
        (res["warn"] if pinned_only else res["hard"]).append({"kind": "max_per_10s", "t": round(t0, 3), "count": len(grp), "limit": limit, "ids": list(ids), "pinned": pinned_only})
    res["ok"] = not res["hard"]
    return res


def check_calm_scale(src, measured_zoom_events=(), min_gap: float = SCALE_GAP) -> dict:
    items, _ = _unpack(src, None)
    starts = []
    for i in items:
        if not isinstance(i, dict) or float(i.get("scale_dz") or 0.0) < SCALE_MIN - _EPS:
            continue
        if i.get("at_cut") or (i.get("params") or {}).get("at_cut"):
            continue
        starts.append(_span(i)[0])
    own = list(starts)
    for z in measured_zoom_events or ():
        t = float(z.get("t", 0.0) if isinstance(z, dict) else z)
        if not any(abs(t - s) <= MERGE_EPS for s in own):
            starts.append(t)
    starts.sort()
    gaps = [{"t0": round(a, 3), "t1": round(b, 3), "gap": round(b - a, 3)} for a, b in zip(starts, starts[1:]) if b - a < min_gap - _EPS]
    return {"skip": not starts, "ok": not gaps, "starts": [round(s, 3) for s in starts], "gaps": gaps,
            "label": f"Perubahan skala berjarak >= {min_gap:g} dtk"}
