"""Kinetic keyword: the active keyword of a caption card pops bigger and settles (ASS tags, replaces the normal pop).  Stage: ass.

No filter line: `FxOut.ass` carries the numbers, `tag(intensity)` the ASS override string the pipeline's `v2_write_ass` puts on the keyword
(`card["kinetic"][word_index] = tag`).  `mark_kinetic(card, items)` finds the word of a card that a kinetic item points at.
"""
from __future__ import annotations

from ..context import FxCtx, FxOut

STAGE = "ass"
_DEFAULT = {"1": {"peak": 124, "up_ms": 90, "down_ms": 160}, "2": {"peak": 132, "up_ms": 90, "down_ms": 200}, "3": {"peak": 142, "up_ms": 100, "down_ms": 220}}   # VFX wajib: the old 112-124 % pop was invisible to the eye


def ass_tag(peak: int, up_ms: int, down_ms: int) -> str:
    return (r"\fscx100\fscy100\t(0,%d,\fscx%d\fscy%d)\t(%d,%d,\fscx100\fscy100)" % (up_ms, peak, peak, up_ms, up_ms + down_ms))


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    peak, up, dn = int(p.get("peak", 132)), int(p.get("up_ms", 90)), int(p.get("down_ms", 200))
    return FxOut(stage=STAGE, ass={"t": ctx.t0, "peak": peak, "up_ms": up, "down_ms": dn, "tag": ass_tag(peak, up, dn)},
                 meta={"scale_dz": 0.0, "flash": False, "window": [ctx.f0, ctx.f1]})


def tag(intensity: int = 2, preset: dict | None = None) -> str:
    """ASS override tag of the keyword pop at intensity 1..3 (numbers from the kinetic_keyword preset, built-in table as a fallback)."""
    i = str(min(3, max(1, int(intensity))))
    row = dict(_DEFAULT[i])
    if preset is None:
        try:
            from .. import presets
            preset = presets.get("kinetic_keyword")
        except Exception:  # noqa: BLE001 - a missing preset must not break captions
            preset = None
    if preset:
        row.update({k: v for k, v in (preset.get("intensity", {}).get(i) or {}).items() if k in row})
    return ass_tag(int(row["peak"]), int(row["up_ms"]), int(row["down_ms"]))


TOL_S = 0.15            # the pop belongs to the word whose START is this close to the item time (the item time IS a word start: select._keyword_t)


def mark_kinetic(card: dict, items: list[dict], fps: int = 25) -> dict:
    """Set card["kinetic"] = {word_index: tag} for the kinetic items that point at a word of this card.  The word is the one whose START is nearest to the item time (within TOL_S):
    the old rule took the FIRST word whose span contained the time, so a long first word (a pause stretched it past the keyword's start) stole the pop - the tag then sat on the
    first word of the card, 0.6-1.0 s before the keyword, and the visibility gate measured nothing.  Words flagged `ragu` (word["ragu"]) never get a pop."""
    words = card.get("words") or []
    mark: dict[int, str] = {}
    for it in items or []:
        if str(it.get("preset")) != "kinetic_keyword":
            continue
        t = float(it.get("t", 0.0))
        best, gap = None, TOL_S + 1e-9
        for j, w in enumerate(words):
            s = w.get("s", w.get("start"))
            e = w.get("e", w.get("end"))
            if s is None or e is None or w.get("ragu"):
                continue
            d = abs(float(s) - t)
            if d < gap:
                best, gap = j, d
        if best is not None:
            mark[best] = tag(int(it.get("intensity", 2)))
    if mark:
        card["kinetic"] = mark
    return card
