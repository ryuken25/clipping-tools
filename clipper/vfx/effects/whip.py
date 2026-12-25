"""Whip / zoom-blur transition at a camera cut: slide + overscan on the geom stage, strong horizontal blur around the cut.  Stage: pixel (+ geom).

`ctx.t0` IS the cut time (frame C).  The blur is applied AFTER the (size-restoring) crop of the geom stage, never after a `scale eval=frame`
that changes the size (that segfaults ffmpeg; the engine refuses such a chain).  Same blur construction as teaser.swipe_blur_lines.
"""
from __future__ import annotations

from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import FPS, en, num

STAGE = "pixel"


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    C = ctx.f0
    n = max(2, int(p.get("frames", 3)))
    amp = ctx.px(float(p.get("slide_px", 70)))
    over = float(p.get("overscan", 0.14))
    s1, s2 = ctx.px(float(p.get("sigma", 18))), ctx.px(float(p.get("sigma2", 8)))
    dx = (f"({num(amp)}*clip((t-{num((C - n) / FPS)})/{num(n / FPS)},0,1)*{en(C - n, C)}"
          f"-{num(amp)}*(1-clip((t-{num(C / FPS)})/{num(n / FPS)},0,1))*{en(C, C + n)})")
    out = f"{ctx.label}o"
    line = (f"[{ctx.label_in}]gblur=sigma={num(s1, 1)}:sigmaV=0:steps=2:enable='{en(C - 2, C + 2)}',"
            f"gblur=sigma={num(s2, 1)}:sigmaV=0:enable='{en(C - n, C + n)}'[{out}]")
    return FxOut(stage=STAGE, lines=[line], label_out=out, geom=GeomTerms(z=[f"{num(over)}*{en(C - n, C + n)}"], dx=[dx]),
                 meta={"scale_dz": 0.0, "flash": False, "at_cut": True, "window": [C - n, C + n]})
