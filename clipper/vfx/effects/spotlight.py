"""Spotlight on the face: a darkening mask picture (transparent hole on the face) overlaid during the beat.  Stage: overlay.

The mask is 2W x 2H and positioned on the face centre (`x = CX - w/2`), so the hole follows the face and the whole frame stays covered.  The static
PNG replaces `vignette eval=frame` (8 s for 6 s of video in the lab, against 2 s).  `params["cx_expr"]` may carry a moving face centre (crop curve).
"""
from __future__ import annotations

from .. import assets
from ..context import FxCtx, FxOut
from ..timeline import FPS, en, num

STAGE = "overlay"


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    f0, f1 = ctx.f0, ctx.f1
    face = ctx.face or {"cx": ctx.W / 2, "cy": ctx.H * 0.42, "h": ctx.px(420)}
    clear_px = float(p.get("clear", 1.2)) * float(face["h"]) * 0.8
    png = assets.spot(ctx.work, ctx.W, ctx.H, alpha=int(p.get("alpha", 130)), clear_px=clear_px)
    cx = str(p.get("cx_expr") or num(face["cx"], 1))
    t0 = f0 / FPS
    lab, out = f"{ctx.label}s", f"{ctx.label}o"
    lines = [f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(t0)}/TB,fade=t=in:st={num(t0)}:d=0.3:alpha=1[{lab}]",
             f"[{ctx.label_in}][{lab}]overlay=x='{cx}-w/2':y='{num(face['cy'], 1)}-h/2':format=yuv420:eof_action=pass:enable='{en(f0, f1)}'[{out}]"]
    return FxOut(stage=STAGE, lines=lines, label_out=out,
                 inputs=[["-loop", "1", "-framerate", str(FPS), "-t", num((f1 - f0) / FPS + 0.2), "-i", png]],
                 meta={"scale_dz": 0.0, "flash": False, "window": [f0, f1], "assets": [png]})
