"""Shockwave: expanding ring + radial (zoom) blur for a few frames + a small punch.  Stage: pixel (+ geom terms, + a ring overlay piece).

Radial blur = mix of 3 centre-scaled copies (scale 1, 1+k1, 1+k2), enabled only in the blur window; the scale is the identity outside it, so
the other frames are untouched.  The punch stays monotone and below 0.04 at intensity 1 (flagged as a scale change from intensity 2 on).
"""
from __future__ import annotations

from .. import assets
from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import FPS, en, num
from ._geom import peak, small_punch_at, small_punch_expr

STAGE = "pixel"


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    f0 = ctx.f0
    ring_n = max(4, int(p.get("ring_frames", 12)))
    blur_n = max(2, int(p.get("blur_frames", 5)))
    k1, k2 = float(p.get("k1", 0.035)), float(p.get("k2", 0.07))
    punch = float(p.get("punch", 0.04))
    e = en(f0, f0 + blur_n)
    W, H, L = ctx.W, ctx.H, ctx.label
    lines = [f"[{ctx.label_in}]split=3[{L}a][{L}b][{L}c]"]
    for tag, k in (("b", k1), ("c", k2)):
        lines.append(f"[{L}{tag}]scale=w='trunc({W}*(1+{num(k)}*{e})/2)*2':h='trunc({H}*(1+{num(k)}*{e})/2)*2':eval=frame:flags=fast_bilinear,"
                     f"crop={W}:{H}:x='(iw-{W})/2':y='(ih-{H})/2'[{L}{tag}2]")
    out = f"{L}m"
    lines.append(f"[{L}a][{L}b2][{L}c2]mix=inputs=3:weights='1 1 1':enable='{e}'[{out}]")
    zs = [small_punch_expr(f0, f0 + 12, punch, up=0.1)] if punch > 0 else []
    dz = peak(lambda t: small_punch_at(t, f0, f0 + 12, punch, 0.1), f0, f0 + 12) if punch > 0 else 0.0
    face = ctx.face or {}
    cx, cy = float(face.get("cx", W / 2)), float(face.get("cy", H * 0.42))
    pat = assets.ring_seq(ctx.work, W, H, ring_n, r_max=ctx.px(float(p.get("r_max", 900))), cx=cx, cy=cy)
    lab, o2 = f"{L}g", f"{L}o"
    ring = FxOut(stage="overlay",
                 lines=[f"[{{IN0}}:v]format=rgba,setpts=PTS-STARTPTS+{num(f0 / FPS)}/TB[{lab}]",
                        f"[{ctx.label_in}][{lab}]overlay=0:0:format=yuv420:eof_action=pass[{o2}]"],
                 inputs=[["-framerate", str(FPS), "-start_number", "0", "-i", pat]], label_out=o2,
                 meta={"assets": [pat], "window": [f0, f0 + ring_n]})
    return FxOut(stage=STAGE, lines=lines, label_out=out, geom=GeomTerms(z=zs), also=[ring],
                 meta={"scale_dz": round(dz, 4), "flash": False, "window": [f0, f0 + max(ring_n, 12)]})
