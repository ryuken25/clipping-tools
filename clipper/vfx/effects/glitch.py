"""RGB split / glitch: chroma shift pulses + temporal noise + horizontal jitter on a 3 % overscan.  Stage: pixel (+ geom terms).

Noise and chroma splits do not raise the luminance of an area in one direction, so they are not flashes for the QA gate (design section 8).
"""
from __future__ import annotations

from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import en, num

STAGE = "pixel"
FRAMES = 8


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    f0 = ctx.f0
    f1 = f0 + FRAMES
    px = max(1, int(round(ctx.px(float(p.get("chroma_px", 14))))))
    nz = int(p.get("noise", 28))
    j = ctx.px(float(p.get("jitter_px", 24)))
    out = f"{ctx.label}o"
    line = (f"[{ctx.label_in}]chromashift=cbh=-{px}:crh={px}:edge=smear:enable='{en(f0, f0 + 4)}+{en(f0 + 6, f0 + 8)}',"
            f"noise=alls={nz}:allf=t:all_seed=11:enable='{en(f0, f1)}'[{out}]")
    dx = f"({num(j)}*{en(f0, f0 + 2)}-{num(1.25 * j)}*{en(f0 + 4, f0 + 5)}+{num(0.75 * j)}*{en(f0 + 6, f0 + 7)})"
    return FxOut(stage=STAGE, lines=[line], label_out=out, geom=GeomTerms(z=[f"0.03*{en(f0, f1)}"], dx=[dx]),
                 meta={"scale_dz": 0.03, "flash": False, "window": [f0, f1]})
