"""Slow push-in: smoothstep dolly over the whole window (setup -> build beat, 2-8 s).  Stage: geom."""
from __future__ import annotations

from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import FPS, en, num
from ._geom import peak, push_at

STAGE = "geom"


def build(ctx: FxCtx) -> FxOut:
    amount = float(ctx.params.get("amount", 0.05))
    f0, f1 = ctx.f0, ctx.f1
    span = max(0.2, (f1 - f0) / FPS)
    p = f"clip((t-{num(f0 / FPS)})/{num(span)},0,1)"
    z = f"{num(amount)}*{en(f0, f1)}*({p}*{p}*(3-2*{p}))"
    dz = peak(lambda t: push_at(t, f0, f1, amount), f0, f1)
    return FxOut(stage=STAGE, geom=GeomTerms(z=[z]), meta={"scale_dz": round(dz, 4), "flash": False, "window": [f0, f1]})
