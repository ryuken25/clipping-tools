"""Punch-in: a quick zoom with an ease-out-back overshoot, held until the end of the window (the next real cut, max 3 s).  Stage: geom."""
from __future__ import annotations

from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import en, num
from ._geom import back_expr, peak, punch_at

STAGE = "geom"
MAX_HOLD_FRAMES = 75


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    amount = float(p.get("amount", 0.08))
    if p.get("cap") is not None:                      # pack zoom cap
        amount = min(amount, float(p["cap"]))
    over, up = float(p.get("overshoot", 0.25)), max(0.05, float(p.get("up_s", 0.28)))
    f0 = ctx.f0
    f1 = min(ctx.f1, f0 + MAX_HOLD_FRAMES)
    z = f"{num(amount)}*{en(f0, f1)}*{back_expr(f0, up, over)}"
    dz = peak(lambda t: punch_at(t, f0, f1, amount, up, over), f0, f1)
    return FxOut(stage=STAGE, geom=GeomTerms(z=[z]), meta={"scale_dz": round(dz, 4), "flash": False, "window": [f0, f1]})
