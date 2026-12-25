"""Camera shake: damped procedural shake (two sines per axis x exponential decay) on the overscan of the geom stage.  Stage: geom.

The overscan (2.2 * amplitude / W) hides the border; it is NOT counted as a scale change (design section 3, `scale_dz` note).
"""
from __future__ import annotations

from ..context import FxCtx, FxOut, GeomTerms
from ..timeline import FPS
from ._geom import shake_terms


STAGE = "geom"


def build(ctx: FxCtx) -> FxOut:
    p = ctx.params
    f0 = ctx.f0
    f1 = f0 + max(2, int(round(float(p.get("dur_s", p.get("shake_s", 0.5))) * FPS)))
    z, dx, dy = shake_terms(f0, f1, ctx.px(float(p.get("amp_px", 10))), float(p.get("k", 7)), ctx.W)
    return FxOut(stage=STAGE, geom=GeomTerms(z=[z], dx=[dx], dy=[dy]), meta={"scale_dz": 0.0, "flash": False, "window": [f0, f1]})
