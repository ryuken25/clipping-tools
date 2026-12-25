"""wide_reveal: zoom-out cepat ke wide kalau semua orang ketawa.
Params: dur (1.0-2.0s), in_ms (250ms ease-out zoom out).
"""
from __future__ import annotations

from ._common import ease_out

KIND = "geom"
DEFAULTS = {"dur": 1.5, "in_ms": 250, "scale": 1.0}


def geom(ev: dict, t: float, ctx: dict) -> tuple[float, float, float]:
    p = {**DEFAULTS, **(ev.get("params") or {})}
    dur = float(p.get("dur", 1.5))
    if t < 0 or t > dur:
        return 1.0, 0.0, 0.0
    # Wide reveal pulls scale back towards 1.0 (wide framing)
    in_s = max(0.05, float(p.get("in_ms", 250)) / 1000.0)
    target_scale = float(p.get("scale", 1.0))
    if t < in_s:
        k = ease_out(t / in_s)
        sc = 1.0 + (target_scale - 1.0) * k
    else:
        sc = target_scale
    return sc, 0.0, 0.0
